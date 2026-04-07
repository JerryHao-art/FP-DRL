# DSAC Flow Transformer - Distributional SAC with Quantile Regression + Transformer Flow Actor
# Combines DSAC's quantile-based distributional critic with Transformer-based Flow Matching Actor
import os

os.environ['CUDA_VISIBLE_DEVICES'] = '2'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
import random
import time
import functools
from dataclasses import dataclass
from collections import deque
from flax.linen.normalization import _compute_stats, _normalize, _canonicalize_axes
from typing import Any, Callable, Optional
from flax.linen.module import Module, compact, merge_param
from jax.nn import initializers
import flax
import flax.linen as nn
import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
import tyro
from flax.training.train_state import TrainState
from torch.utils.tensorboard import SummaryWriter
from flax.linen.initializers import zeros, constant
from cleanrl_utils.buffers import ReplayBuffer
import torch


@dataclass
class Args:
    exp_name: str = "dsac-flow-transformer"
    """the name of this experiment"""
    seed: int = 3407
    """seed of the experiment"""
    track: bool = True
    """if toggled, this experiment will be tracked with Weights and Biases"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = True
    """whether to save model into the `runs/{run_name}` folder"""

    # Algorithm specific arguments
    env_id: str = "Humanoid-v4"
    """the id of the environment"""
    total_timesteps: int = 1000000
    """total timesteps of the experiments"""
    buffer_size: int = int(1e6)
    """the replay memory buffer size"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 0.005
    """target smoothing coefficient for soft update"""
    batch_size: int = 512
    """the batch size of sample from the reply memory"""
    learning_starts: int = 50000
    """timestep to start learning"""
    policy_lr: float = 3e-4
    """the learning rate of the policy network optimizer"""
    q_lr: float = 1e-3
    """the learning rate of the Q network network optimizer"""
    alpha: float = 0.2
    """Entropy regularization coefficient."""
    autotune: bool = True
    # autotune: bool = False
    """automatic tuning of the entropy coefficient"""
    log_freq: int = 5000
    """how often to log scores"""

    # CrossQ specific parameters
    policy_delay: int = 3
    """policy is updated after this many critic updates"""
    use_batch_norm: bool = True
    """whether to use batch norm in networks"""
    batch_norm_momentum: float = 0.99
    """batch norm momentum"""
    n_critics: int = 2
    """number of critics to use"""
    crossq_style: bool = True
    """use CrossQ joint forward pass"""

    # Flow specific arguments
    denoising_steps: int = 4
    """number of denoising steps for flow matching"""
    d_model: int = 96
    """transformer model dimension"""
    n_head: int = 4
    """number of attention heads"""
    n_layers: int = 2
    """number of transformer layers"""

    # DSAC specific - Quantile Regression
    num_quantiles: int = 32
    """number of quantiles for distributional critic"""
    tau_type: str = "fix"
    """type of tau sampling: 'fix', 'iqn', 'fqf'"""
    risk_type: str = "neutral"
    """risk type for policy: 'neutral', 'cvar', 'std', 'VaR'"""
    risk_param: float = 0.5
    """risk parameter for non-neutral risk types"""
    embedding_dim: int = 64
    """embedding dimension for quantile network"""

    # wandb
    wandb_project_name: str = "dsac-flow-transformer-" + env_id
    """the wandb's project name"""
    wandb_entity: str = ""
    """the entity (team) of wandb's project"""


def make_env(env_id, seed, idx, capture_video, run_name):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        return env

    return thunk


class BatchRenorm(nn.Module):
    """BatchRenorm Module, implemented based on the Batch Renormalization paper (https://arxiv.org/abs/1702.03275)."""

    use_running_average: Optional[bool] = None
    axis: int = -1
    momentum: float = 0.999
    epsilon: float = 0.001
    dtype: Any = None
    param_dtype: Any = jnp.float32
    use_bias: bool = True
    use_scale: bool = True
    bias_init: Callable = initializers.zeros
    scale_init: Callable = initializers.ones
    axis_name: Optional[str] = None
    axis_index_groups: Any = None
    use_fast_variance: bool = True

    @compact
    def __call__(self, x, use_running_average: Optional[bool] = None):
        use_running_average = merge_param(
            'use_running_average', self.use_running_average, use_running_average
        )
        feature_axes = _canonicalize_axes(x.ndim, self.axis)
        reduction_axes = tuple(i for i in range(x.ndim) if i not in feature_axes)
        feature_shape = [x.shape[ax] for ax in feature_axes]

        ra_mean = self.variable(
            'batch_stats',
            'mean',
            lambda s: jnp.zeros(s, jnp.float32),
            feature_shape,
        )
        ra_var = self.variable(
            'batch_stats', 'var', lambda s: jnp.ones(s, jnp.float32), feature_shape
        )

        r_max = self.variable('batch_stats', 'r_max', lambda s: s, 3)
        d_max = self.variable('batch_stats', 'd_max', lambda s: s, 5)
        steps = self.variable('batch_stats', 'steps', lambda s: s, 0)

        if use_running_average:
            mean, var = ra_mean.value, ra_var.value
            custom_mean = mean
            custom_var = var
        else:
            mean, var = _compute_stats(
                x,
                reduction_axes,
                dtype=self.dtype,
                axis_name=self.axis_name if not self.is_initializing() else None,
                axis_index_groups=self.axis_index_groups,
                use_fast_variance=self.use_fast_variance,
            )
            custom_mean = mean
            custom_var = var
            if not self.is_initializing():
                std = jnp.sqrt(var + self.epsilon)
                ra_std = jnp.sqrt(ra_var.value + self.epsilon)
                r = jax.lax.stop_gradient(std / ra_std)
                r = jnp.clip(r, 1 / r_max.value, r_max.value)
                d = jax.lax.stop_gradient((mean - ra_mean.value) / ra_std)
                d = jnp.clip(d, -d_max.value, d_max.value)
                tmp_var = var / (r ** 2)
                tmp_mean = mean - d * jnp.sqrt(custom_var) / r

                warmed_up = jnp.greater_equal(steps.value, 100_000).astype(jnp.float32)
                custom_var = warmed_up * tmp_var + (1. - warmed_up) * custom_var
                custom_mean = warmed_up * tmp_mean + (1. - warmed_up) * custom_mean

                ra_mean.value = (
                        self.momentum * ra_mean.value + (1 - self.momentum) * mean
                )
                ra_var.value = self.momentum * ra_var.value + (1 - self.momentum) * var
                steps.value += 1

        return _normalize(
            self,
            x,
            custom_mean,
            custom_var,
            reduction_axes,
            feature_axes,
            self.dtype,
            self.param_dtype,
            self.epsilon,
            self.use_bias,
            self.use_scale,
            self.bias_init,
            self.scale_init,
        )


# ==================== DSAC Quantile Networks ====================

class QuantileMLP(nn.Module):
    """
    Quantile MLP Network for DSAC (IQN-style).
    Uses cosine embedding for quantile fractions.
    """
    hidden_sizes: tuple = (256, 256, 256)
    embedding_dim: int = 64
    num_quantiles: int = 32
    use_batch_norm: bool = True
    batch_norm_momentum: float = 0.99

    @nn.compact
    def __call__(self, obs: jnp.ndarray, action: jnp.ndarray, tau: jnp.ndarray, training: bool = True):
        """
        Forward pass for quantile network.

        Args:
            obs: observation [batch_size, obs_dim]
            action: action [batch_size, action_dim]
            tau: quantile fractions [batch_size, num_quantiles]
            training: whether in training mode

        Returns:
            quantile values [batch_size, num_quantiles]
        """
        batch_size = obs.shape[0]
        num_quantiles = tau.shape[1]

        # Base network processing
        x = jnp.concatenate([obs, action], axis=-1)

        if self.use_batch_norm:
            x = BatchRenorm(use_running_average=not training, momentum=self.batch_norm_momentum)(x)

        for i, hidden_size in enumerate(self.hidden_sizes[:-1]):
            x = nn.Dense(hidden_size, name=f'fc_{i}')(x)
            x = nn.relu(x)
            if self.use_batch_norm:
                x = BatchRenorm(use_running_average=not training, momentum=self.batch_norm_momentum)(x)

        # x: [batch_size, hidden_dim]

        # Cosine embedding for tau (IQN-style)
        # tau: [batch_size, num_quantiles]
        # Expand tau for cosine embedding
        i_pi = jnp.arange(1, self.embedding_dim + 1) * jnp.pi  # [embedding_dim]
        tau_expanded = tau[:, :, None]  # [batch_size, num_quantiles, 1]
        cos_embedding = jnp.cos(tau_expanded * i_pi)  # [batch_size, num_quantiles, embedding_dim]

        # Process tau embedding
        tau_emb = nn.Dense(self.hidden_sizes[-1], name='tau_fc')(
            cos_embedding)  # [batch_size, num_quantiles, hidden_dim]
        tau_emb = nn.sigmoid(tau_emb)

        # Combine base features with tau embedding
        x = x[:, None, :]  # [batch_size, 1, hidden_dim]
        h = x * tau_emb  # [batch_size, num_quantiles, hidden_dim]

        # Final merge layer
        h = nn.Dense(self.hidden_sizes[-1], name='merge_fc')(h)
        h = nn.relu(h)
        if self.use_batch_norm:
            # Apply batch norm across batch and quantile dimensions
            orig_shape = h.shape
            h = h.reshape(-1, h.shape[-1])
            h = BatchRenorm(use_running_average=not training, momentum=self.batch_norm_momentum)(h)
            h = h.reshape(orig_shape)

        # Output layer
        output = nn.Dense(1, name='output_fc')(h)  # [batch_size, num_quantiles, 1]
        output = output.squeeze(-1)  # [batch_size, num_quantiles]

        return output


class VectorQuantileCritic(nn.Module):
    """Vector of quantile critics for DSAC."""
    n_critics: int = 2
    hidden_sizes: tuple = (256, 256, 256)
    embedding_dim: int = 64
    num_quantiles: int = 32
    use_batch_norm: bool = True
    batch_norm_momentum: float = 0.99

    @nn.compact
    def __call__(self, obs: jnp.ndarray, action: jnp.ndarray, tau: jnp.ndarray, training: bool = True):
        """
        Forward pass for vector quantile critic.

        Returns:
            quantile values [n_critics, batch_size, num_quantiles]
        """
        vmap_critic = nn.vmap(
            QuantileMLP,
            variable_axes={"params": 0, "batch_stats": 0},
            split_rngs={"params": True, "batch_stats": True},
            in_axes=None,
            out_axes=0,
            axis_size=self.n_critics,
        )
        q_values = vmap_critic(
            hidden_sizes=self.hidden_sizes,
            embedding_dim=self.embedding_dim,
            num_quantiles=self.num_quantiles,
            use_batch_norm=self.use_batch_norm,
            batch_norm_momentum=self.batch_norm_momentum,
        )(obs, action, tau, training)
        return q_values


# ==================== Quantile Regression Loss ====================

def quantile_regression_loss(predictions: jnp.ndarray, targets: jnp.ndarray,
                             tau: jnp.ndarray, weights: jnp.ndarray) -> jnp.ndarray:
    """
    Quantile regression loss (Huber variant) for DSAC.

    Args:
        predictions: [batch_size, num_quantiles] - predicted quantile values
        targets: [batch_size, num_quantiles] - target quantile values
        tau: [batch_size, num_quantiles] - quantile fractions (tau_hat)
        weights: [batch_size, num_quantiles] - weights for each quantile (presum_tau)

    Returns:
        scalar loss value
    """
    # Expand for pairwise comparison
    # predictions: [batch_size, num_quantiles, 1]
    # targets: [batch_size, 1, num_quantiles]
    predictions = predictions[:, :, None]
    targets = jax.lax.stop_gradient(targets[:, None, :])
    tau = tau[:, :, None]
    weights = jax.lax.stop_gradient(weights[:, None, :])

    # Huber loss (smooth L1)
    delta = 1.0
    diff = predictions - targets  # [batch_size, num_quantiles_pred, num_quantiles_target]
    abs_diff = jnp.abs(diff)
    huber = jnp.where(abs_diff <= delta, 0.5 * diff ** 2, delta * (abs_diff - 0.5 * delta))

    # Quantile weighting
    sign = jnp.sign(diff) / 2.0 + 0.5  # 0 if negative, 1 if positive
    rho = jnp.abs(tau - sign) * huber * weights  # [batch_size, num_quantiles_pred, num_quantiles_target]

    # Sum over target quantiles, mean over prediction quantiles and batch
    loss = rho.sum(axis=-1).mean()

    return loss


def get_tau(key: jnp.ndarray, batch_size: int, num_quantiles: int,
            tau_type: str = "iqn") -> tuple:
    """
    Get quantile fractions tau.

    Args:
        key: random key
        batch_size: batch size
        num_quantiles: number of quantiles
        tau_type: 'fix' for fixed, 'iqn' for random

    Returns:
        tau: cumulative quantile fractions [batch_size, num_quantiles]
        tau_hat: midpoint quantile fractions [batch_size, num_quantiles]
        presum_tau: quantile weights [batch_size, num_quantiles]
    """
    if tau_type == 'fix':
        # Fixed uniform quantiles
        presum_tau = jnp.ones((batch_size, num_quantiles)) / num_quantiles
    elif tau_type == 'iqn':
        # Random quantiles (IQN style) with offset for stability
        presum_tau = jax.random.uniform(key, (batch_size, num_quantiles)) + 0.1
        presum_tau = presum_tau / presum_tau.sum(axis=-1, keepdims=True)
    else:
        # Default to uniform
        presum_tau = jnp.ones((batch_size, num_quantiles)) / num_quantiles

    # Cumulative sum to get tau
    tau = jnp.cumsum(presum_tau, axis=-1)  # tau_1, tau_2, ..., tau_N

    # tau_hat: midpoints for actual quantile estimation
    tau_hat = jnp.zeros_like(tau)
    tau_hat = tau_hat.at[:, 0].set(tau[:, 0] / 2.0)
    tau_hat = tau_hat.at[:, 1:].set((tau[:, 1:] + tau[:, :-1]) / 2.0)

    return tau, tau_hat, presum_tau


def distortion_risk_measure(tau: jnp.ndarray, risk_type: str, risk_param: float) -> jnp.ndarray:
    """
    Compute risk distortion weights for different risk measures.

    Args:
        tau: quantile fractions [batch_size, num_quantiles]
        risk_type: 'neutral', 'cvar', 'cpw', 'wang', 'power'
        risk_param: parameter for the risk measure

    Returns:
        risk weights [batch_size, num_quantiles]
    """
    if risk_type == 'neutral':
        return jnp.ones_like(tau)
    elif risk_type == 'cvar':
        # CVaR: focus on lower quantiles
        return jnp.where(tau <= risk_param, 1.0 / risk_param, 0.0)
    elif risk_type == 'cpw':
        # Cumulative Probability Weighting
        return (risk_param * tau ** (risk_param - 1)) / \
            ((tau ** risk_param + (1 - tau) ** risk_param) ** (1.0 + 1.0 / risk_param))
    elif risk_type == 'wang':
        # Wang transform
        from jax.scipy.stats import norm
        return norm.pdf(norm.ppf(tau) + risk_param) / norm.pdf(norm.ppf(tau))
    elif risk_type == 'power':
        # Power risk measure
        return risk_param * tau ** (risk_param - 1)
    else:
        return jnp.ones_like(tau)


# ==================== Transformer Components ====================

class MultiHeadAttention(nn.Module):
    """Multi-head attention implementation in JAX/Flax"""
    d_model: int
    num_heads: int

    @nn.compact
    def __call__(self, query, key, value, mask=None):
        batch_size, seq_len = query.shape[:2]

        q = nn.Dense(self.d_model, name='q_proj')(query)
        k = nn.Dense(self.d_model, name='k_proj')(key)
        v = nn.Dense(self.d_model, name='v_proj')(value)

        head_dim = self.d_model // self.num_heads
        q = q.reshape(batch_size, seq_len, self.num_heads, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch_size, -1, self.num_heads, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch_size, -1, self.num_heads, head_dim).transpose(0, 2, 1, 3)

        scores = jnp.matmul(q, k.transpose(0, 1, 3, 2)) / jnp.sqrt(head_dim)

        if mask is not None:
            scores = scores + mask

        attention_weights = nn.softmax(scores, axis=-1)
        attention_output = jnp.matmul(attention_weights, v)

        attention_output = attention_output.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.d_model)
        output = nn.Dense(self.d_model, name='out_proj')(attention_output)

        return output


class TransformerDecoderLayer(nn.Module):
    """Transformer decoder layer with self-attention and cross-attention"""
    d_model: int
    num_heads: int
    use_batch_norm: bool = True
    batch_norm_momentum: float = 0.99

    @nn.compact
    def __call__(self, tgt, memory, tgt_mask=None, training: bool = True):
        # Self-attention
        tgt2 = MultiHeadAttention(self.d_model, self.num_heads, name='self_attn')(
            tgt, tgt, tgt, mask=tgt_mask
        )
        tgt = tgt + tgt2
        if self.use_batch_norm:
            tgt = BatchRenorm(use_running_average=not training, momentum=self.batch_norm_momentum)(tgt)
        else:
            tgt = nn.LayerNorm()(tgt)

        # Cross-attention
        tgt2 = MultiHeadAttention(self.d_model, self.num_heads, name='cross_attn')(
            tgt, memory, memory
        )
        tgt = tgt + tgt2
        if self.use_batch_norm:
            tgt = BatchRenorm(use_running_average=not training, momentum=self.batch_norm_momentum)(tgt)
        else:
            tgt = nn.LayerNorm()(tgt)

        # Feed-forward
        tgt2 = nn.Sequential([
            nn.Dense(self.d_model * 4),
            nn.gelu,
            nn.Dense(self.d_model),
        ])(tgt)
        tgt = tgt + tgt2
        if self.use_batch_norm:
            tgt = BatchRenorm(use_running_average=not training, momentum=self.batch_norm_momentum)(tgt)
        else:
            tgt = nn.LayerNorm()(tgt)

        return tgt


class TransformerFlowActor(nn.Module):
    """Transformer-based Flow Matching Actor with CNF log-prob via change of variables.

    Uses the instantaneous change of variables formula (FFJORD / Neural ODE):
        log p(x_T) = log p(x_0) - sum_k tr(dv/dx_k) * dt
    The trace (divergence) is computed via exact forward-mode AD for low-dim
    actions, or optionally via Hutchinson's stochastic estimator.
    """
    action_dim: int
    action_scale: jnp.ndarray
    action_bias: jnp.ndarray
    obs_dim: int
    denoising_steps: int = 4
    d_model: int = 64
    n_head: int = 4
    n_layers: int = 2
    use_batch_norm: bool = True
    batch_norm_momentum: float = 0.99
    use_hutchinson: bool = False
    # use_hutchinson: bool = True
    n_hutchinson_samples: int = 1

    @nn.compact
    def __call__(self, obs, key, training: bool = True):
        batch_size = obs.shape[0]
        DELTA_T = 1.0 / self.denoising_steps

        # --- Observation encoding (BatchRenorm OK: outside velocity_fn) ---
        obs_input = obs
        if self.use_batch_norm:
            obs_input = BatchRenorm(use_running_average=not training, momentum=self.batch_norm_momentum)(obs_input)

        obs_encoder = nn.Sequential([
            nn.Dense(self.d_model // 2),
            nn.silu,
            nn.Dense(self.d_model)
        ])
        obs_emb = obs_encoder(obs_input)
        obs_emb = jnp.expand_dims(obs_emb, axis=1)

        action_proj = nn.Dense(self.d_model, name='action_proj')

        time_embedding = nn.Sequential([
            nn.Dense(self.d_model // 4),
            nn.silu,
            nn.Dense(self.d_model // 2),
            nn.silu,
            nn.Dense(self.d_model)
        ])

        # Transformer layers use LayerNorm (not BatchRenorm) so that
        # velocity_fn is a pure function of x — required by jax.linearize.
        transformer_layers = []
        for i in range(self.n_layers):
            transformer_layers.append(
                TransformerDecoderLayer(
                    self.d_model, self.n_head,
                    use_batch_norm=False,
                    name=f'layer_{i}'
                )
            )

        velocity_head = nn.Dense(self.action_dim, name='velocity_head')

        # --- Sample from base distribution x_0 ~ N(0, I) ---
        key, init_key = jax.random.split(key)
        x_current = jax.random.normal(init_key, (batch_size, self.action_dim))

        log_p0 = jax.scipy.stats.norm.logpdf(x_current, 0, 1).sum(axis=-1, keepdims=True)

        # Accumulated log-det: -integral of div(v) dt
        delta_log_prob = jnp.zeros((batch_size, 1))

        # --- ODE integration with CNF change-of-variables ---
        for step in range(self.denoising_steps):
            time_value = step / self.denoising_steps
            time_value = jnp.full((batch_size, 1, 1), time_value)
            time_emb = time_embedding(time_value)

            diagonal_mask = jnp.zeros((1, 1, 1, 1))

            # Pure function of x only; everything else is captured in closure.
            def velocity_fn(x):
                x_input = jnp.expand_dims(x, axis=1)
                action_emb = action_proj(x_input)
                input_emb = action_emb + time_emb
                output = input_emb
                for layer in transformer_layers:
                    output = layer(output, obs_emb, tgt_mask=diagonal_mask, training=training)
                return velocity_head(output[:, 0, :])

            # Forward pass + linearised Jacobian (residuals cached for reuse)
            velocity, vel_linear = jax.linearize(velocity_fn, x_current)

            # --- Compute div(v) = tr(dv/dx) ---
            if self.use_hutchinson:
                div = jnp.zeros((batch_size,))
                for _ in range(self.n_hutchinson_samples):
                    key, eps_key = jax.random.split(key)
                    epsilon = jax.random.normal(eps_key, x_current.shape)
                    jvp_val = vel_linear(epsilon)
                    div = div + jnp.sum(epsilon * jvp_val, axis=-1)
                div = div / self.n_hutchinson_samples
            else:
                div = jnp.zeros((batch_size,))
                for i in range(self.action_dim):
                    e_i = jnp.zeros_like(x_current).at[:, i].set(1.0)
                    jvp_i = vel_linear(e_i)
                    div = div + jvp_i[:, i]

            delta_log_prob = delta_log_prob - div[:, None] * DELTA_T

            # Euler step
            x_current = x_current + velocity * DELTA_T

        log_prob = log_p0 + delta_log_prob

        # --- Tanh squashing to bounded action space ---
        y_t = jnp.tanh(x_current)
        action = y_t * self.action_scale + self.action_bias

        tanh_correction = jnp.log(self.action_scale * (1 - y_t ** 2) + 1e-6).sum(axis=-1, keepdims=True)
        log_prob = log_prob - tanh_correction

        return action, log_prob


class EntropyCoef(nn.Module):
    ent_coef_init: float = 1.0

    @nn.compact
    def __call__(self) -> jnp.ndarray:
        log_ent_coef = self.param("log_ent_coef", init_fn=lambda key: jnp.full((), jnp.log(self.ent_coef_init)))
        return jnp.exp(log_ent_coef)


class TrainState(TrainState):
    target_params: flax.core.FrozenDict
    batch_stats: flax.core.FrozenDict
    target_batch_stats: flax.core.FrozenDict


if __name__ == "__main__":
    args = tyro.cli(Args)
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__steps{args.denoising_steps}__q{args.num_quantiles}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=False,
            config=vars(args),
            name=run_name,
            group="dsac_flow_transformer"
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # Seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)  # 如果用了 CUDA
    key = jax.random.PRNGKey(args.seed)
    key, actor_key, qf_key, alpha_key = jax.random.split(key, 4)

    # Environment setup
    envs = gym.vector.SyncVectorEnv([make_env(args.env_id, args.seed, 0, args.capture_video, run_name)])
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    envs.single_observation_space.dtype = np.float32
    rb = ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device="cpu",
        handle_timeout_termination=False,
    )
    obs, _ = envs.reset(seed=args.seed)

    # Actor instantiation
    actor = TransformerFlowActor(
        action_dim=np.prod(envs.single_action_space.shape),
        action_scale=jnp.array((envs.action_space.high - envs.action_space.low) / 2.0),
        action_bias=jnp.array((envs.action_space.high + envs.action_space.low) / 2.0),
        obs_dim=np.prod(envs.single_observation_space.shape),
        denoising_steps=args.denoising_steps,
        d_model=args.d_model,
        n_head=args.n_head,
        n_layers=args.n_layers,
        use_batch_norm=args.use_batch_norm,
        batch_norm_momentum=args.batch_norm_momentum,
    )

    # Actor initialization
    dummy_obs = obs
    dummy_key = jax.random.PRNGKey(0)
    if args.use_batch_norm:
        actor_variables = actor.init(actor_key, dummy_obs, key=dummy_key, training=True)
        actor_state = TrainState.create(
            apply_fn=actor.apply,
            params=actor_variables['params'],
            target_params=actor_variables['params'],
            batch_stats=actor_variables.get('batch_stats', {}),
            target_batch_stats=actor_variables.get('batch_stats', {}),
            tx=optax.adam(learning_rate=args.policy_lr, b1=0.5),
        )
    else:
        actor_state = TrainState.create(
            apply_fn=actor.apply,
            params=actor.init(actor_key, dummy_obs, key=dummy_key, training=False)['params'],
            target_params=actor.init(actor_key, dummy_obs, key=dummy_key, training=False)['params'],
            batch_stats={},
            target_batch_stats={},
            tx=optax.adam(learning_rate=args.policy_lr, b1=0.5),
        )

    # Quantile Critic instantiation
    qf = VectorQuantileCritic(
        n_critics=args.n_critics,
        embedding_dim=args.embedding_dim,
        num_quantiles=args.num_quantiles,
        use_batch_norm=args.use_batch_norm,
        batch_norm_momentum=args.batch_norm_momentum
    )
    dummy_action = envs.action_space.sample()
    dummy_tau = jnp.ones((1, args.num_quantiles)) / args.num_quantiles
    dummy_tau = jnp.cumsum(dummy_tau, axis=-1)

    if args.use_batch_norm:
        qf_variables = qf.init(qf_key, dummy_obs, dummy_action, dummy_tau, training=True)
        qf_state = TrainState.create(
            apply_fn=qf.apply,
            params=qf_variables['params'],
            target_params=qf_variables['params'],
            batch_stats=qf_variables.get('batch_stats', {}),
            target_batch_stats=qf_variables.get('batch_stats', {}),
            tx=optax.adam(learning_rate=args.q_lr, b1=0.5),
        )
    else:
        qf_state = TrainState.create(
            apply_fn=qf.apply,
            params=qf.init(qf_key, dummy_obs, dummy_action, dummy_tau, training=False)['params'],
            target_params=qf.init(qf_key, dummy_obs, dummy_action, dummy_tau, training=False)['params'],
            batch_stats={},
            target_batch_stats={},
            tx=optax.adam(learning_rate=args.q_lr, b1=0.5),
        )

    # Entropy coefficient setup
    if args.autotune:
        target_entropy = -np.prod(envs.single_action_space.shape).astype(np.float32)
        target_entropy = target_entropy * 1.0  # Can adjust this
        entropy_coef = EntropyCoef(args.alpha)
        alpha_state = TrainState.create(
            apply_fn=entropy_coef.apply,
            params=entropy_coef.init(alpha_key)['params'],
            target_params=entropy_coef.init(alpha_key)['params'],
            batch_stats={},
            target_batch_stats={},
            tx=optax.adam(learning_rate=args.q_lr, b1=0.5),
        )
    else:
        alpha_state = None

    actor_params = sum(x.size for x in jax.tree_util.tree_leaves(actor_state.params))
    qf_params = sum(x.size for x in jax.tree_util.tree_leaves(qf_state.params))
    print("!!================================================")
    print(f"DSAC Flow Transformer")
    print(f"Actor parameters: {actor_params:,}, Critic parameters: {qf_params:,}")
    print(f"Num quantiles: {args.num_quantiles}, Tau type: {args.tau_type}")
    print("!!================================================")

    n_updates = 0


    # JIT compiled functions for actor
    @jax.jit
    def actor_apply_train(params, batch_stats, obs, key):
        if args.use_batch_norm:
            return actor.apply(
                {'params': params, 'batch_stats': batch_stats},
                obs, key=key, training=True, mutable=['batch_stats']
            )
        else:
            return actor.apply({'params': params}, obs, key=key, training=True), {}


    @jax.jit
    def actor_apply_inference(params, batch_stats, obs, key):
        if args.use_batch_norm:
            return actor.apply(
                {'params': params, 'batch_stats': batch_stats},
                obs, key=key, training=False
            )
        else:
            return actor.apply(params, obs, key=key, training=False)


    # JIT compiled functions for quantile critic
    @jax.jit
    def qf_apply_train(params, batch_stats, obs, action, tau):
        if args.use_batch_norm:
            return qf.apply(
                {'params': params, 'batch_stats': batch_stats},
                obs, action, tau, training=True, mutable=['batch_stats']
            )
        else:
            return qf.apply({'params': params}, obs, action, tau, training=True), {}


    @jax.jit
    def qf_apply_inference(params, batch_stats, obs, action, tau):
        if args.use_batch_norm:
            return qf.apply(
                {'params': params, 'batch_stats': batch_stats},
                obs, action, tau, training=False
            )
        else:
            return qf.apply(params, obs, action, tau, training=False)


    @jax.jit
    def update_critic(
            actor_state: TrainState,
            qf_state: TrainState,
            alpha_state: TrainState,
            observations: np.ndarray,
            actions: np.ndarray,
            next_observations: np.ndarray,
            rewards: np.ndarray,
            terminations: np.ndarray,
            key: jnp.ndarray,
    ):
        key, sample_key, tau_key, next_tau_key = jax.random.split(key, 4)
        batch_size = observations.shape[0]

        # Get next actions from actor
        next_actions, next_log_prob = actor_apply_inference(
            actor_state.params, actor_state.batch_stats,
            next_observations, sample_key
        )

        if alpha_state is not None:
            alpha_value = entropy_coef.apply({'params': alpha_state.params})
        else:
            alpha_value = args.alpha

        # Get tau for target network
        next_tau, next_tau_hat, next_presum_tau = get_tau(
            next_tau_key, batch_size, args.num_quantiles, args.tau_type
        )

        def quantile_loss(params, batch_stats):
            # Get tau for current network
            tau, tau_hat, presum_tau = get_tau(tau_key, batch_size, args.num_quantiles, args.tau_type)

            if not args.crossq_style:
                # Standard: separate forward passes
                # Current Q values
                current_z, new_batch_stats_dict = qf_apply_train(
                    params, batch_stats, observations, actions, tau_hat
                )
                new_batch_stats = new_batch_stats_dict.get('batch_stats', {})

                # Next Q values from target
                next_z = qf_apply_inference(
                    qf_state.target_params, qf_state.target_batch_stats,
                    next_observations, next_actions, next_tau_hat
                )
            else:
                # CrossQ: Joint forward pass
                cat_observations = jnp.concatenate([observations, next_observations], axis=0)
                cat_actions = jnp.concatenate([actions, next_actions], axis=0)
                cat_tau = jnp.concatenate([tau_hat, next_tau_hat], axis=0)

                catted_z, new_batch_stats_dict = qf_apply_train(
                    params, batch_stats, cat_observations, cat_actions, cat_tau
                )
                new_batch_stats = new_batch_stats_dict.get('batch_stats', {})

                # Split current and next
                current_z, next_z = jnp.split(catted_z, 2, axis=1)

            # z1, z2: [batch_size, num_quantiles]
            z1_pred = current_z[0]
            z2_pred = current_z[1]

            # Target: min of two critics
            next_z1 = next_z[0]  # [batch_size, num_quantiles]
            next_z2 = next_z[1]

            # Take minimum across critics for each quantile
            next_z_min = jnp.minimum(next_z1, next_z2)

            # Subtract entropy term
            next_z_target = next_z_min - alpha_value * next_log_prob

            # Bellman target: [batch_size, num_quantiles]
            z_target = rewards.reshape(-1, 1) + (1 - terminations.reshape(-1, 1)) * args.gamma * next_z_target

            # Compute quantile regression loss
            loss1 = quantile_regression_loss(z1_pred, z_target, tau_hat, next_presum_tau)
            loss2 = quantile_regression_loss(z2_pred, z_target, tau_hat, next_presum_tau)

            total_loss = loss1 + loss2

            return total_loss, (z1_pred, z2_pred, z_target, new_batch_stats)

        (qf_loss_value, aux_data), grads = jax.value_and_grad(quantile_loss, has_aux=True)(
            qf_state.params, qf_state.batch_stats
        )

        z1_pred, z2_pred, z_target, new_batch_stats = aux_data

        qf_state = qf_state.apply_gradients(grads=grads)
        if args.use_batch_norm:
            qf_state = qf_state.replace(batch_stats=new_batch_stats)

        # Return mean Q values for logging
        q1_mean = z1_pred.mean()
        q2_mean = z2_pred.mean()

        return qf_state, qf_loss_value, q1_mean, q2_mean, key


    @jax.jit
    def update_actor_and_alpha(
            actor_state: TrainState,
            qf_state: TrainState,
            alpha_state: TrainState,
            observations: np.ndarray,
            key: jnp.ndarray,
    ):
        key, sample_key, tau_key = jax.random.split(key, 3)
        batch_size = observations.shape[0]

        def actor_loss_fn(actor_params, actor_batch_stats):
            (actions, log_prob), new_actor_batch_stats_dict = actor_apply_train(
                actor_params, actor_batch_stats, observations, sample_key
            )

            # Get tau for Q estimation
            tau, tau_hat, presum_tau = get_tau(tau_key, batch_size, args.num_quantiles, args.tau_type)

            # Get Q values from quantile critic
            z_values = qf_apply_inference(
                qf_state.params, qf_state.batch_stats, observations, actions, tau_hat
            )

            # z1, z2: [batch_size, num_quantiles]
            z1 = z_values[0]
            z2 = z_values[1]

            # Risk-adjusted Q value computation
            if args.risk_type == 'VaR':
                # VaR: use specific quantile
                quantile_idx = int(args.risk_param * args.num_quantiles)
                quantile_idx = min(quantile_idx, args.num_quantiles - 1)
                q1 = z1[:, quantile_idx:quantile_idx + 1]
                q2 = z2[:, quantile_idx:quantile_idx + 1]
            else:
                # Compute weighted mean based on risk type
                if args.risk_type == 'neutral':
                    # Simple mean across quantiles
                    q1 = jnp.sum(presum_tau * z1, axis=-1, keepdims=True)
                    q2 = jnp.sum(presum_tau * z2, axis=-1, keepdims=True)
                elif args.risk_type == 'std':
                    # Mean minus risk_param * std
                    q1_mean = jnp.sum(presum_tau * z1, axis=-1, keepdims=True)
                    q2_mean = jnp.sum(presum_tau * z2, axis=-1, keepdims=True)
                    q1_std = jnp.sqrt(jnp.sum(presum_tau * (z1 - q1_mean) ** 2, axis=-1, keepdims=True))
                    q2_std = jnp.sqrt(jnp.sum(presum_tau * (z2 - q2_mean) ** 2, axis=-1, keepdims=True))
                    q1 = q1_mean - args.risk_param * q1_std
                    q2 = q2_mean - args.risk_param * q2_std
                else:
                    # Use distortion risk measure
                    risk_weights = distortion_risk_measure(tau_hat, args.risk_type, args.risk_param)
                    q1 = jnp.sum(risk_weights * presum_tau * z1, axis=-1, keepdims=True)
                    q2 = jnp.sum(risk_weights * presum_tau * z2, axis=-1, keepdims=True)

            min_qf_pi = jnp.minimum(q1, q2)

            if alpha_state is not None:
                alpha_value = entropy_coef.apply({'params': alpha_state.params})
            else:
                alpha_value = args.alpha

            actor_loss = (alpha_value * log_prob - min_qf_pi).mean()
            new_batch_stats = new_actor_batch_stats_dict.get('batch_stats', {})
            return actor_loss, (log_prob.mean(), new_batch_stats)

        (actor_loss_value, (entropy, new_actor_batch_stats)), actor_grads = jax.value_and_grad(actor_loss_fn,
                                                                                               has_aux=True)(
            actor_state.params, actor_state.batch_stats)
        actor_state = actor_state.apply_gradients(grads=actor_grads)
        if args.use_batch_norm and new_actor_batch_stats:
            actor_state = actor_state.replace(batch_stats=new_actor_batch_stats)

        alpha_loss_value = 0.0
        if alpha_state is not None:
            def alpha_loss_fn(alpha_params):
                alpha_value = entropy_coef.apply({'params': alpha_params})
                alpha_loss = (alpha_value * (-entropy - target_entropy)).mean()
                return alpha_loss

            alpha_loss_value, alpha_grads = jax.value_and_grad(alpha_loss_fn)(alpha_state.params)
            alpha_state = alpha_state.apply_gradients(grads=alpha_grads)

        return actor_state, alpha_state, actor_loss_value, alpha_loss_value, key


    @jax.jit
    def update_target(qf_state: TrainState, tau: float):
        qf_state = qf_state.replace(
            target_params=jax.tree.map(
                lambda target, online: (1.0 - tau) * target + tau * online,
                qf_state.target_params, qf_state.params
            ),
            target_batch_stats=jax.tree.map(
                lambda target, online: (1.0 - tau) * target + tau * online,
                qf_state.target_batch_stats, qf_state.batch_stats
            )
        )
        return qf_state


    start_time = time.time()

    completed_episodes = 0
    all_episode_returns = []
    log_buffer = {}

    for global_step in range(args.total_timesteps):
        if global_step < args.learning_starts:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            key, sample_key = jax.random.split(key, 2)
            actions, _ = actor_apply_inference(
                actor_state.params, actor_state.batch_stats, obs, sample_key
            )
            actions = np.array(jax.device_get(actions))

        next_obs, rewards, terminations, truncations, infos = envs.step(actions)

        if "final_info" in infos:
            for info in infos["final_info"]:
                if "episode" not in info: continue
                episode_return = info["episode"]["r"]
                episode_length = info["episode"]["l"]

                all_episode_returns.append(episode_return)
                completed_episodes += 1

                writer.add_scalar("charts/episodic_return", episode_return, global_step)
                writer.add_scalar("charts/episodic_length", episode_length, global_step)

                if args.track:
                    log_buffer.setdefault("charts/episodic_return", deque(maxlen=20)).append(episode_return)
                    log_buffer.setdefault("charts/episodic_length", deque(maxlen=20)).append(episode_length)

                if completed_episodes % 20 == 0:
                    recent_returns = np.array(all_episode_returns[-20:])
                    recent_mean = np.mean(recent_returns)
                    print(f"Episodes: {completed_episodes}, Recent 20 mean return: {recent_mean:.2f}")

        real_next_obs = next_obs.copy()
        for idx, trunc in enumerate(truncations):
            if trunc:
                real_next_obs[idx] = infos["final_observation"][idx]
        rb.add(obs, real_next_obs, actions, rewards, terminations, infos)

        obs = next_obs

        if global_step > args.learning_starts:
            data = rb.sample(args.batch_size)

            qf_state, qf_loss_value, q1_mean, q2_mean, key = update_critic(
                actor_state,
                qf_state,
                alpha_state,
                data.observations.numpy(),
                data.actions.numpy(),
                data.next_observations.numpy(),
                data.rewards.flatten().numpy(),
                data.dones.flatten().numpy(),
                key,
            )

            qf_state = update_target(qf_state, args.tau)
            n_updates += 1

            actor_loss_value = 0.0
            alpha_loss_value = 0.0
            if n_updates % args.policy_delay == 0:
                actor_state, alpha_state, actor_loss_value, alpha_loss_value, key = update_actor_and_alpha(
                    actor_state,
                    qf_state,
                    alpha_state,
                    data.observations.numpy(),
                    key,
                )

            if global_step % args.log_freq == 0:
                sps = int(global_step / (time.time() - start_time))
                log_data = {
                    "losses/qf_loss": qf_loss_value.item() if hasattr(qf_loss_value, 'item') else float(qf_loss_value),
                    "losses/q1_mean": q1_mean.item() if hasattr(q1_mean, 'item') else float(q1_mean),
                    "losses/q2_mean": q2_mean.item() if hasattr(q2_mean, 'item') else float(q2_mean),
                    "losses/actor_loss": actor_loss_value.item() if isinstance(actor_loss_value,
                                                                               jnp.ndarray) else actor_loss_value,
                    "charts/n_updates": n_updates,
                    "charts/SPS": sps
                }

                alpha_value = args.alpha
                if args.autotune and alpha_state is not None:
                    current_alpha = entropy_coef.apply({'params': alpha_state.params})
                    alpha_value = current_alpha.item()
                    log_data["losses/alpha_loss"] = alpha_loss_value.item() if isinstance(alpha_loss_value,
                                                                                          jnp.ndarray) else alpha_loss_value

                log_data["losses/alpha"] = alpha_value

                for k, v in log_data.items():
                    writer.add_scalar(k, v, global_step)

                print(f"SPS: {sps}, Q1_mean: {q1_mean:.2f}, Q2_mean: {q2_mean:.2f}")

                if args.track:
                    for k, v in log_data.items():
                        log_buffer.setdefault(k, deque(maxlen=20)).append(v)

                    avg_logs = {k: np.mean(v) for k, v in log_buffer.items() if "charts/episodic" not in k}
                    if "charts/episodic_return" in log_buffer:
                        avg_logs["charts/episodic_return"] = np.mean(log_buffer["charts/episodic_return"])
                    if "charts/episodic_length" in log_buffer:
                        avg_logs["charts/episodic_length"] = np.mean(log_buffer["charts/episodic_length"])

                    wandb.log(avg_logs, step=global_step)

    envs.close()
    writer.close()
    if args.track:
        wandb.finish()
