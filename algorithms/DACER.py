# DACER - Diffusion Actor-Critic with Entropy Regularization
# Diffusion-based policy (DDPM) + distributional Q (mean + std)
# Exploration via additive noise scaled by learnable alpha, entropy estimated by GMM
# Ported from the DACER codebase (relax framework) to the SAC-FLOW CleanRL-style framework
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
import math
import random
import time
import collections
from dataclasses import dataclass
from typing import Tuple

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

from cleanrl_utils.buffers import ReplayBuffer


# ==================== Hyperparameters ====================

@dataclass
class Args:
    exp_name: str = "dacer"
    """the name of this experiment"""
    seed: int = 42
    """seed of the experiment"""
    track: bool = True
    """if toggled, this experiment will be tracked with Weights and Biases"""
    capture_video: bool = False
    """whether to capture videos of the agent performances"""
    save_model: bool = True
    """whether to save model"""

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
    """target smoothing coefficient"""
    batch_size: int = 512
    """the batch size of sample from the replay memory"""
    learning_starts: int = 50000
    """timestep to start learning"""
    policy_lr: float = 1e-4
    """the learning rate of the policy network optimizer"""
    q_lr: float = 1e-4
    """the learning rate of the Q network optimizer"""
    alpha_lr: float = 3e-2
    """the learning rate of the exploration alpha optimizer"""
    reward_scale: float = 0.2
    """reward scaling factor"""
    policy_delay: int = 2
    """policy is updated after this many critic updates"""
    delay_alpha_update: int = 10000
    """alpha is updated after this many critic updates"""
    hidden_dim: int = 256
    """hidden dimension for Q networks"""
    num_layers: int = 3
    """number of hidden layers for Q networks"""
    diffusion_hidden_dim: int = 256
    """hidden dimension for diffusion policy network"""
    diffusion_num_layers: int = 3
    """number of hidden layers for diffusion policy"""
    diffusion_steps: int = 20
    """number of diffusion timesteps"""
    time_embed_dim: int = 16
    """dimension of sinusoidal time embedding"""
    exploration_noise_scale: float = 0.15
    """scale of exploration noise added to diffusion output"""
    num_entropy_samples: int = 200
    """number of action samples for GMM entropy estimation"""
    gmm_components: int = 3
    """number of GMM components for entropy estimation"""
    log_freq: int = 5000
    """how often to log scores"""

    # wandb
    wandb_project_name: str = "dacer-fromscratch"
    """the wandb's project name"""
    wandb_entity: str = ""
    """the entity (team) of wandb's project"""


# ==================== Utility Functions ====================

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


def mish(x):
    return x * jnp.tanh(jax.nn.softplus(x))


def scaled_sinusoidal_encoding(t, dim, theta=10000, batch_shape=None):
    """Sinusoidal positional encoding for diffusion timestep."""
    assert dim % 2 == 0
    scale = 1.0 / dim ** 0.5
    half_dim = dim // 2
    freq_seq = jnp.arange(half_dim) / half_dim
    inv_freq = theta ** -freq_seq
    emb = jnp.einsum('..., j -> ... j', t, inv_freq)
    emb = jnp.concatenate([jnp.sin(emb), jnp.cos(emb)], axis=-1)
    emb *= scale
    if batch_shape is not None:
        emb = jnp.broadcast_to(emb, (*batch_shape, dim))
    return emb


# ==================== Diffusion (DDPM VP Schedule) ====================

def vp_beta_schedule(timesteps):
    t = np.arange(1, timesteps + 1)
    T = timesteps
    b_max = 10.0
    b_min = 0.1
    alpha = np.exp(-b_min / T - 0.5 * (b_max - b_min) * (2 * t - 1) / T ** 2)
    betas = 1 - alpha
    return betas


def precompute_diffusion_coefficients(num_timesteps):
    """Precompute all beta schedule coefficients for DDPM."""
    betas = vp_beta_schedule(num_timesteps)
    alphas = 1.0 - betas
    alphas_cumprod = np.cumprod(alphas, axis=0)
    alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])

    sqrt_alphas_cumprod = np.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - alphas_cumprod)
    sqrt_recip_alphas_cumprod = np.sqrt(1.0 / alphas_cumprod)
    sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / alphas_cumprod - 1)

    posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
    posterior_log_variance_clipped = np.log(np.maximum(posterior_variance, 1e-20))
    posterior_mean_coef1 = betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
    posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - alphas_cumprod)

    return {
        'sqrt_recip_alphas_cumprod': jnp.array(sqrt_recip_alphas_cumprod),
        'sqrt_recipm1_alphas_cumprod': jnp.array(sqrt_recipm1_alphas_cumprod),
        'posterior_log_variance_clipped': jnp.array(posterior_log_variance_clipped),
        'posterior_mean_coef1': jnp.array(posterior_mean_coef1),
        'posterior_mean_coef2': jnp.array(posterior_mean_coef2),
    }


def p_mean_variance(coefs, t, x, noise_pred):
    """Compute the mean and variance for the reverse diffusion step."""
    x_recon = x * coefs['sqrt_recip_alphas_cumprod'][t] - noise_pred * coefs['sqrt_recipm1_alphas_cumprod'][t]
    x_recon = jnp.clip(x_recon, -1, 1)
    model_mean = x_recon * coefs['posterior_mean_coef1'][t] + x * coefs['posterior_mean_coef2'][t]
    model_log_variance = coefs['posterior_log_variance_clipped'][t]
    return model_mean, model_log_variance


def p_sample_loop(key, model_fn, shape, num_timesteps, coefs):
    """Full reverse diffusion sampling from noise to action."""
    x_key, noise_key = jax.random.split(key)
    x = jax.random.normal(x_key, shape)
    noise = jax.random.normal(noise_key, (num_timesteps, *shape))

    def body_fn(x, inputs):
        t, noise_t = inputs
        noise_pred = model_fn(t, x)
        model_mean, model_log_variance = p_mean_variance(coefs, t, x, noise_pred)
        x = model_mean + (t > 0) * jnp.exp(0.5 * model_log_variance) * noise_t
        return x, None

    timesteps = jnp.arange(num_timesteps)[::-1]
    x, _ = jax.lax.scan(body_fn, x, (timesteps, noise))
    return x


# ==================== GMM Entropy Estimation ====================

def estimate_entropy_gmm(actions, num_components=3):
    """
    Estimate entropy of the policy using a Gaussian Mixture Model.
    actions: numpy array of shape (batch_size, num_samples, action_dim)
    """
    from sklearn.mixture import GaussianMixture
    total_entropy = []
    for action in actions:
        gmm = GaussianMixture(n_components=num_components, covariance_type='full', random_state=42)
        gmm.fit(action)
        weights = gmm.weights_
        entropies = []
        for i in range(gmm.n_components):
            cov_matrix = gmm.covariances_[i]
            d = cov_matrix.shape[0]
            entropy = 0.5 * d * (1 + np.log(2 * np.pi)) + 0.5 * np.linalg.slogdet(cov_matrix)[1]
            entropies.append(entropy)
        entropy = -np.sum(weights * np.log(weights + 1e-10)) + np.sum(weights * np.array(entropies))
        total_entropy.append(entropy)
    return np.mean(total_entropy).astype(np.float32)


# ==================== Network Definitions ====================

class DistributionalQNetwork(nn.Module):
    """Distributional Q network that outputs (mean, std) of Q-value distribution."""
    hidden_dim: int = 256
    num_layers: int = 3

    @nn.compact
    def __call__(self, obs: jnp.ndarray, action: jnp.ndarray):
        x = jnp.concatenate([obs, action], -1)
        for _ in range(self.num_layers):
            x = nn.Dense(self.hidden_dim)(x)
            x = mish(x)
        output = nn.Dense(2)(x)
        mean = output[..., 0]
        std = nn.softplus(output[..., 1])
        return mean, std


class DiffusionPolicyNet(nn.Module):
    """
    MLP noise prediction network for DDPM diffusion policy.
    Takes (obs, noisy_action, timestep) -> predicted noise.
    Uses sinusoidal time embedding with MLP refinement (matching DACERPolicyNet).
    """
    action_dim: int
    hidden_dim: int = 256
    num_layers: int = 3
    time_embed_dim: int = 16

    @nn.compact
    def __call__(self, obs: jnp.ndarray, noisy_action: jnp.ndarray, timestep: jnp.ndarray):
        te = scaled_sinusoidal_encoding(timestep, dim=self.time_embed_dim, batch_shape=obs.shape[:-1])
        te = nn.Dense(self.time_embed_dim * 2)(te)
        te = mish(te)
        te = nn.Dense(self.time_embed_dim)(te)

        x = jnp.concatenate([obs, noisy_action, te], axis=-1)
        for _ in range(self.num_layers):
            x = nn.Dense(self.hidden_dim)(x)
            x = mish(x)
        x = nn.Dense(self.action_dim)(x)
        return x


class TrainState(TrainState):
    target_params: flax.core.FrozenDict


def q_sample_from_distribution(key, q_mean, q_std):
    """Sample a Q-value from the distributional Q network output."""
    z = jax.random.normal(key, q_mean.shape)
    z = jnp.clip(z, -3.0, 3.0)
    q_value = q_mean + q_std * z
    return q_value


# ==================== Main ====================

if __name__ == "__main__":
    args = tyro.cli(Args)
    run_name = f"{args.env_id}__dacer__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=f"{args.wandb_project_name}-{args.env_id}",
            entity=args.wandb_entity,
            sync_tensorboard=False,
            config=vars(args),
            name=run_name,
            group="dacer"
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # Seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    key = jax.random.PRNGKey(args.seed)
    key, policy_key, qf1_key, qf2_key = jax.random.split(key, 4)

    # Environment setup
    envs = gym.vector.SyncVectorEnv([make_env(args.env_id, args.seed, 0, args.capture_video, run_name)])
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    envs.single_observation_space.dtype = np.float32
    obs_dim = np.prod(envs.single_observation_space.shape)
    act_dim = int(np.prod(envs.single_action_space.shape))
    action_scale = jnp.array((envs.action_space.high - envs.action_space.low) / 2.0)
    action_bias = jnp.array((envs.action_space.high + envs.action_space.low) / 2.0)
    target_entropy = -float(act_dim) * 0.9

    rb = ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device="cpu",
        handle_timeout_termination=False,
    )

    obs, _ = envs.reset(seed=args.seed)

    # Precompute diffusion coefficients
    diffusion_coefs = precompute_diffusion_coefficients(args.diffusion_steps)

    # Network instantiation - Distributional Q
    qf = DistributionalQNetwork(hidden_dim=args.hidden_dim, num_layers=args.num_layers)
    sample_action = envs.action_space.sample()
    qf1_state = TrainState.create(
        apply_fn=qf.apply,
        params=qf.init(qf1_key, obs, sample_action),
        target_params=qf.init(qf1_key, obs, sample_action),
        tx=optax.adam(learning_rate=args.q_lr),
    )
    qf2_state = TrainState.create(
        apply_fn=qf.apply,
        params=qf.init(qf2_key, obs, sample_action),
        target_params=qf.init(qf2_key, obs, sample_action),
        tx=optax.adam(learning_rate=args.q_lr),
    )

    # Network instantiation - Diffusion Policy
    policy_net = DiffusionPolicyNet(
        action_dim=act_dim,
        hidden_dim=args.diffusion_hidden_dim,
        num_layers=args.diffusion_num_layers,
        time_embed_dim=args.time_embed_dim,
    )
    dummy_noisy_act = jnp.zeros((1, act_dim))
    dummy_timestep = jnp.array(0)
    policy_state = TrainState.create(
        apply_fn=policy_net.apply,
        params=policy_net.init(policy_key, obs, dummy_noisy_act, dummy_timestep),
        target_params=policy_net.init(policy_key, obs, dummy_noisy_act, dummy_timestep),
        tx=optax.adam(learning_rate=args.policy_lr),
    )

    # Alpha (log_alpha for exploration noise) - initial alpha = 3
    log_alpha = jnp.array(math.log(3.0), dtype=jnp.float32)
    alpha_optimizer = optax.adam(learning_rate=args.alpha_lr)
    alpha_opt_state = alpha_optimizer.init(log_alpha)

    # Distributional Q std tracking
    mean_q1_std = jnp.float32(-1.0)
    mean_q2_std = jnp.float32(-1.0)

    # Entropy estimate
    current_entropy = jnp.float32(0.0)

    policy_params_count = sum(x.size for x in jax.tree_util.tree_leaves(policy_state.params))
    qf_params_count = sum(x.size for x in jax.tree_util.tree_leaves(qf1_state.params)) + \
                       sum(x.size for x in jax.tree_util.tree_leaves(qf2_state.params))
    print("!!================================================")
    print(f"DACER - Diffusion Actor-Critic with Entropy Regularization")
    print(f"Policy parameters: {policy_params_count:,}, Critic parameters: {qf_params_count:,}")
    print(f"Diffusion steps: {args.diffusion_steps}, Reward scale: {args.reward_scale}")
    print(f"Policy delay: {args.policy_delay}, Alpha delay: {args.delay_alpha_update}")
    print(f"Target entropy: {target_entropy:.2f}")
    print("!!================================================")

    qf.apply = jax.jit(qf.apply)

    # ==================== Diffusion Action Sampling ====================

    @jax.jit
    def get_diffusion_action(policy_params, obs, key, log_alpha):
        """Sample action using reverse diffusion + exploration noise."""
        def model_fn(t, x):
            return policy_net.apply(policy_params, obs, x, t)

        key, sample_key, noise_key = jax.random.split(key, 3)
        action = p_sample_loop(sample_key, model_fn, (*obs.shape[:-1], act_dim), args.diffusion_steps, diffusion_coefs)
        action = action + jax.random.normal(noise_key, action.shape) * jnp.exp(log_alpha) * args.exploration_noise_scale
        action = jnp.clip(action, -1.0, 1.0)
        return action * action_scale + action_bias, key

    @jax.jit
    def get_deterministic_action(policy_params, obs, key):
        """Sample action without exploration noise."""
        def model_fn(t, x):
            return policy_net.apply(policy_params, obs, x, t)

        action = p_sample_loop(key, model_fn, (*obs.shape[:-1], act_dim), args.diffusion_steps, diffusion_coefs)
        action = jnp.clip(action, -1.0, 1.0)
        return action * action_scale + action_bias

    def get_action_for_entropy(policy_params, obs, key, log_alpha):
        """Generate many action samples for GMM entropy estimation (not jitted, returns numpy)."""
        keys = jax.random.split(key, args.num_entropy_samples)

        @jax.jit
        def single_sample(k):
            def model_fn(t, x):
                return policy_net.apply(policy_params, obs, x, t)
            k, noise_key = jax.random.split(k)
            action = p_sample_loop(k, model_fn, (*obs.shape[:-1], act_dim), args.diffusion_steps, diffusion_coefs)
            action = action + jax.random.normal(noise_key, action.shape) * jnp.exp(log_alpha) * args.exploration_noise_scale
            return jnp.clip(action, -1.0, 1.0)

        actions = jax.vmap(single_sample)(keys)  # (num_samples, batch, act_dim)
        actions = jnp.transpose(actions, (1, 0, 2))  # (batch, num_samples, act_dim)
        return np.array(jax.device_get(actions))

    # ==================== Update Functions ====================

    @jax.jit
    def update_critic(
        qf1_state: TrainState,
        qf2_state: TrainState,
        policy_state: TrainState,
        log_alpha: jnp.ndarray,
        mean_q1_std: jnp.ndarray,
        mean_q2_std: jnp.ndarray,
        observations: jnp.ndarray,
        actions: jnp.ndarray,
        next_observations: jnp.ndarray,
        rewards: jnp.ndarray,
        terminations: jnp.ndarray,
        key: jnp.ndarray,
    ):
        key, next_action_key, q1_sample_key, q2_sample_key = jax.random.split(key, 4)
        rewards = rewards * args.reward_scale

        # Next action from current policy (DACER uses current policy, not target)
        def model_fn(t, x):
            return policy_net.apply(policy_state.params, next_observations, x, t)

        next_action_key, noise_key = jax.random.split(next_action_key)
        next_actions_raw = p_sample_loop(
            next_action_key, model_fn,
            (*next_observations.shape[:-1], act_dim),
            args.diffusion_steps, diffusion_coefs
        )
        next_actions_raw = jnp.clip(next_actions_raw, -1.0, 1.0)
        next_actions = next_actions_raw * action_scale + action_bias

        # Target Q values (distributional) - no entropy term for DACER
        next_q1_mean, next_q1_std = qf.apply(qf1_state.target_params, next_observations, next_actions)
        next_q2_mean, next_q2_std = qf.apply(qf2_state.target_params, next_observations, next_actions)

        next_q1_sample = q_sample_from_distribution(q1_sample_key, next_q1_mean, next_q1_std)
        next_q2_sample = q_sample_from_distribution(q2_sample_key, next_q2_mean, next_q2_std)

        next_q_mean = jnp.minimum(next_q1_mean, next_q2_mean)
        next_q_sample = jnp.where(next_q1_mean < next_q2_mean, next_q1_sample, next_q2_sample)

        # No entropy in Bellman target for DACER
        q_backup = rewards + (1 - terminations) * args.gamma * next_q_mean
        q_backup_sample = rewards + (1 - terminations) * args.gamma * next_q_sample

        # Distributional Q loss
        def q_loss_fn(q_params, mean_q_std):
            q_mean, q_std = qf.apply(q_params, observations, actions)
            new_mean_q_std = jnp.mean(q_std)
            mean_q_std = jax.lax.stop_gradient(
                (mean_q_std == -1.0) * new_mean_q_std +
                (mean_q_std != -1.0) * (args.tau * new_mean_q_std + (1 - args.tau) * mean_q_std)
            )
            q_backup_bounded = jax.lax.stop_gradient(
                q_mean + jnp.clip(q_backup_sample - q_mean, -3 * mean_q_std, 3 * mean_q_std)
            )
            q_std_detach = jax.lax.stop_gradient(jnp.maximum(q_std, 0.0))
            epsilon = 0.1
            q_loss = -(mean_q_std ** 2 + epsilon) * jnp.mean(
                q_mean * jax.lax.stop_gradient(q_backup - q_mean) / (q_std_detach ** 2 + epsilon) +
                q_std * ((jax.lax.stop_gradient(q_mean) - q_backup_bounded) ** 2 - q_std_detach ** 2) / (q_std_detach ** 3 + epsilon)
            )
            return q_loss, (q_mean, q_std, mean_q_std)

        (q1_loss, (q1_mean, q1_std, mean_q1_std)), q1_grads = jax.value_and_grad(
            q_loss_fn, has_aux=True
        )(qf1_state.params, mean_q1_std)
        (q2_loss, (q2_mean, q2_std, mean_q2_std)), q2_grads = jax.value_and_grad(
            q_loss_fn, has_aux=True
        )(qf2_state.params, mean_q2_std)

        qf1_state = qf1_state.apply_gradients(grads=q1_grads)
        qf2_state = qf2_state.apply_gradients(grads=q2_grads)

        return (qf1_state, qf2_state, mean_q1_std, mean_q2_std,
                q1_loss, q2_loss, jnp.mean(q1_mean), jnp.mean(q1_std),
                jnp.mean(q2_mean), jnp.mean(q2_std), key)

    @jax.jit
    def update_actor(
        policy_state: TrainState,
        qf1_state: TrainState,
        qf2_state: TrainState,
        log_alpha: jnp.ndarray,
        observations: jnp.ndarray,
        key: jnp.ndarray,
    ):
        key, action_key = jax.random.split(key, 2)

        def actor_loss_fn(policy_params):
            def model_fn(t, x):
                return policy_net.apply(policy_params, observations, x, t)

            action_key_local, noise_key = jax.random.split(action_key)
            actions_raw = p_sample_loop(
                action_key_local, model_fn,
                (*observations.shape[:-1], act_dim),
                args.diffusion_steps, diffusion_coefs
            )
            actions_raw = actions_raw + jax.random.normal(noise_key, actions_raw.shape) * jnp.exp(log_alpha) * args.exploration_noise_scale
            actions_raw = jnp.clip(actions_raw, -1.0, 1.0)
            actions = actions_raw * action_scale + action_bias

            q1_mean, _ = qf.apply(qf1_state.params, observations, actions)
            q2_mean, _ = qf.apply(qf2_state.params, observations, actions)
            q_mean = jnp.minimum(q1_mean, q2_mean)
            return -jnp.mean(q_mean)

        actor_loss, policy_grads = jax.value_and_grad(actor_loss_fn)(policy_state.params)
        policy_state = policy_state.apply_gradients(grads=policy_grads)

        # Soft update target Q networks
        qf1_state = qf1_state.replace(
            target_params=optax.incremental_update(qf1_state.params, qf1_state.target_params, args.tau)
        )
        qf2_state = qf2_state.replace(
            target_params=optax.incremental_update(qf2_state.params, qf2_state.target_params, args.tau)
        )

        return policy_state, qf1_state, qf2_state, actor_loss, key

    def update_alpha(log_alpha, alpha_opt_state, entropy):
        """Update alpha based on GMM entropy estimate (not jitted - uses numpy entropy)."""
        alpha_loss = -log_alpha * (-entropy + target_entropy)

        alpha_grad = jax.grad(lambda la: -la * (-entropy + target_entropy))(log_alpha)
        alpha_updates, alpha_opt_state = alpha_optimizer.update(alpha_grad, alpha_opt_state)
        log_alpha = optax.apply_updates(log_alpha, alpha_updates)

        return log_alpha, alpha_opt_state, alpha_loss

    # ==================== Training Loop ====================

    start_time = time.time()
    completed_episodes = 0
    all_episode_returns = []
    log_buffer = {}
    n_updates = 0

    for global_step in range(args.total_timesteps):
        if global_step < args.learning_starts:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            key, sample_key = jax.random.split(key, 2)
            actions, key = get_diffusion_action(policy_state.params, obs, sample_key, log_alpha)
            actions = np.array(jax.device_get(actions))

        next_obs, rewards, terminations, truncations, infos = envs.step(actions)

        if "final_info" in infos:
            for info in infos["final_info"]:
                episode_return = info["episode"]["r"]
                episode_length = info["episode"]["l"]

                all_episode_returns.append(episode_return)
                completed_episodes += 1

                writer.add_scalar("charts/episodic_return", episode_return, global_step)
                writer.add_scalar("charts/episodic_length", episode_length, global_step)

                if args.track:
                    log_buffer.setdefault("charts/episodic_return", collections.deque(maxlen=20)).append(episode_return)
                    log_buffer.setdefault("charts/episodic_length", collections.deque(maxlen=20)).append(episode_length)

                if completed_episodes % 20 == 0:
                    recent_returns = np.array(all_episode_returns[-20:])
                    recent_mean = np.mean(recent_returns)
                    recent_std = np.std(recent_returns)
                    print(f"Episodes: {completed_episodes}, Recent 20 mean return: {recent_mean:.2f}, std: {recent_std:.2f}")
                break

        real_next_obs = next_obs.copy()
        for idx, trunc in enumerate(truncations):
            if trunc:
                real_next_obs[idx] = infos["final_observation"][idx]
        rb.add(obs, real_next_obs, actions, rewards, terminations, infos)

        obs = next_obs

        if global_step > args.learning_starts:
            data = rb.sample(args.batch_size)
            n_updates += 1

            # Update critic every step
            (qf1_state, qf2_state, mean_q1_std, mean_q2_std,
             q1_loss, q2_loss, q1_mean_val, q1_std_val,
             q2_mean_val, q2_std_val, key) = update_critic(
                qf1_state,
                qf2_state,
                policy_state,
                log_alpha,
                mean_q1_std,
                mean_q2_std,
                data.observations.numpy(),
                data.actions.numpy(),
                data.next_observations.numpy(),
                data.rewards.flatten().numpy(),
                data.dones.flatten().numpy(),
                key,
            )

            # Update policy every policy_delay steps
            actor_loss_value = 0.0
            if n_updates % args.policy_delay == 0:
                policy_state, qf1_state, qf2_state, actor_loss_value, key = update_actor(
                    policy_state,
                    qf1_state,
                    qf2_state,
                    log_alpha,
                    data.observations.numpy(),
                    key,
                )

            # Update alpha every delay_alpha_update steps
            alpha_loss_value = 0.0
            if n_updates % args.delay_alpha_update == 0:
                key, entropy_key = jax.random.split(key)
                sample_obs = data.observations.numpy()
                action_samples = get_action_for_entropy(
                    policy_state.params, sample_obs, entropy_key, log_alpha
                )
                current_entropy = jnp.float32(estimate_entropy_gmm(action_samples, args.gmm_components))
                log_alpha, alpha_opt_state, alpha_loss_value = update_alpha(
                    log_alpha, alpha_opt_state, current_entropy
                )
                print(f"  [Alpha update] entropy={float(current_entropy):.4f}, "
                      f"alpha={float(jnp.exp(log_alpha)):.4f}, target_entropy={target_entropy:.4f}")

            # Logging
            if global_step % args.log_freq == 0:
                writer.add_scalar("losses/qf1_loss", q1_loss.item(), global_step)
                writer.add_scalar("losses/qf2_loss", q2_loss.item(), global_step)
                writer.add_scalar("losses/q1_mean", q1_mean_val.item(), global_step)
                writer.add_scalar("losses/q1_std", q1_std_val.item(), global_step)
                writer.add_scalar("losses/q2_mean", q2_mean_val.item(), global_step)
                writer.add_scalar("losses/q2_std", q2_std_val.item(), global_step)
                writer.add_scalar("losses/mean_q1_std", mean_q1_std.item(), global_step)
                writer.add_scalar("losses/mean_q2_std", mean_q2_std.item(), global_step)

                alpha_value = jnp.exp(log_alpha).item()
                writer.add_scalar("losses/alpha", alpha_value, global_step)
                writer.add_scalar("losses/entropy", float(current_entropy), global_step)

                if isinstance(actor_loss_value, jnp.ndarray):
                    writer.add_scalar("losses/actor_loss", actor_loss_value.item(), global_step)

                sps = int(global_step / (time.time() - start_time))
                print(f"SPS: {sps}, Q1: {q1_mean_val:.2f}, Q2: {q2_mean_val:.2f}, "
                      f"alpha: {alpha_value:.4f}")
                writer.add_scalar("charts/SPS", sps, global_step)

                if args.track:
                    avg_logs = {}
                    avg_logs["losses/qf1_loss"] = q1_loss.item()
                    avg_logs["losses/qf2_loss"] = q2_loss.item()
                    avg_logs["losses/q1_mean"] = q1_mean_val.item()
                    avg_logs["losses/q1_std"] = q1_std_val.item()
                    avg_logs["losses/q2_mean"] = q2_mean_val.item()
                    avg_logs["losses/q2_std"] = q2_std_val.item()
                    avg_logs["losses/alpha"] = alpha_value
                    avg_logs["losses/entropy"] = float(current_entropy)
                    avg_logs["losses/mean_q1_std"] = mean_q1_std.item()
                    avg_logs["losses/mean_q2_std"] = mean_q2_std.item()
                    avg_logs["charts/SPS"] = sps
                    for k in ["charts/episodic_return", "charts/episodic_length"]:
                        if k in log_buffer:
                            avg_logs[k] = np.mean(log_buffer[k])
                            avg_logs[k + "_std"] = np.std(log_buffer[k])
                    wandb.log(avg_logs, step=global_step)

    if args.save_model:
        model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        with open(model_path, "wb") as f:
            f.write(
                flax.serialization.to_bytes(
                    [
                        policy_state.params,
                        qf1_state.params,
                        qf2_state.params,
                    ]
                )
            )
        print(f"model saved to {model_path}")

    if len(all_episode_returns) > 0:
        final_returns = np.array(all_episode_returns)
        mean_return = np.mean(final_returns)
        std_return = np.std(final_returns)
        max_return = np.max(final_returns)
        min_return = np.min(final_returns)

        if args.track:
            wandb.log({
                "final_stats/total_episodes": len(final_returns),
                "final_stats/mean_return": mean_return,
                "final_stats/std_return": std_return,
                "final_stats/max_return": max_return,
                "final_stats/min_return": min_return,
                "final_stats/total_timesteps": args.total_timesteps,
                "final_stats/training_time_hours": (time.time() - start_time) / 3600,
            }, step=args.total_timesteps)

    envs.close()
    writer.close()

    if args.track:
        wandb.finish()
