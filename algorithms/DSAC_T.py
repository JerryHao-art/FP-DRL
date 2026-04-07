# DSACT - Distributional Soft Actor-Critic (Twin) with Distributional Q-Value Critics
# Gaussian policy + distributional Q (mean + std) following the DSACT algorithm
# Ported from the DACER codebase (relax framework) to the SAC-FLOW CleanRL-style framework
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '4')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import random
import time
import collections
from dataclasses import dataclass
from functools import partial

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


@dataclass
class Args:
    exp_name: str = "dsact"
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
    alpha_lr: float = 3e-4
    """the learning rate of the entropy coefficient optimizer"""
    reward_scale: float = 0.2
    """reward scaling factor (important for distributional Q)"""
    policy_delay: int = 2
    """policy is updated after this many critic updates"""
    hidden_dim: int = 256
    """hidden dimension for networks"""
    num_layers: int = 3
    """number of hidden layers"""
    log_freq: int = 5000
    """how often to log scores"""

    # wandb
    wandb_project_name: str = "dsact-fromscratch"
    """the wandb's project name"""
    wandb_entity: str = ""
    """the entity (team) of wandb's project"""


def _patch_mujoco_xml(env_id):
    """Create a patched MuJoCo XML without attributes incompatible with newer MuJoCo versions."""
    import re
    import tempfile
    import gymnasium.envs.mujoco as mj_module
    from pathlib import Path

    assets_dir = Path(mj_module.__file__).parent / "assets"
    env_base = env_id.split("-")[0].lower()
    xml_map = {
        "swimmer": "swimmer.xml", "hopper": "hopper.xml",
        "walker2d": "walker2d.xml", "halfcheetah": "half_cheetah.xml",
        "ant": "ant.xml", "humanoid": "humanoid.xml",
        "humanoidstandup": "humanoidstandup.xml",
        "reacher": "reacher.xml", "pusher": "pusher.xml",
        "invertedpendulum": "inverted_pendulum.xml",
        "inverteddoublependulum": "inverted_double_pendulum.xml",
    }
    xml_name = xml_map.get(env_base, f"{env_base}.xml")
    xml_path = assets_dir / xml_name

    content = xml_path.read_text()
    patched = re.sub(r'\s+collision="[^"]*"', '', content)

    try:
        patched_path = assets_dir / f"_patched_{xml_name}"
        patched_path.write_text(patched)
    except PermissionError:
        patched_path = Path(tempfile.mkdtemp()) / xml_name
        patched_path.write_text(patched)
    return str(patched_path)


def make_env(env_id, seed, idx, capture_video, run_name):
    def thunk():
        kwargs = {}
        if capture_video and idx == 0:
            kwargs["render_mode"] = "rgb_array"

        try:
            env = gym.make(env_id, **kwargs)
        except ValueError as e:
            if "unrecognized attribute" in str(e):
                xml_file = _patch_mujoco_xml(env_id)
                env = gym.make(env_id, xml_file=xml_file, **kwargs)
            else:
                raise

        if capture_video and idx == 0:
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        return env

    return thunk


class DistributionalQNetwork(nn.Module):
    """Distributional Q network that outputs (mean, std) of Q-value distribution."""
    hidden_dim: int = 256
    num_layers: int = 3

    @nn.compact
    def __call__(self, obs: jnp.ndarray, action: jnp.ndarray):
        x = jnp.concatenate([obs, action], -1)
        for _ in range(self.num_layers):
            x = nn.Dense(self.hidden_dim)(x)
            x = nn.gelu(x, approximate=False)
        output = nn.Dense(2)(x)
        mean = output[..., 0]
        std = nn.softplus(output[..., 1])
        return mean, std


class Actor(nn.Module):
    """Squashed Gaussian policy network."""
    action_dim: int
    action_scale: jnp.ndarray
    action_bias: jnp.ndarray
    hidden_dim: int = 256
    num_layers: int = 3
    log_std_min: float = -20.0
    log_std_max: float = 0.5

    @nn.compact
    def __call__(self, x):
        for _ in range(self.num_layers):
            x = nn.Dense(self.hidden_dim)(x)
            x = nn.gelu(x, approximate=False)
        mean = nn.Dense(self.action_dim)(x)
        log_std = nn.Dense(self.action_dim)(x)
        log_std = jnp.clip(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std


class TrainState(TrainState):
    target_params: flax.core.FrozenDict


def sample_action_and_log_prob(mean, log_std, action_scale, action_bias, key):
    std = jnp.exp(log_std)
    normal_sample = jax.random.normal(key, mean.shape)
    x_t = mean + std * normal_sample
    y_t = jnp.tanh(x_t)
    action = y_t * action_scale + action_bias
    log_prob = jax.scipy.stats.norm.logpdf(normal_sample, 0, 1).sum(axis=-1, keepdims=True)
    log_prob -= jnp.log(action_scale * (1 - y_t ** 2) + 1e-6).sum(axis=-1, keepdims=True)
    return action, log_prob


def q_sample_from_distribution(key, q_mean, q_std):
    """Sample a Q-value from the distributional Q network output."""
    z = jax.random.normal(key, q_mean.shape)
    z = jnp.clip(z, -3.0, 3.0)
    q_value = q_mean + q_std * z
    return q_value


if __name__ == "__main__":
    args = tyro.cli(Args)
    run_name = f"{args.env_id}__dsact__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=f"{args.wandb_project_name}-{args.env_id}",
            entity=args.wandb_entity,
            sync_tensorboard=False,
            config=vars(args),
            name=run_name,
            group="dsact"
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
    key, actor_key, qf1_key, qf2_key, alpha_key = jax.random.split(key, 5)

    # Environment setup
    envs = gym.vector.SyncVectorEnv([make_env(args.env_id, args.seed, 0, args.capture_video, run_name)])
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    max_action = float(envs.single_action_space.high[0])
    envs.single_observation_space.dtype = np.float32
    obs_dim = np.prod(envs.single_observation_space.shape)
    act_dim = np.prod(envs.single_action_space.shape)
    action_scale = jnp.array((envs.action_space.high - envs.action_space.low) / 2.0)
    action_bias = jnp.array((envs.action_space.high + envs.action_space.low) / 2.0)
    target_entropy = -float(act_dim)

    rb = ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device="cpu",
        handle_timeout_termination=False,
    )

    obs, _ = envs.reset(seed=args.seed)

    # Network instantiation
    actor = Actor(
        action_dim=act_dim,
        action_scale=action_scale,
        action_bias=action_bias,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    )
    actor_state = TrainState.create(
        apply_fn=actor.apply,
        params=actor.init(actor_key, obs),
        target_params=actor.init(actor_key, obs),
        tx=optax.adam(learning_rate=args.policy_lr),
    )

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

    # Alpha (log_alpha as trainable parameter)
    log_alpha = jnp.array(1.0, dtype=jnp.float32)
    alpha_optimizer = optax.adam(learning_rate=args.alpha_lr)
    alpha_opt_state = alpha_optimizer.init(log_alpha)

    # Distributional Q std tracking
    mean_q1_std = jnp.float32(-1.0)
    mean_q2_std = jnp.float32(-1.0)

    actor_params_count = sum(x.size for x in jax.tree_util.tree_leaves(actor_state.params))
    qf_params_count = sum(x.size for x in jax.tree_util.tree_leaves(qf1_state.params)) + \
                       sum(x.size for x in jax.tree_util.tree_leaves(qf2_state.params))
    print("!!================================================")
    print(f"DSACT - Distributional SAC (Twin)")
    print(f"Actor parameters: {actor_params_count:,}, Critic parameters: {qf_params_count:,}")
    print(f"Reward scale: {args.reward_scale}, Policy delay: {args.policy_delay}")
    print("!!================================================")

    actor.apply = jax.jit(actor.apply)
    qf.apply = jax.jit(qf.apply)

    @jax.jit
    def update_critic(
        qf1_state: TrainState,
        qf2_state: TrainState,
        actor_state: TrainState,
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
        alpha = jnp.exp(log_alpha)
        rewards = rewards * args.reward_scale

        # Next action from target policy
        next_mean, next_log_std = actor.apply(actor_state.target_params, next_observations)
        next_actions, next_log_prob = sample_action_and_log_prob(
            next_mean, next_log_std, action_scale, action_bias, next_action_key
        )

        # Target Q values (distributional)
        next_q1_mean, next_q1_std = qf.apply(qf1_state.target_params, next_observations, next_actions)
        next_q2_mean, next_q2_std = qf.apply(qf2_state.target_params, next_observations, next_actions)

        # Sample from target Q distribution
        next_q1_sample = q_sample_from_distribution(q1_sample_key, next_q1_mean, next_q1_std)
        next_q2_sample = q_sample_from_distribution(q2_sample_key, next_q2_mean, next_q2_std)

        # Take minimum
        next_q_mean = jnp.minimum(next_q1_mean, next_q2_mean)
        next_q_sample = jnp.where(next_q1_mean < next_q2_mean, next_q1_sample, next_q2_sample)

        # Bellman targets
        q_target = next_q_mean - alpha * next_log_prob.reshape(-1)
        q_target_sample = next_q_sample - alpha * next_log_prob.reshape(-1)
        q_backup = rewards + (1 - terminations) * args.gamma * q_target
        q_backup_sample = rewards + (1 - terminations) * args.gamma * q_target_sample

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
    def update_actor_and_alpha(
        actor_state: TrainState,
        qf1_state: TrainState,
        qf2_state: TrainState,
        log_alpha: jnp.ndarray,
        alpha_opt_state: optax.OptState,
        observations: jnp.ndarray,
        key: jnp.ndarray,
    ):
        key, sample_key = jax.random.split(key, 2)

        def actor_loss_fn(actor_params):
            mean, log_std = actor.apply(actor_params, observations)
            actions, log_prob = sample_action_and_log_prob(
                mean, log_std, action_scale, action_bias, sample_key
            )
            q1_mean, _ = qf.apply(qf1_state.params, observations, actions)
            q2_mean, _ = qf.apply(qf2_state.params, observations, actions)
            q_mean = jnp.minimum(q1_mean, q2_mean)
            actor_loss = jnp.mean(jnp.exp(log_alpha) * log_prob.reshape(-1) - q_mean)
            return actor_loss, log_prob

        (actor_loss, log_prob), actor_grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(actor_state.params)
        actor_state = actor_state.apply_gradients(grads=actor_grads)

        # Alpha loss
        mean_log_prob = jnp.mean(log_prob)
        alpha_loss = -jnp.mean(log_alpha * (mean_log_prob + target_entropy))
        alpha_grads = jax.grad(lambda la: -jnp.mean(la * (mean_log_prob + target_entropy)))(log_alpha)
        alpha_updates, alpha_opt_state = alpha_optimizer.update(alpha_grads, alpha_opt_state)
        log_alpha = optax.apply_updates(log_alpha, alpha_updates)

        # Soft update target networks
        actor_state = actor_state.replace(
            target_params=optax.incremental_update(actor_state.params, actor_state.target_params, args.tau)
        )
        qf1_state = qf1_state.replace(
            target_params=optax.incremental_update(qf1_state.params, qf1_state.target_params, args.tau)
        )
        qf2_state = qf2_state.replace(
            target_params=optax.incremental_update(qf2_state.params, qf2_state.target_params, args.tau)
        )

        return (actor_state, qf1_state, qf2_state, log_alpha, alpha_opt_state,
                actor_loss, alpha_loss, -mean_log_prob, key)

    # Training loop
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
            mean, log_std = actor.apply(actor_state.params, obs)
            actions, _ = sample_action_and_log_prob(
                mean, log_std, action_scale, action_bias, sample_key
            )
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

            (qf1_state, qf2_state, mean_q1_std, mean_q2_std,
             q1_loss, q2_loss, q1_mean_val, q1_std_val,
             q2_mean_val, q2_std_val, key) = update_critic(
                qf1_state,
                qf2_state,
                actor_state,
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

            actor_loss_value = 0.0
            alpha_loss_value = 0.0
            entropy_val = 0.0
            if n_updates % args.policy_delay == 0:
                (actor_state, qf1_state, qf2_state, log_alpha, alpha_opt_state,
                 actor_loss_value, alpha_loss_value, entropy_val, key) = update_actor_and_alpha(
                    actor_state,
                    qf1_state,
                    qf2_state,
                    log_alpha,
                    alpha_opt_state,
                    data.observations.numpy(),
                    key,
                )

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

                if isinstance(actor_loss_value, jnp.ndarray):
                    writer.add_scalar("losses/actor_loss", actor_loss_value.item(), global_step)
                    writer.add_scalar("losses/alpha_loss", alpha_loss_value.item(), global_step)
                    writer.add_scalar("losses/entropy", entropy_val.item(), global_step)

                sps = int(global_step / (time.time() - start_time))
                print(f"SPS: {sps}")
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
                        actor_state.params,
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
