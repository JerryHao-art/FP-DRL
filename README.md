# FP-DRL: Flow-based Policy With Distributional Reinforcement Learning in Trajectory Optimization

[[arXiv]](https://arxiv.org/abs/2604.00977)

## Overview

FP-DRL models the policy using flow matching, which offers both computational efficiency and the capacity to fit complex distributions. Additionally, it employs a distributional RL approach to model and optimize the entire return distribution, thereby more effectively guiding multimodal policy updates and improving agent performance. Experimental results on MuJoCo benchmarks demonstrate that FP-DRL achieves state-of-the-art (SOTA) performance in most MuJoCo control tasks while exhibiting superior representation capability of the flow policy.

## Results

![Experimental results on MuJoCo benchmarks](./assets/results.png)

[//]: # (<iframe src="assets/FP-DRL-Results.pdf" width="100%" height="600px"></iframe>)
### Key Features

- **Transformer Flow Actor**: Velocity network reparameterized as a Transformer decoder with cross-attention, supporting exact log-probability computation via `jax.linearize`.
- **Distributional Quantile Critic**: IQN-style quantile regression critic with cosine embedding, providing a full return distribution rather than a single point estimate.
- **CrossQ Joint Forward Pass**: Batch current and next observations through the critic in a single forward pass for improved training efficiency.
- **BatchRenorm**: Used in both actor and critic for stable optimization.
- **Risk-Sensitive Policy**: Supports multiple risk measures including CVaR, Wang transform, CPW, and power distortion.

## Get Started

### Dependencies

The codebase is built on **JAX/Flax** and uses MuJoCo environments via Gymnasium. Install all dependencies:

``` bash
pip install -r requirements.txt
```

### Training

All algorithms are located in the `algorithms/` directory. Run the corresponding file directly:

#### FP-DRL (Ours)
``` bash
cd algorithms
python FP-DRL.py --env_id Humanoid-v4 --seed 12345
```

#### Baselines

Run SAC:
``` bash
python SAC.py --env_id Humanoid-v4 --seed 42
```

Run TD3:
``` bash
python TD3.py --env_id Humanoid-v4 --seed 1
```

Run PPO:
``` bash
python PPO.py --env_id HalfCheetah-v4 --seed 42
```

Run DSAC-T:
``` bash
python DSAC_T.py --env_id Humanoid-v4 --seed 42
```

Run DACER:
``` bash
python DACER.py --env_id Humanoid-v4 --seed 42
```

Run SAC Flow:
``` bash
python SAC_Flow.py --env_id Humanoid-v4 --seed 3407
```

### Project Structure

```
FP-DRL/
├── algorithms/
│   ├── FP-DRL.py          # FP-DRL: Distributional SAC + Transformer Flow Actor (Ours)
│   ├── SAC.py             # Soft Actor-Critic (Gaussian policy)
│   ├── TD3.py             # Twin Delayed DDPG
│   ├── PPO.py             # Proximal Policy Optimization
│   ├── DSAC_T.py          # Distributional SAC-Twin (Gaussian policy)
│   ├── DACER.py           # Diffusion Actor-Critic with Entropy Regularization
│   └── SAC_Flow.py        # SAC Flow (CrossQ + Transformer Flow Actor)
├── cleanrl_utils/         # Utility modules (replay buffer, plotting, etc.)
└── README.md
```

## Cite Our Work
```
@article{hao2026fpdrl,
      title={Flow-based Policy With Distributional Reinforcement Learning in Trajectory Optimization},
      author={Ruijie Hao and Longfei Zhang and Yang Dai and Yang Ma and Xingxing Liang and Guangquan Cheng},
      year={2026},
      eprint={2604.00977},
      archivePrefix={arXiv},
      url={https://arxiv.org/abs/2604.00977},
}
```

## Acknowledgments
This codebase is developed based on [CleanRL](https://github.com/vwxyzjn/cleanrl) and [SAC Flow](https://arxiv.org/abs/2509.25756). If you find our work useful, please consider citing their works as well.
