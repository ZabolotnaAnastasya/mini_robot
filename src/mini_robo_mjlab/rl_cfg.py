"""PPO RL runner configuration for mini_robo (ESP32-friendly actor + privileged critic)."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def mini_robo_ppo_runner_cfg(
  experiment_name: str = "mini_robo_velocity",
  max_iterations: int = 2_000,
) -> RslRlOnPolicyRunnerCfg:
  """Create RSL-RL PPO configuration.

  Actor uses a compact (128, 64) MLP (~12k params, <0.5 ms inference on ESP32),
  while Critic uses a larger (256, 128) MLP with privileged state observations.
  """
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(128, 64),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      entropy_coef=0.01,
      learning_rate=1.0e-3,
      gamma=0.99,
      lam=0.95,
    ),
    experiment_name=experiment_name,
    logger="tensorboard",
    max_iterations=max_iterations,
    save_interval=100,
  )
