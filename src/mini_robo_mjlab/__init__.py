"""Register mini_robo tasks with mjlab via the `mjlab.tasks` entry point."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  mini_robo_balance_env_cfg,
  mini_robo_flat_env_cfg,
  mini_robo_moonwalk_env_cfg,
  mini_robo_walk_env_cfg,
)
from .rl_cfg import mini_robo_ppo_runner_cfg

# Stage 0: Stand still, hold balance, and recover from external pushes.
register_mjlab_task(
  task_id="Mjlab-Balance-Flat-MiniRobo",
  env_cfg=mini_robo_balance_env_cfg(play=False),
  play_env_cfg=mini_robo_balance_env_cfg(play=True),
  rl_cfg=mini_robo_ppo_runner_cfg(experiment_name="mini_robo_balance", max_iterations=1_500),
  runner_cls=VelocityOnPolicyRunner,
)

# Stage 1: Balance + track forward/backward and yaw velocity commands on flat ground.
register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-MiniRobo",
  env_cfg=mini_robo_flat_env_cfg(play=False),
  play_env_cfg=mini_robo_flat_env_cfg(play=True),
  rl_cfg=mini_robo_ppo_runner_cfg(experiment_name="mini_robo_velocity", max_iterations=3_000),
  runner_cls=VelocityOnPolicyRunner,
)

# Stage 2: Bipedal stepping with LOCKED wheels (point-foot walking without spinning wheels!).
register_mjlab_task(
  task_id="Mjlab-Walk-Flat-MiniRobo",
  env_cfg=mini_robo_walk_env_cfg(play=False),
  play_env_cfg=mini_robo_walk_env_cfg(play=True),
  rl_cfg=mini_robo_ppo_runner_cfg(experiment_name="mini_robo_walk", max_iterations=2_500),
  runner_cls=VelocityOnPolicyRunner,
)

# Stage 3: Moonwalk — smooth backward glide on wheels while stepping forward in rhythm!
register_mjlab_task(
  task_id="Mjlab-Moonwalk-Flat-MiniRobo",
  env_cfg=mini_robo_moonwalk_env_cfg(play=False),
  play_env_cfg=mini_robo_moonwalk_env_cfg(play=True),
  rl_cfg=mini_robo_ppo_runner_cfg(experiment_name="mini_robo_moonwalk", max_iterations=2_000),
  runner_cls=VelocityOnPolicyRunner,
)
