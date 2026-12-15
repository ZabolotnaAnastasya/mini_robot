"""Environment configurations for 10-DOF wheeled humanoid mini_robo in mjlab.

Two curriculum stages:
  1. `mini_robo_balance_env_cfg`: Stage 0 — stand upright, hold balance, resist pushes.
  2. `mini_robo_flat_env_cfg`:    Stage 1 — balance + drive (forward/back + yaw) on flat ground.
"""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from . import mdp as custom_mdp
from .robot_cfg import (
  MINI_ROBO_POS_ACTION_SCALE,
  MINI_ROBO_WHEEL_ACTION_SCALE,
  WHEEL_GEOM_NAMES,
  get_mini_robo_cfg,
  get_mini_robo_locked_wheels_cfg,
)

# Position-controlled joints (exclude continuous wheel joints from angle obs & pose penalty!)
POS_JOINT_EXPR = (".*_hip_roll", ".*_hip_pitch", ".*_knee_pitch", ".*_shoulder_pitch")
WHEEL_JOINT_EXPR = (".*_wheel",)
FOOT_SITE_NAMES = ("left_foot", "right_foot")
MOONWALK_FREQ_HZ = 1.35


def _base_mini_robo_flat_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Shared flat-ground wheeled-biped config built on mjlab's make_velocity_env_cfg."""
  cfg = make_velocity_env_cfg()

  # Simulation tuned for lightweight 1.17 kg robot on flat plane (50 Hz policy = 0.005 * 4).
  cfg.sim.njmax = 250
  cfg.sim.nconmax = 40
  cfg.sim.mujoco.timestep = 0.005
  cfg.sim.mujoco.iterations = 15
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.decimation = 4
  cfg.episode_length_s = 20.0

  # Scene: flat plane + mini_robo.
  cfg.scene.entities = {"robot": get_mini_robo_cfg()}
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Contact sensors: wheels touching floor (allowed) vs any other body part (illegal fall).
  wheels_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=WHEEL_GEOM_NAMES, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=False,
  )
  nonwheel_ground_cfg = ContactSensorCfg(
    name="nonwheel_ground_touch",
    primary=ContactMatch(
      mode="geom",
      entity="robot",
      pattern=r".*_col$",
      exclude=WHEEL_GEOM_NAMES,
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )
  # Replace raycast terrain/foot height sensors (not needed on flat ground).
  cfg.scene.sensors = (wheels_ground_cfg, nonwheel_ground_cfg)

  # ---- Observations (Asymmetric Actor-Critic for Sim-to-Real on ESP32!) ----
  # Remove height scans & foot_height (no terrain scanner on flat ground).
  cfg.observations["actor"].terms.pop("height_scan", None)
  cfg.observations["critic"].terms.pop("height_scan", None)
  cfg.observations["critic"].terms.pop("foot_height", None)
  cfg.observations["critic"].terms.pop("foot_air_time", None)

  # Real ESP32 + MPU6050 has NO linear velocimeter -> remove base_lin_vel from actor
  # (critic still sees true base_lin_vel during training!).
  cfg.observations["actor"].terms.pop("base_lin_vel", None)

  # Exclude unbounded wheel angles from joint_pos (keep wheel velocities in joint_vel!).
  cfg.observations["actor"].terms["joint_pos"].params["asset_cfg"] = SceneEntityCfg(
    "robot", joint_names=POS_JOINT_EXPR
  )
  cfg.observations["critic"].terms["joint_pos"].params["asset_cfg"] = SceneEntityCfg(
    "robot", joint_names=POS_JOINT_EXPR
  )

  # ---- Actions: 8 position servos + 2 velocity wheels ----
  cfg.actions = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=POS_JOINT_EXPR,
      scale=MINI_ROBO_POS_ACTION_SCALE,
      use_default_offset=True,
    ),
    "wheel_vel": JointVelocityActionCfg(
      entity_name="robot",
      actuator_names=WHEEL_JOINT_EXPR,
      scale=MINI_ROBO_WHEEL_ACTION_SCALE,
      use_default_offset=False,
    ),
  }

  # ---- Viewer ----
  cfg.viewer.body_name = "base_link"
  cfg.viewer.distance = 1.2
  cfg.viewer.elevation = -15.0

  # ---- Events & Domain Randomization (scaled for 1.17 kg mini robot) ----
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.3, 0.3),
    "y": (-0.3, 0.3),
    "z": (0.002, 0.015),
    "roll": (-0.08, 0.08),
    "pitch": (-0.12, 0.12),
    "yaw": (-math.pi, math.pi),
  }
  cfg.events["reset_robot_joints"].params = {
    "position_range": (-0.08, 0.08),
    "velocity_range": (0.0, 0.0),
    "asset_cfg": SceneEntityCfg("robot", joint_names=POS_JOINT_EXPR),
  }
  cfg.events["push_robot"].interval_range_s = (2.0, 4.0)
  cfg.events["push_robot"].params["velocity_range"] = {
    "x": (-0.20, 0.20),
    "y": (-0.12, 0.12),
    "z": (-0.08, 0.08),
    "roll": (-0.25, 0.25),
    "pitch": (-0.30, 0.30),
    "yaw": (-0.35, 0.35),
  }
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = WHEEL_GEOM_NAMES
  cfg.events["foot_friction"].params["ranges"] = (0.5, 1.3)
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.012, 0.012),
    1: (-0.010, 0.010),
    2: (-0.015, 0.015),
  }

  # ---- Rewards (Wheeled Biped: remove stepping terms, tune balance & drive) ----
  for stepping_term in ("foot_clearance", "foot_swing_height", "foot_slip", "air_time", "soft_landing"):
    cfg.rewards.pop(stepping_term, None)

  cfg.rewards["track_linear_velocity"].weight = 2.5
  cfg.rewards["track_linear_velocity"].params["std"] = 0.20
  cfg.rewards["track_angular_velocity"].weight = 1.5
  cfg.rewards["track_angular_velocity"].params["std"] = 0.40

  cfg.rewards["upright"].weight = 2.0
  cfg.rewards["upright"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["upright"].params["std"] = math.sqrt(0.15)

  cfg.rewards["pose"].weight = 1.2
  cfg.rewards["pose"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=POS_JOINT_EXPR)
  cfg.rewards["pose"].params["std_standing"] = {
    ".*_hip_roll": 0.08,
    ".*_hip_pitch": 0.15,
    ".*_knee_pitch": 0.25,
    ".*_shoulder_pitch": 0.30,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    ".*_hip_roll": 0.18,
    ".*_hip_pitch": 0.35,
    ".*_knee_pitch": 0.50,
    ".*_shoulder_pitch": 0.60,
  }
  cfg.rewards["pose"].params["std_running"] = {
    ".*_hip_roll": 0.20,
    ".*_hip_pitch": 0.40,
    ".*_knee_pitch": 0.60,
    ".*_shoulder_pitch": 0.80,
  }

  cfg.rewards["body_ang_vel"].weight = -0.05
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["angular_momentum"].weight = 0.0
  cfg.rewards["dof_pos_limits"].weight = -2.0
  cfg.rewards["action_rate_l2"].weight = -0.05

  # ---- Terminations ----
  cfg.terminations["fell_over"].params["limit_angle"] = math.radians(55.0)
  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": nonwheel_ground_cfg.name},
  )

  # Disable terrain curriculum (flat ground).
  cfg.curriculum.pop("terrain_levels", None)

  # ---- Play mode overrides ----
  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)

  return cfg


def mini_robo_balance_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stage 0: Pure standing balance & push recovery on wheels (zero commanded velocity)."""
  cfg = _base_mini_robo_flat_cfg(play=play)

  cmd = cfg.commands["twist"]
  assert isinstance(cmd, UniformVelocityCommandCfg)
  cmd.rel_standing_envs = 1.0
  cmd.rel_heading_envs = 0.0
  cmd.rel_forward_envs = 0.0
  cmd.heading_command = False
  cmd.viz.z_offset = 0.45
  cmd.ranges = UniformVelocityCommandCfg.Ranges(
    lin_vel_x=(0.0, 0.0),
    lin_vel_y=(0.0, 0.0),
    ang_vel_z=(0.0, 0.0),
    heading=None,
  )

  # No velocity curriculum in pure balance stage.
  cfg.curriculum.pop("command_vel", None)

  # Stronger emphasis on staying upright and holding a clean crouched stance.
  cfg.rewards["upright"].weight = 3.0
  cfg.rewards["pose"].weight = 1.5
  return cfg


def mini_robo_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stage 1: Wheeled locomotion (forward/backward + turning) on flat ground."""
  cfg = _base_mini_robo_flat_cfg(play=play)

  cmd = cfg.commands["twist"]
  assert isinstance(cmd, UniformVelocityCommandCfg)
  cmd.rel_standing_envs = 0.25
  cmd.rel_heading_envs = 0.0
  cmd.rel_forward_envs = 0.30
  cmd.heading_command = False
  cmd.viz.z_offset = 0.45
  # Differential 2-wheel drive: lin_vel_y is strictly 0.0!
  # Max wheel speed 11.1 rad/s * 0.04 m = 0.44 m/s -> command up to 0.35 m/s.
  cmd.ranges = UniformVelocityCommandCfg.Ranges(
    lin_vel_x=(-0.35, 0.35),
    lin_vel_y=(0.0, 0.0),
    ang_vel_z=(-1.5, 1.5),
    heading=None,
  )

  # Gentle velocity curriculum suited for a small 32 cm robot.
  if "command_vel" in cfg.curriculum:
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {"step": 0, "lin_vel_x": (-0.18, 0.18), "ang_vel_z": (-0.8, 0.8)},
      {"step": 800 * 24, "lin_vel_x": (-0.28, 0.28), "ang_vel_z": (-1.2, 1.2)},
      {"step": 1800 * 24, "lin_vel_x": (-0.38, 0.38), "ang_vel_z": (-1.6, 1.6)},
    ]

  return cfg


def mini_robo_walk_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stage 2: Bipedal stepping with LOCKED wheels (point-foot dynamic walking!)."""
  cfg = _base_mini_robo_flat_cfg(play=play)

  # Swap robot entity to locked-wheel brake mode (STS3215 Position Lock at 0 rad).
  cfg.scene.entities = {"robot": get_mini_robo_locked_wheels_cfg()}

  # Policy controls ONLY the 8 leg & arm joints — wheels stay braked at 0!
  cfg.actions = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=POS_JOINT_EXPR,
      scale=MINI_ROBO_POS_ACTION_SCALE,
      use_default_offset=True,
    ),
  }

  # Enable air-time tracking on the wheel-foot contact sensor.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "feet_ground_contact":
      assert isinstance(sensor, ContactSensorCfg)
      sensor.track_air_time = True

  # Bipedal stepping commands (modest speeds suited to a 32 cm point-foot biped).
  cmd = cfg.commands["twist"]
  assert isinstance(cmd, UniformVelocityCommandCfg)
  cmd.rel_standing_envs = 0.15
  cmd.rel_heading_envs = 0.0
  cmd.rel_forward_envs = 0.35
  cmd.heading_command = False
  cmd.viz.z_offset = 0.45
  cmd.ranges = UniformVelocityCommandCfg.Ranges(
    lin_vel_x=(-0.22, 0.25),
    lin_vel_y=(-0.08, 0.08),
    ang_vel_z=(-0.9, 0.9),
    heading=None,
  )

  if "command_vel" in cfg.curriculum:
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {"step": 0, "lin_vel_x": (-0.12, 0.15), "ang_vel_z": (-0.5, 0.5)},
      {"step": 1000 * 24, "lin_vel_x": (-0.20, 0.22), "ang_vel_z": (-0.8, 0.8)},
      {"step": 1800 * 24, "lin_vel_x": (-0.25, 0.28), "ang_vel_z": (-1.0, 1.0)},
    ]

  # Stepping rewards: alternating single-support clearance + air time + anti-hop + anti-slip.
  cfg.rewards["track_linear_velocity"].weight = 3.0
  cfg.rewards["track_linear_velocity"].params["std"] = 0.18
  cfg.rewards["upright"].weight = 2.0
  cfg.rewards["pose"].weight = 0.7
  cfg.rewards["pose"].params["std_walking"] = {
    ".*_hip_roll": 0.30,
    ".*_hip_pitch": 0.55,
    ".*_knee_pitch": 0.75,
    ".*_shoulder_pitch": 0.80,
  }
  cfg.rewards["pose"].params["std_running"] = cfg.rewards["pose"].params["std_walking"]

  cfg.rewards["air_time"] = RewardTermCfg(
    func=mdp.feet_air_time,
    weight=1.5,
    params={
      "sensor_name": "feet_ground_contact",
      "threshold_min": 0.06,
      "threshold_max": 0.28,
      "command_name": "twist",
      "command_threshold": 0.04,
    },
  )
  cfg.rewards["single_support"] = RewardTermCfg(
    func=custom_mdp.single_support_stepping,
    weight=2.2,
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITE_NAMES),
      "target_height": 0.045,
      "command_threshold": 0.04,
    },
  )
  cfg.rewards["both_airborne"] = RewardTermCfg(
    func=custom_mdp.penalize_both_feet_airborne,
    weight=-2.0,
    params={"sensor_name": "feet_ground_contact"},
  )
  cfg.rewards["foot_slip"] = RewardTermCfg(
    func=mdp.feet_slip,
    weight=-0.25,
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "command_threshold": 0.04,
      "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITE_NAMES),
    },
  )
  return cfg


def mini_robo_moonwalk_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stage 3: Moonwalk! Smooth backward glide while stepping forward in alternating rhythm."""
  cfg = _base_mini_robo_flat_cfg(play=play)

  # Add 2D periodic phase clock [sin, cos] to actor & critic for crisp rhythmic Moonwalk!
  clock_term = ObservationTermCfg(
    func=custom_mdp.phase_clock_obs,
    params={"frequency_hz": MOONWALK_FREQ_HZ},
  )
  cfg.observations["actor"].terms["phase_clock"] = clock_term
  cfg.observations["critic"].terms["phase_clock"] = clock_term

  # Always command smooth backward glide (robot faces +X while gliding toward -X!).
  cmd = cfg.commands["twist"]
  assert isinstance(cmd, UniformVelocityCommandCfg)
  cmd.rel_standing_envs = 0.0
  cmd.rel_heading_envs = 0.0
  cmd.rel_forward_envs = 0.0
  cmd.heading_command = False
  cmd.viz.z_offset = 0.45
  cmd.ranges = UniformVelocityCommandCfg.Ranges(
    lin_vel_x=(-0.32, -0.14),
    lin_vel_y=(0.0, 0.0),
    ang_vel_z=(-0.25, 0.25),
    heading=None,
  )
  cfg.curriculum.pop("command_vel", None)

  # Reward smooth backward velocity + iconic alternating Moonwalk stepping & gliding!
  cfg.rewards["track_linear_velocity"].weight = 3.0
  cfg.rewards["track_linear_velocity"].params["std"] = 0.16
  cfg.rewards["upright"].weight = 2.0
  # Relax static pose penalty so legs are free to strike expressive Moonwalk poses.
  cfg.rewards["pose"].weight = 0.30
  cfg.rewards["pose"].params["std_walking"] = {
    ".*_hip_roll": 0.30,
    ".*_hip_pitch": 0.65,
    ".*_knee_pitch": 0.85,
    ".*_shoulder_pitch": 1.00,
  }
  cfg.rewards["pose"].params["std_running"] = cfg.rewards["pose"].params["std_walking"]

  cfg.rewards["moonwalk_gait"] = RewardTermCfg(
    func=custom_mdp.moonwalk_gait_reward,
    weight=3.8,
    params={
      "sensor_name": "feet_ground_contact",
      "foot_asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITE_NAMES),
      "wheel_asset_cfg": SceneEntityCfg("robot", joint_names=("left_wheel", "right_wheel")),
      "hip_asset_cfg": SceneEntityCfg("robot", joint_names=("left_hip_pitch", "right_hip_pitch")),
      "knee_asset_cfg": SceneEntityCfg("robot", joint_names=("left_knee_pitch", "right_knee_pitch")),
      "frequency_hz": MOONWALK_FREQ_HZ,
      "swing_height": 0.040,
    },
  )
  cfg.rewards["both_airborne"] = RewardTermCfg(
    func=custom_mdp.penalize_both_feet_airborne,
    weight=-1.8,
    params={"sensor_name": "feet_ground_contact"},
  )
  return cfg
