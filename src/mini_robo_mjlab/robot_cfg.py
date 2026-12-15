"""mini_robo entity, Feetech STS3215/STS3032 actuators, and collision specs for mjlab."""

from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.actuator import (
  BuiltinPositionActuatorCfg,
  BuiltinVelocityActuatorCfg,
)
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF XML and mesh assets.
##

def _find_robot_xml() -> Path:
  candidates = [
    Path(__file__).resolve().parents[2] / "assets" / "mini_robo" / "robot.xml",
    Path.cwd() / "assets" / "mini_robo" / "robot.xml",
    Path("/content/mini_robo/assets/mini_robo/robot.xml"),
  ]
  for path in candidates:
    if path.exists():
      return path
  raise FileNotFoundError(f"Missing MJCF file; checked: {candidates}")


MINI_ROBO_XML: Path = _find_robot_xml()


def get_assets(meshdir: str) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  meshes_dir = MINI_ROBO_XML.parent / "meshes"
  if meshes_dir.exists():
    for file_path in meshes_dir.rglob("*"):
      if file_path.is_file() and file_path.suffix.lower() in (".stl", ".obj", ".png", ".jpg"):
        rel = file_path.relative_to(meshes_dir).as_posix()
        key = f"{meshdir}/{rel}" if meshdir else rel
        assets[key] = file_path.read_bytes()
  return assets


def get_spec() -> mujoco.MjSpec:
  """Load mini_robo MJCF and strip standalone XML actuators/keyframes for mjlab."""
  spec = mujoco.MjSpec.from_file(str(MINI_ROBO_XML))
  spec.assets = get_assets(spec.meshdir)
  # Standalone robot.xml includes <actuator> and <keyframe> for local viewer use;
  # remove them here so mjlab's EntityArticulationInfoCfg & InitialStateCfg own them cleanly.
  for act in list(spec.actuators):
    spec.delete(act)
  for key in list(spec.keys):
    spec.delete(key)
  return spec


##
# Feetech STS3215 / STS3032 actuator specs (7.4V / 6V).
##

# 6x Leg servos: Feetech STS3215-C001 (1:345, 7.4V, stall 1.86 N*m, ~52 RPM)
STS3215_LEG_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_roll", ".*_hip_pitch", ".*_knee_pitch"),
  stiffness=20.0,
  damping=0.45,
  effort_limit=1.86,
  armature=0.0025,
  frictionloss=0.02,
)

# 2x Wheel servos: Feetech STS3215-C046 (fast 1:147, 7.4V, stall 1.41 N*m, 106 RPM = 11.1 rad/s)
STS3215_WHEEL_ACTUATOR = BuiltinVelocityActuatorCfg(
  target_names_expr=(".*_wheel",),
  damping=0.80,
  effort_limit=1.41,
  armature=0.0018,
  frictionloss=0.015,
)

# 2x Wheel servos in POSITION LOCK mode (used for locked-wheel bipedal walking!)
STS3215_WHEEL_LOCK_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_wheel",),
  stiffness=18.0,
  damping=1.0,
  effort_limit=1.41,
  armature=0.0018,
  frictionloss=0.02,
)

# 2x Shoulder servos: Feetech STS3032 (mini cube, 6V, stall 0.44 N*m, 111 RPM)
STS3032_ARM_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_shoulder_pitch",),
  stiffness=8.0,
  damping=0.08,
  effort_limit=0.44,
  armature=0.0006,
  frictionloss=0.008,
)

##
# Initial standing crouch pose (matches `home` keyframe in robot.xml).
##

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.3271),
  joint_pos={
    ".*_hip_roll": 0.0,
    ".*_hip_pitch": -0.45,
    ".*_knee_pitch": 0.90,
    ".*_wheel": 0.0,
    ".*_shoulder_pitch": 0.0,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config (primitive shapes for fast MuJoCo Warp simulation).
##

WHEEL_GEOM_NAMES = ("left_wheel_col", "right_wheel_col")
_WHEEL_REGEX = r"^(left|right)_wheel_col$"

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(r".*_col$",),
  contype=1,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.8,),
  solimp={_WHEEL_REGEX: (0.9, 0.95, 0.001)},
)

MINI_ROBO_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    STS3215_LEG_ACTUATOR,
    STS3215_WHEEL_ACTUATOR,
    STS3032_ARM_ACTUATOR,
  ),
  soft_joint_pos_limit_factor=0.9,
)

MINI_ROBO_LOCKED_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    STS3215_LEG_ACTUATOR,
    STS3215_WHEEL_LOCK_ACTUATOR,
    STS3032_ARM_ACTUATOR,
  ),
  soft_joint_pos_limit_factor=0.9,
)

# Action scaling (rad per unit policy output for position joints; rad/s for wheels)
MINI_ROBO_POS_ACTION_SCALE: dict[str, float] = {
  ".*_hip_roll": 0.25,
  ".*_hip_pitch": 0.50,
  ".*_knee_pitch": 0.60,
  ".*_shoulder_pitch": 0.80,
}
MINI_ROBO_WHEEL_ACTION_SCALE: float = 11.1  # STS3215-C046 max speed (106 RPM)


def get_mini_robo_cfg() -> EntityCfg:
  """Return a fresh EntityCfg instance for mini_robo (active velocity wheels)."""
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=MINI_ROBO_ARTICULATION,
  )


def get_mini_robo_locked_wheels_cfg() -> EntityCfg:
  """Return a fresh EntityCfg instance with wheels locked in Position Brake mode."""
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=MINI_ROBO_LOCKED_ARTICULATION,
  )
