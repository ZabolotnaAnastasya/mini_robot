"""Custom MDP rewards & observations for symmetry, bipedal walking, and sliding Moonwalk."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def bilateral_symmetry_penalty(
  env: ManagerBasedRlEnv,
  left_pitch_cfg: SceneEntityCfg,
  right_pitch_cfg: SceneEntityCfg,
  left_roll_cfg: SceneEntityCfg,
  right_roll_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Penalize left-right leg/arm asymmetry so wheeled balance & driving stay straight and neat.

  - Pitch joints (hip_pitch, knee_pitch, shoulder_pitch) should match: q_L == q_R.
  - Roll joints (hip_roll) are mirrored across Y: q_L == -q_R (and both near 0 when driving straight).
  """
  robot: Entity = env.scene[left_pitch_cfg.name]
  q_l_pitch = robot.data.joint_pos[:, left_pitch_cfg.joint_ids]
  q_r_pitch = robot.data.joint_pos[:, right_pitch_cfg.joint_ids]
  q_l_roll = robot.data.joint_pos[:, left_roll_cfg.joint_ids]
  q_r_roll = robot.data.joint_pos[:, right_roll_cfg.joint_ids]

  pitch_diff = ((q_l_pitch - q_r_pitch) ** 2).sum(dim=-1)
  roll_asym = ((q_l_roll + q_r_roll) ** 2).sum(dim=-1)
  return pitch_diff + 2.0 * roll_asym


def lateral_vel_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Penalize unwanted sideways drift (body-frame v_y^2) so the robot tracks straight lines."""
  robot: Entity = env.scene[asset_cfg.name]
  vy = robot.data.root_link_lin_vel_b[:, 1]
  return vy * vy


def straight_wheel_symmetry_penalty(
  env: ManagerBasedRlEnv,
  wheel_asset_cfg: SceneEntityCfg,
  command_name: str = "twist",
  yaw_threshold: float = 0.05,
) -> torch.Tensor:
  """When commanded yaw_rate ≈ 0, penalize left/right wheel speed mismatch so it drives dead-straight."""
  robot: Entity = env.scene[wheel_asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  going_straight = (torch.abs(cmd[:, 2]) < yaw_threshold).float()
  wv = robot.data.joint_vel[:, wheel_asset_cfg.joint_ids]  # [left, right]
  return going_straight * ((wv[:, 0] - wv[:, 1]) ** 2)


def hip_roll_l2_penalty(
  env: ManagerBasedRlEnv,
  roll_asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Keep hip_roll joints centered near 0 (prevents sideways leaning/drifting)."""
  robot: Entity = env.scene[roll_asset_cfg.name]
  q_roll = robot.data.joint_pos[:, roll_asset_cfg.joint_ids]
  return (q_roll ** 2).sum(dim=-1)


def symmetric_biped_walk_reward(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  foot_asset_cfg: SceneEntityCfg,
  frequency_hz: float = 1.8,
  target_height: float = 0.050,
  command_threshold: float = 0.04,
) -> torch.Tensor:
  """Phase-locked alternating bipedal stepping (eliminates limping/veering to one side!).

  - Half-cycle A (sin(phi) >= 0): left foot planted, right foot lifted to `target_height`.
  - Half-cycle B (sin(phi) < 0):  right foot planted, left foot lifted to `target_height`.
  - When standing still (cmd ≈ 0): reward both feet cleanly planted.
  """
  robot: Entity = env.scene[foot_asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None

  t = env.episode_length_buf.float() * env.step_dt
  s = torch.sin(2.0 * math.pi * frequency_hz * t)
  left_stance_des = (s >= 0.0).float()
  right_stance_des = 1.0 - left_stance_des

  in_contact = (sensor.data.found > 0).float()  # [left, right]
  foot_z = robot.data.site_pos_w[:, foot_asset_cfg.site_ids, 2].clamp(min=0.0)

  # Correct stance foot grounded AND correct swing foot off the ground at target height!
  stance_ok = left_stance_des * in_contact[:, 0] + right_stance_des * in_contact[:, 1]
  swing_off = right_stance_des * (1.0 - in_contact[:, 0]) + left_stance_des * (1.0 - in_contact[:, 1])
  swing_z = right_stance_des * foot_z[:, 0] + left_stance_des * foot_z[:, 1]
  clearance = torch.exp(-((swing_z - target_height) / 0.030) ** 2)

  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  cmd_speed = torch.linalg.norm(cmd[:, :2], dim=-1) + 0.3 * torch.abs(cmd[:, 2])
  moving = (cmd_speed > command_threshold).float()

  both_planted = (in_contact.sum(dim=-1) == 2.0).float()
  return moving * stance_ok * (0.35 + 0.30 * swing_off + 0.35 * clearance) + (1.0 - moving) * 0.6 * both_planted


def penalize_both_feet_airborne(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Return 1.0 when BOTH feet are off the ground (prevents bunny-hopping)."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  in_contact = (sensor.data.found > 0).float()
  return (in_contact.sum(dim=-1) == 0.0).float()


def moonwalk_gait_reward(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  foot_asset_cfg: SceneEntityCfg,
  wheel_asset_cfg: SceneEntityCfg,
  hip_asset_cfg: SceneEntityCfg,
  knee_asset_cfg: SceneEntityCfg,
  arm_asset_cfg: SceneEntityCfg | None = None,
  frequency_hz: float = 1.25,
) -> torch.Tensor:
  """True sliding double-support Moonwalk!

  - BOTH wheels stay on/skimming the floor (no one-legged riding, rock-solid roll stability!).
  - Torso glides smoothly BACKWARD while legs pump cleanly in anti-phase at `frequency_hz`:
      * s > 0: left leg straighter behind (-0.12 / 0.38), right knee bent forward (-0.82 / 1.50)
      * s < 0: right leg straighter behind (-0.12 / 0.38), left knee bent forward (-0.82 / 1.50)
  - Arms swing rhythmically in anti-phase for unmistakable Moonwalk style!
  """
  robot: Entity = env.scene[foot_asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None

  t = env.episode_length_buf.float() * env.step_dt
  s = torch.sin(2.0 * math.pi * frequency_hz * t)

  in_contact = (sensor.data.found > 0).float()  # [left, right]
  both_grounded = (in_contact.sum(dim=-1) == 2.0).float()
  foot_z = robot.data.site_pos_w[:, foot_asset_cfg.site_ids, 2].clamp(min=0.0)
  # Strongly encourage both wheels to stay right on the floor (max ~1-1.5 cm)!
  low_feet = torch.exp(-((foot_z / 0.015) ** 2).sum(dim=-1))

  hip_pos = robot.data.joint_pos[:, hip_asset_cfg.joint_ids]  # [left, right]
  knee_pos = robot.data.joint_pos[:, knee_asset_cfg.joint_ids]  # [left, right]

  target_hip_l = -0.47 + 0.35 * s
  target_hip_r = -0.47 - 0.35 * s
  target_knee_l = 0.94 - 0.56 * s
  target_knee_r = 0.94 + 0.56 * s

  hip_err = (hip_pos[:, 0] - target_hip_l) ** 2 + (hip_pos[:, 1] - target_hip_r) ** 2
  knee_err = (knee_pos[:, 0] - target_knee_l) ** 2 + (knee_pos[:, 1] - target_knee_r) ** 2
  leg_track = torch.exp(-3.0 * hip_err - 1.8 * knee_err)

  if arm_asset_cfg is not None:
    arm_pos = robot.data.joint_pos[:, arm_asset_cfg.joint_ids]
    target_arm_l = -0.55 * s
    target_arm_r = +0.55 * s
    arm_err = (arm_pos[:, 0] - target_arm_l) ** 2 + (arm_pos[:, 1] - target_arm_r) ** 2
    arm_track = torch.exp(-2.0 * arm_err)
  else:
    arm_track = torch.ones_like(leg_track)

  wheel_vel = robot.data.joint_vel[:, wheel_asset_cfg.joint_ids]
  glide_back = torch.clamp((-wheel_vel.mean(dim=-1)) / 5.0, 0.0, 1.0)

  # Strict gating: ONLY get high Moonwalk reward when BOTH wheels stay down!
  ground_gate = 0.50 * both_grounded + 0.50 * low_feet
  return ground_gate * (0.55 * leg_track + 0.25 * arm_track + 0.20 * glide_back)


def phase_clock_obs(
  env: ManagerBasedRlEnv,
  frequency_hz: float = 1.25,
) -> torch.Tensor:
  """2D periodic clock [sin(2*pi*f*t), cos(2*pi*f*t)] for rhythmic gaits."""
  t = env.episode_length_buf.float() * env.step_dt
  phase = 2.0 * math.pi * frequency_hz * t
  return torch.stack((torch.sin(phase), torch.cos(phase)), dim=-1)
