"""Custom MDP reward functions for bipedal stepping (locked wheels) and Moonwalk."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def single_support_stepping(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  target_height: float = 0.045,
  command_threshold: float = 0.04,
) -> torch.Tensor:
  """Reward lifting exactly ONE foot cleanly off the flat ground while commanded to move.

  Encourages true alternating bipedal steps (never hopping with both feet in the air)
  and rewards clean foot clearance up to `target_height` above z = 0.
  """
  robot: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None

  in_contact = (sensor.data.found > 0).float()  # (num_envs, 2)
  # Exactly one foot touching the ground -> 1.0, zero or two -> 0.0.
  single_stance = (in_contact.sum(dim=-1) == 1.0).float()

  # World Z height of the two foot sites (left_foot, right_foot).
  foot_z = robot.data.site_pos_w[:, asset_cfg.site_ids, 2].clamp(min=0.0)
  swing_mask = 1.0 - in_contact
  swing_height = (foot_z * swing_mask).sum(dim=-1)
  clearance_score = torch.clamp(swing_height / target_height, 0.0, 1.0)

  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  cmd_speed = torch.linalg.norm(cmd[:, :2], dim=-1) + 0.3 * torch.abs(cmd[:, 2])
  moving = (cmd_speed > command_threshold).float()

  # When commanded to stand still, reward having both feet planted!
  both_planted = (in_contact.sum(dim=-1) == 2.0).float()
  return moving * single_stance * (0.4 + 0.6 * clearance_score) + (1.0 - moving) * 0.5 * both_planted


def penalize_both_feet_airborne(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Return 1.0 when BOTH feet are off the ground (prevents bunny-hopping during walking)."""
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
  frequency_hz: float = 1.35,
  swing_height: float = 0.040,
) -> torch.Tensor:
  """Reward the iconic Moonwalk: smooth backward glide while alternating forward stepping!

  Driven by a per-environment phase clock `phi = 2*pi*f*t`:
    - Half-cycle A (sin(phi) > 0): left foot planted & rolling BACKWARD (vel < 0),
      right leg lifted/bent at the knee and swinging forward.
    - Half-cycle B (sin(phi) < 0): right foot planted & rolling BACKWARD (vel < 0),
      left leg lifted/bent at the knee and swinging forward.
  """
  robot: Entity = env.scene[foot_asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None

  t = env.episode_length_buf.float() * env.step_dt
  phase = 2.0 * math.pi * frequency_hz * t
  # Smooth alternating phase indicator in [-1, 1]: >0 => left stance / right swing.
  s = torch.sin(phase)
  left_stance_des = (s >= 0.0).float()
  right_stance_des = 1.0 - left_stance_des

  in_contact = (sensor.data.found > 0).float()  # [left, right]
  foot_z = robot.data.site_pos_w[:, foot_asset_cfg.site_ids, 2].clamp(min=0.0)
  wheel_vel = robot.data.joint_vel[:, wheel_asset_cfg.joint_ids]  # [left, right]
  hip_pos = robot.data.joint_pos[:, hip_asset_cfg.joint_ids]  # [left, right]
  knee_pos = robot.data.joint_pos[:, knee_asset_cfg.joint_ids]  # [left, right]

  # 1) Correct alternating foot contact / lift matching the rhythm.
  stance_contact = left_stance_des * in_contact[:, 0] + right_stance_des * in_contact[:, 1]
  swing_z = right_stance_des * foot_z[:, 0] + left_stance_des * foot_z[:, 1]
  lift_score = torch.clamp(swing_z / swing_height, 0.0, 1.0)

  # 2) Stance wheel actively rolls BACKWARD (negative angular velocity around +Y).
  stance_wheel_v = left_stance_des * wheel_vel[:, 0] + right_stance_des * wheel_vel[:, 1]
  glide_score = torch.clamp(-stance_wheel_v / 6.0, 0.0, 1.0)

  # 3) Iconic Moonwalk leg pose: stance leg straighter, swing leg knee flexed & thigh pitched forward.
  swing_knee = right_stance_des * knee_pos[:, 0] + left_stance_des * knee_pos[:, 1]
  stance_knee = left_stance_des * knee_pos[:, 0] + right_stance_des * knee_pos[:, 1]
  knee_contrast = torch.clamp((swing_knee - stance_knee) / 0.55, 0.0, 1.0)

  swing_hip = right_stance_des * hip_pos[:, 0] + left_stance_des * hip_pos[:, 1]
  stance_hip = left_stance_des * hip_pos[:, 0] + right_stance_des * hip_pos[:, 1]
  # Negative hip_pitch swings thigh forward (+X), positive pushes stance leg slightly back.
  hip_contrast = torch.clamp((stance_hip - swing_hip) / 0.35, 0.0, 1.0)

  return stance_contact * (0.30 * lift_score + 0.30 * glide_score + 0.20 * knee_contrast + 0.20 * hip_contrast)


def phase_clock_obs(
  env: ManagerBasedRlEnv,
  frequency_hz: float = 1.35,
) -> torch.Tensor:
  """2D periodic clock [sin(2*pi*f*t), cos(2*pi*f*t)] for rhythmic gaits (e.g. Moonwalk)."""
  t = env.episode_length_buf.float() * env.step_dt
  phase = 2.0 * math.pi * frequency_hz * t
  return torch.stack((torch.sin(phase), torch.cos(phase)), dim=-1)
