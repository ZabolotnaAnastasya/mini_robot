"""Export trained mjlab checkpoints (balance, velocity, walk, moonwalk) to NumPy .npz."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

ALL_JOINTS = [
  "left_hip_roll",
  "left_hip_pitch",
  "left_knee_pitch",
  "left_wheel",
  "right_hip_roll",
  "right_hip_pitch",
  "right_knee_pitch",
  "right_wheel",
  "left_shoulder_pitch",
  "right_shoulder_pitch",
]
DEFAULT_Q = np.array([0.0, -0.45, 0.90, 0.0, 0.0, -0.45, 0.90, 0.0, 0.0, 0.0], dtype=np.float32)
POS_JOINTS = [j for j in ALL_JOINTS if "wheel" not in j]
WHEEL_JOINTS = [j for j in ALL_JOINTS if "wheel" in j]
POS_SCALES = np.array([0.25, 0.50, 0.60, 0.25, 0.50, 0.60, 0.80, 0.80], dtype=np.float32)
WHEEL_SCALES = np.array([11.1, 11.1], dtype=np.float32)

EXPERIMENTS = (
  ("mini_robo_balance", False, 0.0),
  ("mini_robo_velocity", False, 0.0),
  ("mini_robo_walk", True, 1.80),
  ("mini_robo_moonwalk", False, 1.25),
)


def export_policy(exp_name: str, locked_wheels: bool, phase_freq_hz: float, out_dir: Path) -> Path | None:
  search_roots = [p for p in (Path("/content"), Path.cwd()) if p.exists()]
  ckpts = sorted(
    {p.resolve() for root in search_roots for p in root.rglob("model_*.pt") if exp_name in str(p)},
    key=lambda p: p.stat().st_mtime,
  )
  if not ckpts:
    print(f"[skip] Чекпойнти для {exp_name} не знайдено.")
    return None

  latest_ckpt = ckpts[-1]
  ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
  state = ckpt.get("actor_state_dict") or ckpt.get("model_state_dict") or ckpt

  weights, biases = [], []
  for k, v in state.items():
    if "critic" in k:
      continue
    if k.endswith(".weight") and v.ndim == 2:
      weights.append(v.detach().cpu().numpy().astype(np.float32))
      biases.append(state[k[:-7] + ".bias"].detach().cpu().numpy().astype(np.float32))

  obs_dim = weights[0].shape[1]
  obs_mean, obs_std = None, None
  for k, v in state.items():
    if "critic" in k or "distribution" in k:
      continue
    if (k.endswith("_mean") or k.endswith(".mean")) and v.numel() == obs_dim:
      obs_mean = v.detach().cpu().numpy().reshape(-1).astype(np.float32)
    elif (k.endswith("_std") or k.endswith(".std")) and v.numel() == obs_dim:
      obs_std = v.detach().cpu().numpy().reshape(-1).astype(np.float32)

  export_dict = {
    "num_layers": np.array(len(weights), dtype=np.int32),
    "activation": np.array("elu"),
    "all_joints": np.array(ALL_JOINTS),
    "default_joint_pos": DEFAULT_Q,
    "pos_joints": np.array(POS_JOINTS),
    "wheel_joints": np.array([] if locked_wheels else WHEEL_JOINTS),
    "pos_scales": POS_SCALES,
    "wheel_scales": np.array([], dtype=np.float32) if locked_wheels else WHEEL_SCALES,
    "locked_wheels": np.array(locked_wheels, dtype=np.bool_),
    "phase_freq_hz": np.array(phase_freq_hz, dtype=np.float32),
  }
  for i, (w, b) in enumerate(zip(weights, biases)):
    export_dict[f"W{i}"] = w
    export_dict[f"b{i}"] = b
  if obs_mean is not None and obs_std is not None:
    export_dict["obs_mean"] = obs_mean
    export_dict["obs_std"] = obs_std

  out_path = out_dir / f"{exp_name}_policy.npz"
  np.savez(out_path, **export_dict)
  print(
    f"OK: {out_path} ({out_path.stat().st_size / 1024:.1f} KB) | "
    f"шари: {[w.shape for w in weights]} | locked_wheels={locked_wheels} | phase={phase_freq_hz}Hz"
  )
  return out_path


def main() -> None:
  out_dir = Path("/content") if Path("/content").exists() else Path.cwd()
  for exp_name, locked_wheels, phase_freq_hz in EXPERIMENTS:
    export_policy(exp_name, locked_wheels, phase_freq_hz, out_dir)


if __name__ == "__main__":
  main()
