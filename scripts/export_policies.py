"""Export trained mjlab checkpoints (balance & velocity) to lightweight NumPy .npz policies."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch


def export_policy(exp_name: str, task_id: str, out_dir: Path) -> Path | None:
  search_roots = [p for p in (Path("/content"), Path.cwd()) if p.exists()]
  ckpts = sorted(
    {p.resolve() for root in search_roots for p in root.rglob("model_*.pt") if exp_name in str(p)},
    key=lambda p: p.stat().st_mtime,
  )
  if not ckpts:
    print(f"[skip] Чекпойнти для {exp_name} не знайдено.")
    return None

  latest_ckpt = ckpts[-1]
  print(f"\n=== Експорт {exp_name}: {latest_ckpt} ===")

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

  import mini_robo_mjlab  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg
  from mini_robo_mjlab.robot_cfg import MINI_ROBO_WHEEL_ACTION_SCALE

  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
  robot = env.scene["robot"]
  all_joints = list(robot.joint_names)
  default_q = robot.data.default_joint_pos[0].detach().cpu().numpy().astype(np.float32)
  pos_action = env.action_manager.get_term("joint_pos")
  wheel_action = env.action_manager.get_term("wheel_vel")
  pos_joints = [all_joints[i] for i in pos_action.target_ids.tolist()]
  wheel_joints = [all_joints[i] for i in wheel_action.target_ids.tolist()]
  pos_scales = (
    pos_action._scale[0].detach().cpu().numpy().astype(np.float32)
    if torch.is_tensor(pos_action._scale)
    else np.full(len(pos_joints), float(pos_action._scale), dtype=np.float32)
  )
  wheel_scales = np.full(len(wheel_joints), float(MINI_ROBO_WHEEL_ACTION_SCALE), dtype=np.float32)
  env.close()

  export_dict = {
    "num_layers": np.array(len(weights), dtype=np.int32),
    "activation": np.array("elu"),
    "all_joints": np.array(all_joints),
    "default_joint_pos": default_q,
    "pos_joints": np.array(pos_joints),
    "wheel_joints": np.array(wheel_joints),
    "pos_scales": pos_scales,
    "wheel_scales": wheel_scales,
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
    f"Готово: {out_path} ({out_path.stat().st_size / 1024:.1f} KB) | "
    f"шари: {[w.shape for w in weights]} | obs_norm: {obs_mean is not None}"
  )
  return out_path


def main() -> None:
  repo_src = Path(__file__).resolve().parents[1] / "src"
  if repo_src.exists() and str(repo_src) not in sys.path:
    sys.path.insert(0, str(repo_src))

  out_dir = Path("/content") if Path("/content").exists() else Path.cwd()
  exported = []
  for exp_name, task_id in (
    ("mini_robo_balance", "Mjlab-Balance-Flat-MiniRobo"),
    ("mini_robo_velocity", "Mjlab-Velocity-Flat-MiniRobo"),
  ):
    p = export_policy(exp_name, task_id, out_dir)
    if p is not None:
      exported.append(p)

  print(f"\nЕкспортовано файлів: {len(exported)} -> {[str(p) for p in exported]}")


if __name__ == "__main__":
  main()
