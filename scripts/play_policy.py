"""Interactive multi-mode MuJoCo player for mini_robo RL policies on Mac M4 (no PyTorch/CUDA!).

Live keyboard controls inside the 3D MuJoCo window (switches policies on the fly!):
  - Arrow keys (Up/Down/Left/Right): WHEELED DRIVE mode  (mini_robo_velocity_policy.npz)
  - E / X / S / D:                   LOCKED-WHEEL WALK   (mini_robo_walk_policy.npz)
                                     E=forward, X=back, S=left, D=right
  - M:                               MOONWALK mode       (mini_robo_moonwalk_policy.npz)
  - 0:                               STOP & BALANCE      (mini_robo_balance_policy.npz)
  - Backspace:                       Reset robot to standing `home` pose

CLI examples:
    .venv/bin/python scripts/play_policy.py                                    # multi-mode (all loaded!)
    .venv/bin/python scripts/play_policy.py --policy mini_robo_moonwalk_policy.npz --check
    .venv/bin/python scripts/play_policy.py --demo
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = REPO_ROOT / "assets" / "mini_robo" / "scene.xml"

POLICY_FILES = {
  "balance": "mini_robo_balance_policy.npz",
  "velocity": "mini_robo_velocity_policy.npz",
  "walk": "mini_robo_walk_policy.npz",
  "moonwalk": "mini_robo_moonwalk_policy.npz",
}


def _ensure_mjpython_on_macos() -> None:
  """Auto-relaunch under mjpython on macOS so PyCharm's Run button opens the 3D viewer."""
  if sys.platform == "darwin" and "MJPYTHON_BIN" not in os.environ:
    mjpython = Path(sys.executable).parent / "mjpython"
    if mjpython.exists():
      real_py = Path(os.path.realpath(sys.executable))
      for parent in real_py.parents:
        if (parent / "Python3").exists():
          prev = os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
          os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = f"{parent}:{prev}" if prev else str(parent)
          break
      os.execv(str(mjpython), [str(mjpython), *sys.argv])


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
  """Rotate 3D vector v from world frame into body frame defined by unit quaternion q=(w,x,y,z)."""
  w, x, y, z = q
  q_vec = np.array([x, y, z], dtype=np.float64)
  t = 2.0 * np.cross(q_vec, v)
  return v - w * t + np.cross(q_vec, t)


def elu(x: np.ndarray) -> np.ndarray:
  return np.where(x > 0.0, x, np.exp(np.minimum(x, 0.0)) - 1.0)


class NumpyPolicy:
  """Pure-NumPy MLP inference matching mjlab / RSL-RL exported actor (ESP32-ready!)."""

  def __init__(self, path: Path) -> None:
    self.path = path
    ckpt = np.load(path, allow_pickle=False)
    self.num_layers = int(ckpt["num_layers"])
    self.weights = [ckpt[f"W{i}"].astype(np.float64) for i in range(self.num_layers)]
    self.biases = [ckpt[f"b{i}"].astype(np.float64) for i in range(self.num_layers)]
    self.obs_mean = ckpt["obs_mean"].astype(np.float64) if "obs_mean" in ckpt else None
    self.obs_std = ckpt["obs_std"].astype(np.float64) if "obs_std" in ckpt else None

    self.all_joints = [str(x) for x in ckpt["all_joints"].tolist()]
    self.default_joint_pos = ckpt["default_joint_pos"].astype(np.float64)
    self.pos_joints = [str(x) for x in ckpt["pos_joints"].tolist()]
    self.wheel_joints = [str(x) for x in ckpt["wheel_joints"].tolist()]
    self.pos_scales = ckpt["pos_scales"].astype(np.float64)
    self.wheel_scales = ckpt["wheel_scales"].astype(np.float64)
    self.locked_wheels = bool(ckpt["locked_wheels"]) if "locked_wheels" in ckpt else (len(self.wheel_joints) == 0)
    self.phase_freq_hz = float(ckpt["phase_freq_hz"]) if "phase_freq_hz" in ckpt else 0.0
    self.action_dim = int(self.weights[-1].shape[0])

  def __call__(self, obs: np.ndarray) -> np.ndarray:
    x = obs.astype(np.float64)
    if self.obs_mean is not None and self.obs_std is not None:
      # Match rsl_rl's EmpiricalNormalization default eps=1e-2.
      x = (x - self.obs_mean) / (self.obs_std + 1e-2)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
      for i, (w, b) in enumerate(zip(self.weights, self.biases)):
        x = w @ x + b
        if i < self.num_layers - 1:
          x = elu(x)
    return x


class MiniRoboController:
  """Supports both single-policy playback and live multi-mode switching (drive/walk/moonwalk/balance)."""

  def __init__(
    self,
    model: mujoco.MjModel,
    policies: dict[str, NumpyPolicy],
    initial_mode: str,
    cmd_vx: float,
    cmd_yaw: float,
  ) -> None:
    self.model = model
    self.policies = policies
    self.mode = initial_mode
    self.cmd = np.array([cmd_vx, 0.0, cmd_yaw], dtype=np.float64)

    self.all_joints = [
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
    self.pos_joints = [j for j in self.all_joints if "wheel" not in j]
    self.wheel_all_names = [j for j in self.all_joints if "wheel" in j]

    self.all_qpos_ids = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in self.all_joints]
    self.all_qvel_ids = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in self.all_joints]
    self.pos_qpos_ids = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in self.pos_joints]
    self.wheel_qpos_ids = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in self.wheel_all_names]

    self.pos_act_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in self.pos_joints]
    self.wheel_act_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in self.wheel_all_names]

    self.default_pos = np.array([0.0, -0.45, 0.90, 0.0, -0.45, 0.90, 0.0, 0.0], dtype=np.float64)
    self.gyro_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
    self.gyro_adr = model.sensor_adr[self.gyro_id]

    self._step_count = 0
    self._wheel_lock_ref: np.ndarray | None = None
    self._demo_x_ref = 0.0
    self.last_action = np.zeros(10, dtype=np.float64)
    self._sync_policy_state(data=None)

  @property
  def policy(self) -> NumpyPolicy | None:
    return self.policies.get(self.mode)

  def _sync_policy_state(self, data: mujoco.MjData | None) -> None:
    pol = self.policy
    if pol is not None:
      default_map = dict(zip(pol.all_joints, pol.default_joint_pos))
      self.default_pos = np.array([default_map[j] for j in self.pos_joints], dtype=np.float64)
      self.last_action = np.zeros(pol.action_dim, dtype=np.float64)
      self._step_count = 0
      if pol.locked_wheels and data is not None:
        # Lock wheels right at their current angle so switching from driving -> walking is seamless!
        self._wheel_lock_ref = np.array([data.qpos[i] for i in self.wheel_qpos_ids], dtype=np.float64)
      elif pol.locked_wheels:
        self._wheel_lock_ref = np.zeros(len(self.wheel_qpos_ids), dtype=np.float64)
      else:
        self._wheel_lock_ref = None
    else:
      self.last_action = np.zeros(10, dtype=np.float64)
      self._wheel_lock_ref = None

  def switch_mode(self, new_mode: str, data: mujoco.MjData | None) -> bool:
    if new_mode not in self.policies:
      print(f"[WARN] Режим '{new_mode}' недоступний (файл {POLICY_FILES.get(new_mode)} не знайдено).", flush=True)
      return False
    if self.mode != new_mode:
      self.mode = new_mode
      self._sync_policy_state(data)
    return True

  def build_obs(self, data: mujoco.MjData) -> np.ndarray:
    pol = self.policy
    base_quat = data.qpos[3:7]
    base_ang_vel = data.sensordata[self.gyro_adr : self.gyro_adr + 3]
    proj_gravity = quat_rotate_inverse(base_quat, np.array([0.0, 0.0, -1.0]))
    joint_pos_rel = np.array([data.qpos[i] for i in self.pos_qpos_ids]) - self.default_pos
    joint_vel = np.array([data.qvel[i] for i in self.all_qvel_ids])
    parts = [
      base_ang_vel,
      proj_gravity,
      joint_pos_rel,
      joint_vel,
      self.last_action,
      self.cmd,
    ]
    if pol is not None and pol.phase_freq_hz > 0.0:
      phase = 2.0 * np.pi * pol.phase_freq_hz * (self._step_count * 0.02)
      parts.append(np.array([np.sin(phase), np.cos(phase)], dtype=np.float64))
    return np.concatenate(parts)

  def step(self, data: mujoco.MjData) -> None:
    pol = self.policy
    if pol is not None:
      obs = self.build_obs(data)
      action = pol(obs)
      self.last_action = action.copy()
      n_pos = len(self.pos_joints)
      pos_targets = self.default_pos + action[:n_pos] * pol.pos_scales
      if pol.locked_wheels:
        wheel_q = np.array([data.qpos[i] for i in self.wheel_qpos_ids], dtype=np.float64)
        ref = self._wheel_lock_ref if self._wheel_lock_ref is not None else np.zeros_like(wheel_q)
        # Reproduce STS3215 Position Lock (kp=18, kd=0.8) via velocity actuator (kv=0.8):
        wheel_targets = np.clip(-22.5 * (wheel_q - ref), -11.1, 11.1)
      else:
        wheel_targets = np.clip(action[n_pos:] * pol.wheel_scales, -11.1, 11.1)
      self._step_count += 1
    else:
      base_quat = data.qpos[3:7]
      proj_g = quat_rotate_inverse(base_quat, np.array([0.0, 0.0, -1.0]))
      pitch = np.arcsin(np.clip(proj_g[0], -1.0, 1.0))
      pitch_rate = data.sensordata[self.gyro_adr + 1]
      l_w_idx = self.all_joints.index("left_wheel")
      r_w_idx = self.all_joints.index("right_wheel")
      wheel_v = 0.5 * (data.qvel[self.all_qvel_ids[l_w_idx]] + data.qvel[self.all_qvel_ids[r_w_idx]])
      wheel_x = 0.5 * (data.qpos[self.all_qpos_ids[l_w_idx]] + data.qpos[self.all_qpos_ids[r_w_idx]]) * 0.04
      self._demo_x_ref += self.cmd[0] * 0.02
      target_wheel_v = self.cmd[0] / 0.04
      u_bal = wheel_v + 38.0 * pitch + 5.5 * pitch_rate + 0.9 * (wheel_v - target_wheel_v) + 8.0 * (wheel_x - self._demo_x_ref)
      pos_targets = self.default_pos
      wheel_targets = np.clip(
        np.array([u_bal - self.cmd[2] * 3.0, u_bal + self.cmd[2] * 3.0]),
        -11.1,
        11.1,
      )

    for act_id, target in zip(self.pos_act_ids, pos_targets):
      data.ctrl[act_id] = target
    for act_id, target in zip(self.wheel_act_ids, wheel_targets):
      data.ctrl[act_id] = target


def load_available_policies(explicit_policy: Path | None, demo: bool) -> tuple[dict[str, NumpyPolicy], str]:
  if demo:
    return {}, "demo"
  if explicit_policy is not None:
    pol = NumpyPolicy(explicit_policy)
    name = "custom"
    return {name: pol}, name

  loaded: dict[str, NumpyPolicy] = {}
  for mode, filename in POLICY_FILES.items():
    p = REPO_ROOT / filename
    if p.exists():
      loaded[mode] = NumpyPolicy(p)

  if not loaded:
    return {}, "demo"

  # Start in smooth wheeled drive (standing still, ready for arrows / ESDX / M!)
  for pref in ("velocity", "balance", "walk", "moonwalk"):
    if pref in loaded:
      return loaded, pref
  return loaded, next(iter(loaded))


def main() -> None:
  parser = argparse.ArgumentParser(description="Multi-mode MuJoCo player for mini_robo RL policies.")
  parser.add_argument("--policy", type=Path, default=None, help="Play a single specific *_policy.npz file.")
  parser.add_argument("--demo", action="store_true", help="Run built-in PD wheel-balance demo.")
  parser.add_argument("--vx", type=float, default=0.0, help="Initial commanded forward velocity [m/s].")
  parser.add_argument("--yaw", type=float, default=0.0, help="Initial commanded yaw rate [rad/s].")
  parser.add_argument("--seconds", type=float, default=6.0, help="Duration for --check or --record.")
  parser.add_argument("--record", type=Path, default=None, help="Save MP4 rollout instead of GUI.")
  parser.add_argument("--check", action="store_true", help="Headless stability check.")
  args = parser.parse_args()

  if not args.check and args.record is None:
    _ensure_mjpython_on_macos()

  model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
  model.opt.timestep = 0.005  # Match mjlab (200 Hz physics / 50 Hz policy)
  decimation = 4
  data = mujoco.MjData(model)

  key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
  mujoco.mj_resetDataKeyframe(model, data, key_id)
  mujoco.mj_forward(model, data)

  policies, initial_mode = load_available_policies(args.policy, args.demo)
  cmd_vx = args.vx
  init_pol = policies.get(initial_mode)
  if args.policy is not None and init_pol is not None and cmd_vx == 0.0:
    if init_pol.locked_wheels:
      cmd_vx = 0.16
    elif init_pol.phase_freq_hz > 0.0:
      cmd_vx = -0.22

  controller = MiniRoboController(model, policies, initial_mode=initial_mode, cmd_vx=cmd_vx, cmd_yaw=args.yaw)

  loaded_str = ", ".join(policies.keys()) if policies else "demo"
  print(f"Loaded modes: [{loaded_str}] | active='{controller.mode}' | cmd vx={cmd_vx:+.2f} m/s, yaw={args.yaw:+.2f} rad/s")

  if args.record is not None:
    import imageio.v2 as imageio

    fps = 50
    renderer = mujoco.Renderer(model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    cam.distance = 1.15
    cam.elevation = -18.0
    cam.azimuth = 135.0

    frames = []
    for _ in range(int(args.seconds * fps)):
      controller.step(data)
      for _ in range(decimation):
        mujoco.mj_step(model, data)
      renderer.update_scene(data, camera=cam)
      frames.append(renderer.render())
    imageio.mimsave(str(args.record), frames, fps=fps)
    renderer.close()
    print(f"Saved {len(frames)} frames to {args.record}")
    return

  if args.check:
    min_z = float("inf")
    for _ in range(int(args.seconds * 50)):
      controller.step(data)
      for _ in range(decimation):
        mujoco.mj_step(model, data)
      min_z = min(min_z, float(data.qpos[2]))
    print(
      f"Headless {args.seconds:.1f}s check complete | mode={controller.mode} | "
      f"final pos=({data.qpos[0]:+.3f}, {data.qpos[1]:+.3f}, {data.qpos[2]:.3f}) m | "
      f"min base z={min_z:.3f} m"
    )
    return

  from mujoco import viewer as mj_viewer

  KEY_UP, KEY_DOWN, KEY_RIGHT, KEY_LEFT = 265, 264, 262, 263

  def on_key(keycode: int) -> None:
    changed = True

    # ---- ARROW KEYS: Wheeled Drive (velocity policy) ----
    if keycode in (KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT):
      if "velocity" in controller.policies:
        switched = controller.mode != "velocity"
        controller.switch_mode("velocity", data)
        if switched:
          controller.cmd[:] = 0.0
      if keycode == KEY_UP:
        controller.cmd[0] = float(np.clip(controller.cmd[0] + 0.08, -0.35, 0.35))
      elif keycode == KEY_DOWN:
        controller.cmd[0] = float(np.clip(controller.cmd[0] - 0.08, -0.35, 0.35))
      elif keycode == KEY_LEFT:
        controller.cmd[2] = float(np.clip(controller.cmd[2] + 0.40, -1.50, 1.50))
      elif keycode == KEY_RIGHT:
        controller.cmd[2] = float(np.clip(controller.cmd[2] - 0.40, -1.50, 1.50))

    # ---- E / X / S / D: Locked-Wheel Bipedal Walking (walk policy) ----
    elif keycode in (ord("E"), ord("e"), ord("X"), ord("x"), ord("S"), ord("s"), ord("D"), ord("d")):
      if "walk" in controller.policies:
        switched = controller.mode != "walk"
        controller.switch_mode("walk", data)
        if switched:
          controller.cmd[:] = 0.0
      if keycode in (ord("E"), ord("e")):
        controller.cmd[0] = float(np.clip(controller.cmd[0] + 0.08, -0.22, 0.25))
      elif keycode in (ord("X"), ord("x")):
        controller.cmd[0] = float(np.clip(controller.cmd[0] - 0.08, -0.22, 0.25))
      elif keycode in (ord("S"), ord("s")):
        controller.cmd[2] = float(np.clip(controller.cmd[2] + 0.35, -0.90, 0.90))
      elif keycode in (ord("D"), ord("d")):
        controller.cmd[2] = float(np.clip(controller.cmd[2] - 0.35, -0.90, 0.90))

    # ---- M: Moonwalk! ----
    elif keycode in (ord("M"), ord("m")):
      if controller.switch_mode("moonwalk", data):
        controller.cmd[0] = -0.22
        controller.cmd[2] = 0.0

    # ---- 0: Stop & Balance ----
    elif keycode == ord("0"):
      if "balance" in controller.policies:
        controller.switch_mode("balance", data)
      controller.cmd[:] = 0.0

    else:
      changed = False

    if changed:
      print(
        f"[{controller.mode.upper():8s}] vx={controller.cmd[0]:+.2f} m/s, yaw={controller.cmd[2]:+.2f} rad/s",
        flush=True,
      )

  print("\n=== Керування в 3D-вікні MuJoCo ===")
  print("  Стрілки (↑ ↓ ← →) : ЇЗДА на колесах (velocity)")
  print("  E / X / S / D     : ХОДЬБА із заблокованими колесами (E=вперед, X=назад, S=ліво, D=право)")
  print("  M                 : МІСЯЧНА ХОДА (moonwalk)")
  print("  0                 : СТОП / баланс на місці")
  print("  Backspace         : Поставити робота назад на ноги (home)\n")

  with mj_viewer.launch_passive(model, data, key_callback=on_key) as viewer:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    viewer.cam.distance = 1.15
    viewer.cam.elevation = -18.0
    viewer.cam.azimuth = 135.0
    while viewer.is_running():
      t0 = time.perf_counter()
      controller.step(data)
      for _ in range(decimation):
        mujoco.mj_step(model, data)
      viewer.sync()
      dt_left = (model.opt.timestep * decimation) - (time.perf_counter() - t0)
      if dt_left > 0:
        time.sleep(dt_left)


if __name__ == "__main__":
  main()
