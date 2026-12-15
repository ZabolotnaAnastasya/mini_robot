"""Run an exported mjlab policy (.npz) locally on Mac M4 in MuJoCo (no PyTorch/CUDA needed!).

Also supports:
  - `--demo`: run a simple built-in PD + pitch wheel-balance test (works before Colab training!)
  - `--record rollout.mp4`: headless video rendering (great in Colab or Mac!)
  - `--check`: headless 3-second stability test

Usage on Mac M4 (interactive 3D viewer):
    .venv/bin/mjpython scripts/play_policy.py --policy mini_robo_balance_policy.npz
    .venv/bin/mjpython scripts/play_policy.py --policy mini_robo_velocity_policy.npz --vx 0.25 --yaw 0.4
    .venv/bin/mjpython scripts/play_policy.py --demo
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


def _ensure_mjpython_on_macos() -> None:
  """Auto-relaunch under mjpython on macOS so PyCharm's Run button opens the 3D viewer."""
  if sys.platform == "darwin" and "MJPYTHON_BIN" not in os.environ:
    mjpython = Path(sys.executable).parent / "mjpython"
    if mjpython.exists():
      # Work around macOS CommandLineTools Python symlink breaking mjpython's @executable_path lookup.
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
    ckpt = np.load(path, allow_pickle=False)
    self.num_layers = int(ckpt["num_layers"])
    self.weights = [ckpt[f"W{i}"].astype(np.float32) for i in range(self.num_layers)]
    self.biases = [ckpt[f"b{i}"].astype(np.float32) for i in range(self.num_layers)]
    self.obs_mean = ckpt["obs_mean"].astype(np.float32) if "obs_mean" in ckpt else None
    self.obs_std = ckpt["obs_std"].astype(np.float32) if "obs_std" in ckpt else None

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
      x = (x - self.obs_mean.astype(np.float64)) / (self.obs_std.astype(np.float64) + 1e-2)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
      for i, (w, b) in enumerate(zip(self.weights, self.biases)):
        x = w.astype(np.float64) @ x + b.astype(np.float64)
        if i < self.num_layers - 1:
          x = elu(x)
    return x


class MiniRoboController:
  """Maps MuJoCo state -> mjlab actor obs -> 10-DOF Feetech STS3215/STS3032 commands at 50 Hz."""

  def __init__(
    self,
    model: mujoco.MjModel,
    policy: NumpyPolicy | None,
    cmd_vx: float,
    cmd_yaw: float,
  ) -> None:
    self.model = model
    self.policy = policy
    self.cmd = np.array([cmd_vx, 0.0, cmd_yaw], dtype=np.float64)

    # Match XML joint & actuator indices by exact names.
    self.all_joints = (
      policy.all_joints
      if policy is not None
      else [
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
    )
    self.pos_joints = (
      policy.pos_joints
      if policy is not None
      else [j for j in self.all_joints if "wheel" not in j]
    )
    self.wheel_joints = (
      policy.wheel_joints
      if policy is not None
      else [j for j in self.all_joints if "wheel" in j]
    )
    self.locked_wheels = policy.locked_wheels if policy is not None else False
    self.phase_freq_hz = policy.phase_freq_hz if policy is not None else 0.0
    self._step_count = 0

    self.all_qpos_ids = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in self.all_joints]
    self.all_qvel_ids = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in self.all_joints]
    self.pos_qpos_ids = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in self.pos_joints]
    self.wheel_all_names = [j for j in self.all_joints if "wheel" in j]
    self.wheel_qpos_ids = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in self.wheel_all_names]

    self.pos_act_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in self.pos_joints]
    self.wheel_act_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in self.wheel_all_names]

    if policy is not None:
      default_map = dict(zip(policy.all_joints, policy.default_joint_pos))
      self.default_pos = np.array([default_map[j] for j in self.pos_joints], dtype=np.float64)
      self.pos_scales = policy.pos_scales
      self.wheel_scales = policy.wheel_scales
    else:
      default_map = {
        "left_hip_roll": 0.0,
        "left_hip_pitch": -0.45,
        "left_knee_pitch": 0.90,
        "right_hip_roll": 0.0,
        "right_hip_pitch": -0.45,
        "right_knee_pitch": 0.90,
        "left_shoulder_pitch": 0.0,
        "right_shoulder_pitch": 0.0,
      }
      self.default_pos = np.array([default_map[j] for j in self.pos_joints], dtype=np.float64)
      self.pos_scales = np.ones(len(self.pos_joints), dtype=np.float64)
      self.wheel_scales = np.full(len(self.wheel_joints), 11.1, dtype=np.float64)

    self.gyro_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
    self.gyro_adr = model.sensor_adr[self.gyro_id]
    act_dim = policy.action_dim if policy is not None else (len(self.pos_joints) + len(self.wheel_joints))
    self.last_action = np.zeros(act_dim, dtype=np.float64)
    self._demo_x_ref = 0.0

  def build_obs(self, data: mujoco.MjData) -> np.ndarray:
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
    if self.phase_freq_hz > 0.0:
      phase = 2.0 * np.pi * self.phase_freq_hz * (self._step_count * 0.02)
      parts.append(np.array([np.sin(phase), np.cos(phase)], dtype=np.float64))
    return np.concatenate(parts)

  def step(self, data: mujoco.MjData) -> None:
    if self.policy is not None:
      obs = self.build_obs(data)
      action = self.policy(obs)
      self.last_action = action.copy()
      n_pos = len(self.pos_joints)
      pos_targets = self.default_pos + action[:n_pos] * self.pos_scales
      if self.locked_wheels:
        # Reproduce STS3215 Position Lock (kp=18, kd=0.8) using the velocity actuator (kv=0.8):
        # tau = 0.8 * (u - wv) = -18 * q - 0.8 * wv  =>  u = -22.5 * q
        wheel_q = np.array([data.qpos[i] for i in self.wheel_qpos_ids], dtype=np.float64)
        wheel_targets = np.clip(-22.5 * wheel_q, -11.1, 11.1)
      else:
        wheel_targets = np.clip(action[n_pos:] * self.wheel_scales, -11.1, 11.1)
      self._step_count += 1
    else:
      # Built-in LQR-style wheel-balance demo (proves STS3215-C046 wheels balance our 1.17 kg robot!).
      # Velocity actuator torque is tau = kv * (u - wv), so u = wv + tau_des / kv.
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


def main() -> None:
  parser = argparse.ArgumentParser(description="Play an exported mjlab policy locally in MuJoCo.")
  parser.add_argument("--policy", type=Path, default=None, help="Path to exported *_policy.npz file.")
  parser.add_argument("--demo", action="store_true", help="Run built-in simple PD wheel-balance demo.")
  parser.add_argument("--vx", type=float, default=0.0, help="Commanded forward velocity [m/s].")
  parser.add_argument("--yaw", type=float, default=0.0, help="Commanded yaw rate [rad/s].")
  parser.add_argument("--seconds", type=float, default=6.0, help="Duration for --check or --record.")
  parser.add_argument("--record", type=Path, default=None, help="Save MP4 rollout instead of GUI.")
  parser.add_argument("--check", action="store_true", help="Headless stability check.")
  args = parser.parse_args()

  if args.policy is None and not args.demo:
    # Auto-detect exported Colab policy in repo root, otherwise default to built-in balance demo.
    for candidate in (
      "mini_robo_moonwalk_policy.npz",
      "mini_robo_walk_policy.npz",
      "mini_robo_velocity_policy.npz",
      "mini_robo_balance_policy.npz",
    ):
      candidate_path = REPO_ROOT / candidate
      if candidate_path.exists():
        args.policy = candidate_path
        break
    else:
      args.demo = True

  if not args.check and args.record is None:
    _ensure_mjpython_on_macos()

  model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
  model.opt.timestep = 0.005  # Match mjlab simulation timestep (200 Hz physics / 50 Hz policy)
  decimation = 4
  data = mujoco.MjData(model)

  key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
  mujoco.mj_resetDataKeyframe(model, data, key_id)
  mujoco.mj_forward(model, data)

  policy = NumpyPolicy(args.policy) if args.policy is not None else None
  cmd_vx = args.vx
  if policy is not None and policy.phase_freq_hz > 0.0 and cmd_vx == 0.0:
    # Default Moonwalk glide speed if user didn't pass --vx explicitly!
    cmd_vx = -0.22
  controller = MiniRoboController(model, policy, cmd_vx=cmd_vx, cmd_yaw=args.yaw)

  mode_label = f"RL policy ({args.policy.name})" if policy else "built-in PD balance demo"
  print(f"Running {mode_label} | cmd vx={args.vx:.2f} m/s, yaw={args.yaw:.2f} rad/s | obs_dim={controller.build_obs(data).shape[0]}")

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
    n_steps = int(args.seconds * fps)
    for _ in range(n_steps):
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
    n_steps = int(args.seconds * 50)
    min_z = float("inf")
    for _ in range(n_steps):
      controller.step(data)
      for _ in range(decimation):
        mujoco.mj_step(model, data)
      min_z = min(min_z, float(data.qpos[2]))
    print(
      f"Headless {args.seconds:.1f}s check complete | "
      f"final pos=({data.qpos[0]:+.3f}, {data.qpos[1]:+.3f}, {data.qpos[2]:.3f}) m | "
      f"min base z={min_z:.3f} m"
    )
    return

  from mujoco import viewer as mj_viewer

  # Interactive keyboard driving inside the 3D MuJoCo window (arrows or I/K/J/L, X = stop).
  KEY_UP, KEY_DOWN, KEY_RIGHT, KEY_LEFT = 265, 264, 262, 263

  def on_key(keycode: int) -> None:
    changed = True
    if keycode in (KEY_UP, ord("I"), ord("i")):
      controller.cmd[0] = float(np.clip(controller.cmd[0] + 0.08, -0.35, 0.35))
    elif keycode in (KEY_DOWN, ord("K"), ord("k")):
      controller.cmd[0] = float(np.clip(controller.cmd[0] - 0.08, -0.35, 0.35))
    elif keycode in (KEY_LEFT, ord("J"), ord("j")):
      controller.cmd[2] = float(np.clip(controller.cmd[2] + 0.40, -1.50, 1.50))
    elif keycode in (KEY_RIGHT, ord("L"), ord("l")):
      controller.cmd[2] = float(np.clip(controller.cmd[2] - 0.40, -1.50, 1.50))
    elif keycode in (ord("X"), ord("x"), ord("0")):
      controller.cmd[0] = 0.0
      controller.cmd[2] = 0.0
    else:
      changed = False
    if changed:
      print(f"[CMD] vx={controller.cmd[0]:+.2f} m/s, yaw={controller.cmd[2]:+.2f} rad/s", flush=True)

  print("Controls in 3D viewer: Up/Down (or I/K) = forward/back | Left/Right (or J/L) = turn | X = stop")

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
