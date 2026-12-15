"""Inspect and visualize the 10-DOF mini_robo MuJoCo model.

Usage on macOS (interactive 3D viewer):
    .venv/bin/mjpython scripts/view_robot.py
    .venv/bin/mjpython scripts/view_robot.py --key crouch

Usage headless (physics, contact & servo torque check):
    .venv/bin/python scripts/view_robot.py --check
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

SCENE_PATH = Path(__file__).resolve().parents[1] / "assets" / "mini_robo" / "scene.xml"
NM_TO_KGCM = 10.197162  # 1 N*m ≈ 10.2 kg*cm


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


def print_model_report(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    total_mass = float(np.sum(model.body_mass))
    print("=" * 64)
    print(f"Model: {SCENE_PATH.name} | Total mass: {total_mass:.3f} kg")
    print(f"nq={model.nq}, nv={model.nv}, nu={model.nu}, nbody={model.nbody}")
    print("=" * 64)

    print("\n--- Bodies, Auto-Computed Masses & Local CoM (Weight Concentration) ---")
    for i in range(1, model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        ipos = model.body_ipos[i]
        print(
            f"  {name:<20s} mass={model.body_mass[i]:.3f} kg  "
            f"local_CoM=({ipos[0]:+.3f}, {ipos[1]:+.3f}, {ipos[2]:+.3f}) m"
        )

    print("\n--- Actuators & Limits ---")
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        lo, hi = model.actuator_ctrlrange[i]
        flo, fhi = model.actuator_forcerange[i]
        print(
            f"  {name:<26s} ctrl=[{lo:6.2f}, {hi:6.2f}]  "
            f"torque=[{flo:5.2f}, {fhi:5.2f}] N*m ({fhi * NM_TO_KGCM:4.1f} kg*cm)"
        )

    print("\n--- Keyframe Geometry & Static Holding Torque Check ---")
    wheel_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wheel")
    wheel_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wheel")
    wheel_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_wheel_col")
    wheel_radius = float(model.geom_size[wheel_geom_id, 0])

    for k in range(model.nkey):
        key_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, k)
        mujoco.mj_resetDataKeyframe(model, data, k)
        mujoco.mj_forward(model, data)

        wl_z = float(data.xpos[wheel_l_id, 2]) - wheel_radius
        wr_z = float(data.xpos[wheel_r_id, 2]) - wheel_radius
        com = data.subtree_com[1]

        # Check for any unwanted self-collisions in this keyframe
        self_cols = []
        for c_idx in range(data.ncon):
            con = data.contact[c_idx]
            g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1)
            g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2)
            if g1 != "floor" and g2 != "floor":
                self_cols.append((g1, g2))

        print(f"\n  [{key_name}]")
        print(
            f"    CoM: x={com[0]:+.4f} m, y={com[1]:+.4f} m, z={com[2]:.4f} m | "
            f"Wheel bottom z: L={wl_z:+.4f} m, R={wr_z:+.4f} m"
        )
        if self_cols:
            print(f"    WARNING — self-collisions detected: {self_cols}")
        else:
            print("    Self-collisions: none (OK)")

        # Print static gravity bias for actuated joints (indices 6..15 in qvel)
        max_leg_tau = 0.0
        for j in range(1, model.njnt):
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            dof_adr = model.jnt_dofadr[j]
            tau = abs(float(data.qfrc_bias[dof_adr]))
            if "wheel" not in jname:
                if "shoulder" not in jname:
                    max_leg_tau = max(max_leg_tau, tau)
                if tau > 0.01:
                    print(
                        f"    {jname:<22s} gravity bias ≈ {tau:.3f} N*m "
                        f"({tau * NM_TO_KGCM:.2f} kg*cm)"
                    )

        # Estimate realistic standing knee/hip load under full torso weight (~half weight per leg)
        if key_name in ("home", "crouch", "stand_tall"):
            for _ in range(100):  # 0.2s settle
                mujoco.mj_step(model, data)
            peak_act = np.abs(data.actuator_force)
            print("    After 0.2s settle — actuator forces (standing on wheels):")
            for a_idx in range(model.nu):
                aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a_idx)
                f = float(peak_act[a_idx])
                if f > 0.02:
                    print(
                        f"      {aname:<24s} {f:.3f} N*m ({f * NM_TO_KGCM:.2f} kg*cm)"
                    )


def launch_viewer(model: mujoco.MjModel, data: mujoco.MjData, key_name: str, paused: bool) -> None:
    import mujoco.viewer

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, key_name)
    if key_id < 0:
        raise ValueError(f"Unknown keyframe '{key_name}'")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    print(f"\nOpening MuJoCo viewer at keyframe '{key_name}'...")
    print("Tip: In the right panel -> Control you can move every servo & wheel interactively.")
    print("Tip: In Simulation -> Keyframe you can switch between home / crouch / stand_tall / fallen_front.")
    print("Tip: Press 'I' (or Rendering -> Inertia) to visualize how mass is concentrated in motors & battery!")

    if paused:
        # Built-in interactive viewer (starts paused if you press Space, full Control UI)
        mujoco.viewer.launch(model, data)
    else:
        mujoco.viewer.launch(model, data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and visualize mini_robo in MuJoCo.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run headless physics & servo torque report without opening a GUI window.",
    )
    parser.add_argument(
        "--key",
        default="home",
        choices=["home", "crouch", "stand_tall", "fallen_front"],
        help="Initial keyframe pose for the interactive viewer.",
    )
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)

    print_model_report(model, data)

    if not args.check:
        _ensure_mjpython_on_macos()
        launch_viewer(model, data, args.key, paused=True)


if __name__ == "__main__":
    main()
