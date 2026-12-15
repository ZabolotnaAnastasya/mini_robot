"""Render a high-resolution preview PNG of mini_robo for README.md (no extra deps)."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = REPO_ROOT / "assets" / "mini_robo" / "scene.xml"
OUT_PATH = REPO_ROOT / "assets" / "mini_robo" / "preview.png"


def save_png(path: Path, rgb: np.ndarray) -> None:
  h, w, _ = rgb.shape
  raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

  def chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

  ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
  png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
  path.write_bytes(png)


def main() -> None:
  model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
  model.vis.global_.offwidth = 1280
  model.vis.global_.offheight = 800
  data = mujoco.MjData(model)

  key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
  mujoco.mj_resetDataKeyframe(model, data, key_id)
  mujoco.mj_forward(model, data)

  renderer = mujoco.Renderer(model, height=800, width=1280)
  cam = mujoco.MjvCamera()
  cam.lookat[:] = [0.0, 0.0, 0.21]
  cam.distance = 0.78
  cam.elevation = -16.0
  cam.azimuth = 138.0

  renderer.update_scene(data, camera=cam)
  rgb = renderer.render()
  save_png(OUT_PATH, rgb)
  renderer.close()
  print(f"Saved preview to {OUT_PATH} ({rgb.shape[1]}x{rgb.shape[0]})")


if __name__ == "__main__":
  main()
