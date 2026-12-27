"""Procedural paired RGB-D dataset & automatic label generator (Arvind's module).

For every (episode_id, clutter_level) pair, renders from `rgbd_cam`:
- RGB image (saved as lossless PNG via stdlib zlib/struct — zero extra deps)
- Metric depth map (.npy float32)
- Instance segmentation mask (.npy int32 body IDs)
- Exact target occlusion ratio computed by comparing unoccluded target-only
  mask vs full-scene visible target mask
- Full metadata JSONL (`annotations.jsonl`) including spoken command, target &
  destination labels, 2D bounding box, camera intrinsics K, extrinsics
  T_world_cam, lighting, surface texture, and distractor list.

Usage:
  python generate_dataset.py --out dataset_sample --episodes 3 --width 640 --height 480
"""

import argparse
import json
import math
import pathlib
import struct
import zlib

import mujoco
import numpy as np
import scene_builder


def write_png_rgb(path: pathlib.Path, rgb: np.ndarray) -> None:
  """Writes an (H, W, 3) uint8 array to a PNG file using stdlib zlib only."""
  h, w, _ = rgb.shape
  raw = b''.join(b'\x00' + rgb[y].tobytes() for y in range(h))

  def _chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack('!I', len(data))
        + tag
        + data
        + struct.pack('!I', zlib.crc32(tag + data) & 0xFFFFFFFF)
    )

  ihdr = struct.pack('!IIBBBBB', w, h, 8, 2, 0, 0, 0)
  png = (
      b'\x89PNG\r\n\x1a\n'
      + _chunk(b'IHDR', ihdr)
      + _chunk(b'IDAT', zlib.compress(raw, level=6))
      + _chunk(b'IEND', b'')
  )
  path.write_bytes(png)


def camera_intrinsics(
    model: mujoco.MjModel, cam_name: str, width: int, height: int
) -> np.ndarray:
  """Returns 3x3 pinhole intrinsics matrix K for a named MuJoCo camera."""
  cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
  fovy_rad = math.radians(float(model.cam_fovy[cid]))
  fy = (height * 0.5) / math.tan(fovy_rad * 0.5)
  fx = fy
  cx = width * 0.5
  cy = height * 0.5
  return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)


def camera_extrinsics(
    data: mujoco.MjData, cam_name: str
) -> np.ndarray:
  """Returns 4x4 T_world_cam (MuJoCo camera looks along local -Z, +Y up)."""
  cid = data.model.camera(cam_name).id
  T = np.eye(4, dtype=float)
  T[:3, :3] = data.cam_xmat[cid].reshape(3, 3)
  T[:3, 3] = data.cam_xpos[cid]
  return T


def backproject_depth_mask(
    depth: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    T_world_cam: np.ndarray,
) -> np.ndarray | None:
  """Projects masked depth pixels into world-frame 3D points (Sheetal's hook).

  Converts MuJoCo OpenGL camera frame (+X right, +Y up, -Z forward) to world.
  """
  ys, xs = np.nonzero(mask)
  if len(xs) == 0:
    return None
  zs = depth[ys, xs].astype(float)
  valid = np.isfinite(zs) & (zs > 0.05) & (zs < 5.0)
  if not np.any(valid):
    return None
  xs, ys, zs = xs[valid], ys[valid], zs[valid]
  fx, fy = K[0, 0], K[1, 1]
  cx, cy = K[0, 2], K[1, 2]
  # Camera local coordinates: +X right, +Y up (flipped image row), -Z forward
  p_cam = np.stack(
      [((xs - cx) / fx) * zs, -((ys - cy) / fy) * zs, -zs], axis=1
  )
  R = T_world_cam[:3, :3]
  t = T_world_cam[:3, 3]
  return (R @ p_cam.T).T + t


def _mask_bbox(mask: np.ndarray) -> list[int] | None:
  ys, xs = np.nonzero(mask)
  if len(xs) == 0:
    return None
  return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _target_body_mask(
    model: mujoco.MjModel, seg: np.ndarray, body_name: str
) -> np.ndarray:
  bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
  geom_ids = [
      g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == bid
  ]
  obj_mask = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
  return obj_mask & np.isin(seg[:, :, 0], geom_ids)


def render_episode(
    layout: scene_builder.EpisodeLayout,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
  """Renders RGB, metric depth, instance seg, and exact occlusion metadata."""
  spec_full = scene_builder.build_episode_spec(layout, include_occluders=True)
  model = spec_full.compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  for _ in range(120):
    mujoco.mj_step(model, data)
  mujoco.mj_forward(model, data)

  renderer = mujoco.Renderer(model, height=height, width=width)
  renderer.update_scene(data, camera='rgbd_cam')
  rgb = renderer.render().copy()

  renderer.enable_depth_rendering()
  renderer.update_scene(data, camera='rgbd_cam')
  depth = renderer.render().copy().astype(np.float32)

  renderer.enable_segmentation_rendering()
  renderer.update_scene(data, camera='rgbd_cam')
  seg = renderer.render().copy()
  renderer.close()

  vis_mask = _target_body_mask(model, seg, layout.target_id)
  dest_mask = _target_body_mask(model, seg, layout.dest_id)

  # Compute exact occlusion ratio by hiding all non-target movable objects
  unocc_mask = vis_mask
  if layout.distractors or layout.occluders:
    clean_layout = scene_builder.EpisodeLayout(
        **{
            **layout.__dict__,
            'distractors': (),
            'occluders': (),
            'n_similar': 0,
        }
    )
    spec_clean = scene_builder.build_episode_spec(clean_layout, include_occluders=False)
    m_clean = spec_clean.compile()
    d_clean = mujoco.MjData(m_clean)
    mujoco.mj_resetDataKeyframe(m_clean, d_clean, 0)
    mujoco.mj_forward(m_clean, d_clean)
    r_clean = mujoco.Renderer(m_clean, height=height, width=width)
    r_clean.enable_segmentation_rendering()
    r_clean.update_scene(d_clean, camera='rgbd_cam')
    seg_clean = r_clean.render().copy()
    r_clean.close()
    unocc_mask = _target_body_mask(m_clean, seg_clean, layout.target_id)

  unocc_px = int(unocc_mask.sum())
  vis_px = int(vis_mask.sum())
  occlusion_ratio = (
      max(0.0, min(1.0, 1.0 - (vis_px / unocc_px))) if unocc_px > 0 else 1.0
  )

  # Save body ID map for downstream Florence-2 / Grounding DINO evaluation
  K = camera_intrinsics(model, 'rgbd_cam', width, height)
  T_wc = camera_extrinsics(data, 'rgbd_cam')
  body_seg = np.full((height, width), -1, dtype=np.int32)
  geom_layer = seg[:, :, 0]
  type_layer = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
  valid_g = type_layer & (geom_layer >= 0) & (geom_layer < model.ngeom)
  body_seg[valid_g] = model.geom_bodyid[geom_layer[valid_g]]

  target_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, layout.target_id)
  dest_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, layout.dest_id)

  meta = {
      'episode_id': layout.episode_id,
      'clutter_level': layout.clutter_level,
      'lighting': layout.lighting,
      'surface': layout.surface,
      'command': layout.command.text,
      'target_id': layout.target_id,
      'target_phrase': layout.command.target_phrase,
      'target_body_id': int(target_bid),
      'target_bbox_xyxy': _mask_bbox(vis_mask),
      'target_visible_pixels': vis_px,
      'target_unoccluded_pixels': unocc_px,
      'target_occlusion_ratio': round(occlusion_ratio, 4),
      'dest_id': layout.dest_id,
      'dest_phrase': layout.command.dest_phrase,
      'dest_body_id': int(dest_bid),
      'dest_bbox_xyxy': _mask_bbox(dest_mask),
      'relation': layout.command.relation,
      'n_distractors': len(layout.distractors),
      'n_similar_distractors': layout.n_similar,
      'n_occluders': len(layout.occluders),
      'distractor_ids': [d[0] for d in layout.distractors],
      'camera_K': K.tolist(),
      'T_world_cam': T_wc.tolist(),
  }
  return rgb, depth, body_seg, meta


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('--out', type=str, default='dataset_sample')
  parser.add_argument('--episodes', type=int, default=2)
  parser.add_argument('--levels', nargs='+', default=['L0', 'L1', 'L2', 'L3'])
  parser.add_argument('--width', type=int, default=320)
  parser.add_argument('--height', type=int, default=240)
  args = parser.parse_args()

  out = pathlib.Path(args.out)
  for sub in ('rgb', 'depth', 'seg'):
    (out / sub).mkdir(parents=True, exist_ok=True)

  lights = tuple(scene_builder.LIGHTING_PRESETS.keys())
  surfaces = tuple(scene_builder.SURFACE_THEMES.keys())
  records: list[dict] = []

  for ep in range(args.episodes):
    # Paired episodes share lighting & surface across all clutter levels!
    light = lights[ep % len(lights)]
    surf = surfaces[ep % len(surfaces)]
    for lvl in args.levels:
      layout = scene_builder.sample_paired_episode(
          episode_id=ep, clutter_level=lvl, lighting=light, surface=surf
      )
      rgb, depth, body_seg, meta = render_episode(layout, args.width, args.height)
      stem = f'ep{ep:03d}_{lvl}'
      rgb_path = f'rgb/{stem}.png'
      depth_path = f'depth/{stem}.npy'
      seg_path = f'seg/{stem}.npy'
      write_png_rgb(out / rgb_path, rgb)
      np.save(out / depth_path, depth)
      np.save(out / seg_path, body_seg)
      meta.update({'rgb_path': rgb_path, 'depth_path': depth_path, 'seg_path': seg_path})
      records.append(meta)
      print(
          f'{stem}: occ={meta["target_occlusion_ratio"]:.2f} '
          f'dist={meta["n_distractors"]} sim={meta["n_similar_distractors"]} '
          f'bbox={meta["target_bbox_xyxy"]} cmd="{meta["command"]}"'
      )

  ann_path = out / 'annotations.jsonl'
  with ann_path.open('w', encoding='utf-8') as f:
    for r in records:
      f.write(json.dumps(r) + '\n')
  print(f'Wrote {len(records)} labeled paired scenes to {ann_path}')


if __name__ == '__main__':
  main()
