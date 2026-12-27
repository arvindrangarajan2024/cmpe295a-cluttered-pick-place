"""Procedural paired cluttered scene generator in MuJoCo (MjSpec).

Generates paired pick-and-place episodes across predefined clutter levels:
- L0 (Clean): target object + destination container only
- L1 (Light): +2 non-similar distractors
- L2 (Moderate): +4 distractors (incl. 1 similar distractor) + 1 partial occluder
- L3 (Heavy): +6 densely packed distractors (incl. 2 similar) + foreground obstacle

Includes a calibrated fixed RGB-D camera (`rgbd_cam`) and wrist camera
(`wrist_cam`) for post-grasp verification.
"""

import dataclasses
import math
import commands
import mujoco
import numpy as np

TABLE_Z = 0.78
TABLE_THICKNESS = 0.045
TABLE_HALF_X = 0.68
TABLE_HALF_Y = 0.46

# Mobile base dimensions and default home pose (in aisle behind the island)
MOBILE_BASE_RADIUS = 0.20
MOBILE_DECK_Z = 0.78  # Elevating column raises arm mount to countertop height
MOBILE_HOME_POSE = (-0.12, 0.74, -math.pi / 2.0)  # (x, y, yaw) facing -Y
BASE_X_RANGE = (-2.25, 2.25)
BASE_Y_RANGE = (-1.18, 0.76)

# Named kitchen stations for one-click navigation: (x, y, yaw)
KITCHEN_STATIONS = {
    'island_back': (-0.12, 0.74, -math.pi / 2.0),
    'island_front': (-0.12, -0.74, math.pi / 2.0),
    'island_left': (-0.96, 0.0, 0.0),
    'island_right': (0.96, 0.0, math.pi),
    'stove': (0.0, 0.74, math.pi / 2.0),
    'sink': (1.32, 0.74, math.pi / 2.0),
    'espresso': (-0.82, 0.74, math.pi / 2.0),
    'fridge': (-1.10, 0.74, math.pi / 2.0),
}

REAR_Z = 0.90
REAR_COUNTER_FRONT_Y = 1.00
# Whole-kitchen graspable items on the rear counter:
# (body_name, shape, radius_or_half_xy, height, rgb, density, x, y, surface_z)
KITCHEN_ITEMS = (
    ('milk_carton', 'box', 0.029, 0.098, (0.92, 0.94, 0.97), 560.0, -1.06, 1.24, REAR_Z),
    ('espresso_cup', 'mug', 0.026, 0.056, (0.95, 0.91, 0.84), 720.0, -0.56, 1.23, REAR_Z),
    ('cooking_pot', 'pot', 0.036, 0.068, (0.20, 0.38, 0.62), 680.0, -0.17, 1.21, REAR_Z),
    ('pepper_shaker', 'jar', 0.022, 0.072, (0.28, 0.24, 0.20), 660.0, 0.48, 1.23, REAR_Z),
    ('electric_kettle', 'kettle', 0.035, 0.094, (0.76, 0.78, 0.81), 620.0, 0.72, 1.26, REAR_Z),
    ('dish_soap', 'soap', 0.025, 0.092, (0.24, 0.60, 0.56), 720.0, 0.98, 1.26, REAR_Z),
    ('yellow_sponge', 'sponge', 0.026, 0.044, (0.96, 0.82, 0.16), 540.0, 1.72, 1.24, REAR_Z),
    ('spice_jar_red', 'jar', 0.023, 0.068, (0.78, 0.26, 0.22), 680.0, 1.96, 1.24, REAR_Z),
    ('spice_jar_green', 'jar', 0.023, 0.068, (0.28, 0.56, 0.34), 680.0, 2.08, 1.24, REAR_Z),
    ('spice_jar_gold', 'jar', 0.023, 0.068, (0.86, 0.68, 0.24), 680.0, 2.20, 1.24, REAR_Z),
)
KITCHEN_ITEM_MAP = {item[0]: item for item in KITCHEN_ITEMS}

# Named drop-off locations across the entire kitchen: (x, y, surface_z)
DROP_ZONES = {
    'island_bowl': (0.0, 0.0, TABLE_Z),  # Overridden dynamically by layout dest_xy
    'stove': (0.17, 1.22, REAR_Z),
    'sink_counter': (1.84, 1.32, REAR_Z),
    'espresso_counter': (-0.64, 1.35, REAR_Z),
    'fridge_counter': (-1.12, 1.36, REAR_Z),
}

TORSO_Z_RANGE = (0.0, 0.28)

# Keep legacy constants pointing at home pose for compatibility
ROBOT_BASE_X, ROBOT_BASE_Y = MOBILE_HOME_POSE[0], MOBILE_HOME_POSE[1]
BASE_HEIGHT = 0.08
SHOULDER_OFFSET_Z = 0.09
SHOULDER_Z = MOBILE_DECK_Z + BASE_HEIGHT + SHOULDER_OFFSET_Z  # 0.95 m

L1 = 0.46
L2 = 0.42
WRIST_LEN = 0.055
PALM_LEN = 0.035
FINGER_REACH = 0.058
D_TOOL = WRIST_LEN + PALM_LEN + FINGER_REACH  # 0.148 m

PAD_HALF_X = 0.017
PAD_HALF_Y = 0.006
PAD_HALF_Z = 0.016
MAX_HALF_GAP = 0.054
MIN_HALF_GAP = 0.002

# Fixed calibrated RGB-D camera looking obliquely across the clutter
RGBD_CAM_POS = (0.72, -0.78, 1.44)
RGBD_CAM_TARGET = (0.14, 0.0, TABLE_Z + 0.04)
RGBD_CAM_FOVY = 44.0

# Object library: (id, shape, radius_or_half_xy, height, rgb, density)
OBJECT_SPECS = {
    'red_mug': ('mug', 0.029, 0.072, (0.86, 0.16, 0.15), 760.0),
    'dark_red_mug': ('mug', 0.029, 0.072, (0.58, 0.10, 0.12), 760.0),
    'blue_mug': ('mug', 0.029, 0.072, (0.18, 0.44, 0.84), 760.0),
    'green_mug': ('mug', 0.029, 0.072, (0.20, 0.62, 0.34), 760.0),
    'red_can': ('cyl', 0.027, 0.080, (0.82, 0.22, 0.19), 840.0),
    'yellow_can': ('cyl', 0.027, 0.076, (0.94, 0.75, 0.17), 800.0),
    'teal_box': ('box', 0.027, 0.068, (0.16, 0.58, 0.62), 540.0),
    'orange_box': ('box', 0.028, 0.064, (0.92, 0.48, 0.16), 520.0),
    'amber_jar': ('jar', 0.024, 0.066, (0.64, 0.42, 0.20), 700.0),
    'green_jar': ('jar', 0.024, 0.066, (0.28, 0.54, 0.28), 700.0),
}

DEST_SPECS = {
    'white_bowl': ('bowl', 0.082, 0.044, (0.94, 0.93, 0.90)),
    'wooden_bowl': ('bowl', 0.084, 0.046, (0.72, 0.52, 0.33)),
    'ceramic_plate': ('plate', 0.095, 0.012, (0.92, 0.90, 0.86)),
}

# Distractor pools per target (similar-looking vs distinct)
SIMILAR_DISTRACTORS = ('dark_red_mug', 'red_can', 'blue_mug')
DISTINCT_DISTRACTORS = ('teal_box', 'yellow_can', 'amber_jar', 'green_jar', 'green_mug', 'orange_box')

CLUTTER_LEVELS = {
    'L0': {'n_distinct': 0, 'n_similar': 0, 'n_occluders': 0},
    'L1': {'n_distinct': 2, 'n_similar': 0, 'n_occluders': 0},
    'L2': {'n_distinct': 3, 'n_similar': 1, 'n_occluders': 1},
    'L3': {'n_distinct': 4, 'n_similar': 2, 'n_occluders': 1},
}

SURFACE_THEMES = {
    'marble': ([0.82, 0.80, 0.77], [0.76, 0.74, 0.71], 0.22, 0.35),
    'wood': ([0.70, 0.54, 0.37], [0.66, 0.50, 0.33], 0.16, 0.24),
    'slate': ([0.34, 0.37, 0.40], [0.30, 0.33, 0.36], 0.22, 0.30),
    'linen': ([0.78, 0.74, 0.66], [0.74, 0.70, 0.62], 0.06, 0.08),
}

LIGHTING_PRESETS = {
    'studio': (
        ([0.9, -1.0, 2.6], [0.56, 0.54, 0.52]),
        ([-1.3, 1.1, 2.1], [0.24, 0.27, 0.32]),
    ),
    'warm_dim': (
        ([0.7, -0.8, 2.2], [0.68, 0.56, 0.42]),
        ([-1.1, 0.8, 1.9], [0.22, 0.22, 0.26]),
    ),
    'cool_bright': (
        ([0.4, -1.2, 2.7], [0.92, 0.95, 1.00]),
        ([-1.4, 0.9, 2.4], [0.55, 0.58, 0.65]),
    ),
    'side_shadow': (
        ([1.8, -0.2, 1.6], [0.95, 0.90, 0.82]),
        ([-1.6, 0.4, 1.8], [0.18, 0.20, 0.24]),
    ),
}

BASE_JOINTS = ('j_base_x', 'j_base_y', 'j_base_yaw', 'j_torso_z')
BASE_ACTUATORS = ('act_base_x', 'act_base_y', 'act_base_yaw', 'act_torso_z')

ARM_JOINTS = (
    'j1_base',
    'j2_shoulder',
    'j3_elbow',
    'j4_wrist_pitch',
    'j5_wrist_roll',
)
ARM_ACTUATORS = (
    'act_base',
    'act_shoulder',
    'act_elbow',
    'act_wrist_pitch',
    'act_wrist_roll',
)
HOME_POS = (0.05, 0.25, TABLE_Z + 0.30)


@dataclasses.dataclass(frozen=True)
class EpisodeLayout:
  """Complete deterministic episode metadata used for paired benchmarking."""

  episode_id: int
  clutter_level: str
  lighting: str
  surface: str
  command: commands.CommandSpec
  target_id: str
  dest_id: str
  target_pose: tuple[float, float, float]  # (x, y, yaw)
  dest_xy: tuple[float, float]
  distractors: tuple[tuple[str, float, float, float], ...]
  occluders: tuple[tuple[str, float, float, float, float, float], ...]  # id, x, y, w, d, h
  n_similar: int


def _cam_xyaxes(pos: tuple[float, float, float], target: tuple[float, float, float]) -> list[float]:
  p = np.asarray(pos, dtype=float)
  t = np.asarray(target, dtype=float)
  fwd = t - p
  fwd /= np.linalg.norm(fwd)
  up = np.array([0.0, 0.0, 1.0])
  right = np.cross(fwd, up)
  right /= np.linalg.norm(right)
  cam_up = np.cross(right, fwd)
  return [*right.tolist(), *cam_up.tolist()]


def solve_top_down_ik(
    x: float,
    y: float,
    z: float,
    desired_yaw: float = 0.0,
    base_pose: tuple[float, float, float] = MOBILE_HOME_POSE,
    torso_z: float = 0.0,
) -> tuple[float, float, float, float, float] | None:
  """Closed-form elbow-up IK in the mobile base's current pose + torso lift."""
  bx, by, byaw = base_pose
  dx_w = x - bx
  dy_w = y - by
  c, s = math.cos(-byaw), math.sin(-byaw)
  dx = c * dx_w - s * dy_w
  dy = s * dx_w + c * dy_w
  r = math.hypot(dx, dy)
  h = (z + D_TOOL) - (SHOULDER_Z + torso_z)
  dist_sq = r * r + h * h
  max_reach = L1 + L2 - 0.008
  min_reach = abs(L1 - L2) + 0.015
  dist = math.sqrt(dist_sq)
  if dist > max_reach or dist < min_reach:
    return None
  q1 = math.atan2(dy, dx)
  cos_q3 = max(-1.0, min(1.0, (dist_sq - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)))
  q3 = math.acos(cos_q3)
  phi = math.atan2(L2 * math.sin(q3), L1 + L2 * math.cos(q3))
  q2 = math.atan2(r, h) - phi
  q4 = math.pi - (q2 + q3)
  local_yaw = desired_yaw - byaw
  q5 = ((q1 - local_yaw) + math.pi) % (2.0 * math.pi) - math.pi
  return (q1, q2, q3, q4, q5)


def plan_mobile_path(
    start_xy: tuple[float, float], goal_xy: tuple[float, float]
) -> list[tuple[float, float]]:
  """Returns collision-free aisle waypoints around the kitchen island."""
  sx, sy = start_xy
  gx, gy = goal_xy
  kx = TABLE_HALF_X + MOBILE_BASE_RADIUS + 0.06  # 0.94 m
  ky = TABLE_HALF_Y + MOBILE_BASE_RADIUS + 0.06  # 0.72 m

  def _seg_hits_island(a: tuple[float, float], b: tuple[float, float]) -> bool:
    for t in np.linspace(0.0, 1.0, 17):
      px = a[0] + t * (b[0] - a[0])
      py = a[1] + t * (b[1] - a[1])
      if abs(px) < kx - 0.02 and abs(py) < ky - 0.02:
        return True
    return False

  if not _seg_hits_island((sx, sy), (gx, gy)):
    return [(gx, gy)]

  # Route cleanly around the nearest safe corner (or two corners if opposite sides)
  corners = [(-kx, ky), (kx, ky), (-kx, -ky), (kx, -ky)]
  best_path = None
  best_len = 1e9
  for c1 in corners:
    if not _seg_hits_island((sx, sy), c1) and not _seg_hits_island(c1, (gx, gy)):
      length = math.hypot(c1[0] - sx, c1[1] - sy) + math.hypot(gx - c1[0], gy - c1[1])
      if length < best_len:
        best_len = length
        best_path = [c1, (gx, gy)]
  if best_path is not None:
    return best_path
  for c1 in corners:
    if _seg_hits_island((sx, sy), c1):
      continue
    for c2 in corners:
      if c1 == c2 or _seg_hits_island(c1, c2) or _seg_hits_island(c2, (gx, gy)):
        continue
      length = (
          math.hypot(c1[0] - sx, c1[1] - sy)
          + math.hypot(c2[0] - c1[0], c2[1] - c1[1])
          + math.hypot(gx - c2[0], gy - c2[1])
      )
      if length < best_len:
        best_len = length
        best_path = [c1, c2, (gx, gy)]
  return best_path or [(gx, gy)]


def closest_island_pose(tx: float, ty: float) -> tuple[float, float, float]:
  """Chooses the nearest comfortable aisle pose facing target (tx, ty) anywhere in kitchen."""
  # Rear counter / stove / sink / espresso / fridge zone
  if ty > 0.88:
    bx = max(-1.60, min(2.15, tx))
    return (bx, 0.74, math.pi / 2.0)
  ky = TABLE_HALF_Y + MOBILE_BASE_RADIUS + 0.08  # 0.74 m
  kx = TABLE_HALF_X + MOBILE_BASE_RADIUS + 0.08  # 0.96 m
  candidates = [
      (max(-0.55, min(0.55, tx)), ky, -math.pi / 2.0),   # Rear aisle facing -Y
      (max(-0.55, min(0.55, tx)), -ky, math.pi / 2.0),   # Front aisle facing +Y
      (-kx, max(-0.25, min(0.25, ty)), 0.0),             # Left side facing +X
      (kx, max(-0.25, min(0.25, ty)), math.pi),          # Right side facing -X
  ]
  return min(candidates, key=lambda p: math.hypot(tx - p[0], ty - p[1]))


def sample_paired_episode(
    episode_id: int,
    clutter_level: str = 'L2',
    lighting: str | None = None,
    surface: str | None = None,
) -> EpisodeLayout:
  """Samples a deterministic episode where target/dest stay fixed across L0..L3."""
  if clutter_level not in CLUTTER_LEVELS:
    raise ValueError(f'Unknown clutter level: {clutter_level}')
  # Separate RNG streams so base task pose is IDENTICAL across all clutter levels!
  base_rng = np.random.default_rng(10_000 + episode_id)
  clutter_rng = np.random.default_rng(50_000 + episode_id * 13 + hash(clutter_level) % 7)

  target_id = 'red_mug'
  dest_choices = tuple(DEST_SPECS.keys())
  dest_id = dest_choices[int(base_rng.integers(0, len(dest_choices)))]

  tx = float(base_rng.uniform(0.06, 0.22))
  ty = float(base_rng.uniform(0.02, 0.16))
  tyaw = float(base_rng.uniform(-0.35, 0.35))
  dx = float(base_rng.uniform(0.18, 0.30))
  dy = float(base_rng.uniform(-0.24, -0.14))

  cfg = CLUTTER_LEVELS[clutter_level]
  occupied: list[tuple[float, float, float]] = [(tx, ty, 0.065), (dx, dy, 0.125)]

  def _place_item(rad: float, near_target: bool = False) -> tuple[float, float] | None:
    for _ in range(80):
      if near_target:
        ang = float(clutter_rng.uniform(0.0, 2.0 * math.pi))
        dist = float(clutter_rng.uniform(0.115, 0.205))
        x = tx + math.cos(ang) * dist
        y = ty + math.sin(ang) * dist
      else:
        x = float(clutter_rng.uniform(-0.04, 0.38))
        y = float(clutter_rng.uniform(-0.32, 0.32))
      if abs(x) > TABLE_HALF_X - 0.14 or abs(y) > TABLE_HALF_Y - 0.10:
        continue
      if math.hypot(x - 0.08, y) > 0.44:
        continue
      # Never block the target's top-down place spot next to destination
      if math.hypot(x - dx, y - dy) < 0.16:
        continue
      if any(math.hypot(x - ox, y - oy) < (rad + orad + 0.025) for ox, oy, orad in occupied):
        continue
      occupied.append((x, y, rad))
      return (x, y)
    return None

  distractors: list[tuple[str, float, float, float]] = []
  n_sim = cfg['n_similar']
  sim_pool = [d for d in SIMILAR_DISTRACTORS if d != target_id]
  for i in range(n_sim):
    oid = sim_pool[i % len(sim_pool)]
    pos = _place_item(OBJECT_SPECS[oid][1] + 0.02, near_target=True)
    if pos is not None:
      distractors.append((oid, pos[0], pos[1], float(clutter_rng.uniform(-0.5, 0.5))))

  dist_pool = [d for d in DISTINCT_DISTRACTORS if d not in {x[0] for x in distractors}]
  clutter_rng.shuffle(dist_pool)
  for i in range(cfg['n_distinct']):
    oid = dist_pool[i % len(dist_pool)]
    pos = _place_item(OBJECT_SPECS[oid][1] + 0.02, near_target=(i < 2))
    if pos is not None:
      distractors.append((oid, pos[0], pos[1], float(clutter_rng.uniform(-0.5, 0.5))))

  # Controlled line-of-sight occluder between RGBD_CAM and target
  occluders: list[tuple[str, float, float, float, float, float]] = []
  if cfg['n_occluders'] > 0:
    cam_xy = np.array(RGBD_CAM_POS[:2])
    tgt_xy = np.array([tx, ty])
    dir_to_cam = cam_xy - tgt_xy
    dir_to_cam /= np.linalg.norm(dir_to_cam)
    occ_dist = 0.145 if clutter_level == 'L3' else 0.165
    occ_xy = tgt_xy + dir_to_cam * occ_dist
    occ_h = 0.115 if clutter_level == 'L3' else 0.095
    occ_w = 0.048 if clutter_level == 'L3' else 0.042
    # Shift slightly sideways on L2 for partial occlusion (~25-45%)
    if clutter_level == 'L2':
      perp = np.array([-dir_to_cam[1], dir_to_cam[0]])
      occ_xy = occ_xy + perp * 0.022
    occluders.append(('occluder_0', float(occ_xy[0]), float(occ_xy[1]), occ_w, 0.032, occ_h))

  cmd = commands.make_command(
      target_id=target_id,
      dest_id=dest_id,
      relation='next to',
      rng=base_rng,
      use_disambiguating_phrase=(n_sim > 0 and clutter_level == 'L3'),
  )
  light_name = lighting or 'studio'
  surf_name = surface or 'marble'
  return EpisodeLayout(
      episode_id=episode_id,
      clutter_level=clutter_level,
      lighting=light_name,
      surface=surf_name,
      command=cmd,
      target_id=target_id,
      dest_id=dest_id,
      target_pose=(tx, ty, tyaw),
      dest_xy=(dx, dy),
      distractors=tuple(distractors),
      occluders=tuple(occluders),
      n_similar=sum(1 for d in distractors if d[0] in SIMILAR_DISTRACTORS),
  )


def build_episode_spec(
    layout: EpisodeLayout, include_occluders: bool = True
) -> mujoco.MjSpec:
  """Compiles an EpisodeLayout into a ready-to-simulate MuJoCo MjSpec."""
  spec = mujoco.MjSpec()
  spec.modelname = f'cluttered_{layout.clutter_level}_ep{layout.episode_id}'
  spec.compiler.degree = False
  spec.compiler.autolimits = True

  spec.option.timestep = 0.002
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 10.0
  spec.option.solmix = mujoco.mjtSolMix.mjSOLMIX_SERIES
  spec.option.fricmix = mujoco.mjtFricMix.mjFRICMIX_GEOMETRIC

  spec.visual.headlight.diffuse = [0.24, 0.24, 0.24]
  spec.visual.headlight.ambient = [0.26, 0.26, 0.28]
  spec.visual.headlight.specular = [0.16, 0.16, 0.16]
  spec.visual.global_.azimuth = 132.0
  spec.visual.global_.elevation = -25.0
  spec.visual.global_.offwidth = 1280
  spec.visual.global_.offheight = 720
  spec.visual.map.znear = 0.02

  spec.default.geom.solref = [0.005, 1.0]
  spec.default.geom.friction = [0.95, 0.015, 0.001]
  spec.default.geom.condim = 4
  spec.default.joint.armature = 0.02
  spec.default.joint.damping = [0.8, 0.0, 0.0]

  visual_only = spec.add_default('visual_only', spec.default)
  visual_only.geom.contype = 0
  visual_only.geom.conaffinity = 0
  visual_only.geom.group = 1
  visual_only.geom.mass = 0.0

  # Surface & common materials
  rgb1, rgb2, spec_s, shin_s = SURFACE_THEMES.get(
      layout.surface, SURFACE_THEMES['marble']
  )
  spec.add_texture(
      type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      rgb1=[0.90, 0.92, 0.95],
      rgb2=[0.74, 0.78, 0.84],
      width=512,
      height=3072,
  )
  spec.add_texture(
      name='table_tex',
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      rgb1=rgb1,
      rgb2=rgb2,
      mark=mujoco.mjtMark.mjMARK_NONE,
      width=256,
      height=256,
  )
  tmat = spec.add_material(
      name='table_mat', texrepeat=[10, 7], specular=spec_s, shininess=shin_s
  )
  tmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'table_tex'

  spec.add_texture(
      name='floor_tex',
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      rgb1=[0.80, 0.80, 0.82],
      rgb2=[0.74, 0.75, 0.77],
      mark=mujoco.mjtMark.mjMARK_EDGE,
      markrgb=[0.68, 0.69, 0.71],
      width=512,
      height=512,
  )
  fmat = spec.add_material(
      name='floor_mat', texrepeat=[4, 4], texuniform=True, reflectance=0.05
  )
  fmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'floor_tex'

  for name, rgba, spv, shv in (
      ('arm_white', [0.93, 0.93, 0.92, 1.0], 0.40, 0.50),
      ('joint_dark', [0.18, 0.20, 0.23, 1.0], 0.52, 0.62),
      ('accent_blue', [0.17, 0.46, 0.76, 1.0], 0.40, 0.50),
      ('rubber_pad', [0.10, 0.11, 0.12, 1.0], 0.08, 0.10),
      ('tin_metal', [0.78, 0.80, 0.82, 1.0], 0.70, 0.80),
      ('stainless', [0.72, 0.74, 0.77, 1.0], 0.78, 0.85),
      ('cream_label', [0.96, 0.94, 0.88, 1.0], 0.12, 0.16),
      ('espresso', [0.18, 0.11, 0.07, 1.0], 0.30, 0.40),
      ('occluder_mat', [0.44, 0.40, 0.36, 1.0], 0.12, 0.16),
      ('cabinet_sage', [0.27, 0.36, 0.33, 1.0], 0.14, 0.22),
      ('cabinet_panel', [0.23, 0.31, 0.28, 1.0], 0.10, 0.18),
      ('kickplate_dark', [0.14, 0.16, 0.16, 1.0], 0.10, 0.14),
      ('brushed_brass', [0.76, 0.62, 0.34, 1.0], 0.68, 0.78),
      ('wall_plaster', [0.89, 0.86, 0.81, 1.0], 0.05, 0.08),
      ('trim_white', [0.93, 0.91, 0.88, 1.0], 0.14, 0.20),
      ('oak_wood', [0.68, 0.50, 0.33, 1.0], 0.16, 0.22),
      ('oven_glass', [0.09, 0.10, 0.12, 1.0], 0.85, 0.92),
      ('terracotta', [0.74, 0.40, 0.28, 1.0], 0.12, 0.16),
      ('herb_green', [0.26, 0.54, 0.28, 1.0], 0.14, 0.20),
      ('towel_linen', [0.85, 0.81, 0.74, 1.0], 0.05, 0.08),
      ('towel_stripe', [0.30, 0.44, 0.48, 1.0], 0.05, 0.08),
      ('art_canvas', [0.86, 0.82, 0.75, 1.0], 0.05, 0.08),
      ('art_accent', [0.66, 0.38, 0.28, 1.0], 0.05, 0.08),
      ('art_sage', [0.34, 0.46, 0.42, 1.0], 0.05, 0.08),
      ('ceiling_mat', [0.92, 0.90, 0.87, 1.0], 0.04, 0.06),
      ('lamp_glow', [1.00, 0.93, 0.78, 1.0], 0.20, 0.20),
  ):
    spec.add_material(name=name, rgba=rgba, specular=spv, shininess=shv)

  spec.add_material(
      name='window_sky', rgba=[0.86, 0.93, 1.0, 1.0],
      specular=0.05, shininess=0.05, emission=0.45,
  )
  spec.add_texture(
      name='backsplash_tex',
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      rgb1=[0.95, 0.93, 0.89],
      rgb2=[0.92, 0.90, 0.86],
      mark=mujoco.mjtMark.mjMARK_EDGE,
      markrgb=[0.80, 0.78, 0.73],
      width=256,
      height=256,
  )
  bmat = spec.add_material(
      name='subway_tile', texrepeat=[18, 6], specular=0.30, shininess=0.45
  )
  bmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'backsplash_tex'

  world = spec.worldbody
  (kpos, kcol), (fpos, fcol) = LIGHTING_PRESETS.get(
      layout.lighting, LIGHTING_PRESETS['studio']
  )
  world.add_light(
      name='key_light', pos=kpos, dir=[-kpos[0], -kpos[1], -kpos[2]],
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
      diffuse=kcol, specular=[0.28, 0.28, 0.28], castshadow=True,
  )
  world.add_light(
      name='fill_light', pos=fpos, dir=[-fpos[0], -fpos[1], -fpos[2]],
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
      diffuse=fcol, specular=[0.10, 0.10, 0.10], castshadow=False,
  )
  world.add_light(
      name='window_bounce', pos=[-1.8, -0.4, 2.1], dir=[0.85, 0.35, -0.25],
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
      diffuse=[0.24, 0.26, 0.30], specular=[0.06, 0.06, 0.06], castshadow=False,
  )

  # Calibrated RGB-D camera used by Florence-2 / Grounding DINO / depth backprojection
  world.add_camera(
      name='rgbd_cam',
      pos=list(RGBD_CAM_POS),
      xyaxes=_cam_xyaxes(RGBD_CAM_POS, RGBD_CAM_TARGET),
      fovy=RGBD_CAM_FOVY,
  )
  # Floor & workbench table
  world.add_geom(
      name='floor', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material='floor_mat'
  )
  table = world.add_body(name='table', pos=[0, 0, 0])
  table.add_geom(
      name='tabletop',
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.0, TABLE_Z - TABLE_THICKNESS / 2.0],
      size=[TABLE_HALF_X, TABLE_HALF_Y, TABLE_THICKNESS / 2.0],
      material='table_mat',
      friction=[0.95, 0.015, 0.001],
  )
  # Kitchen island cabinet base + full surrounding home kitchen architecture
  _build_full_kitchen(world, table, visual_only)

  # Fixed-base Franka-proportioned arm with wrist camera
  _build_robot(world, visual_only)

  # Destination container (static bowl / plate)
  _build_destination(spec, world, visual_only, layout.dest_id, layout.dest_xy)

  # Target object + distractors
  _build_object(spec, world, visual_only, layout.target_id, *layout.target_pose)
  for i, (oid, ox, oy, oyaw) in enumerate(layout.distractors):
    _build_object(
        spec, world, visual_only, oid, ox, oy, oyaw, body_name=f'dist_{i}_{oid}'
    )

  # Controlled line-of-sight occluders (milk carton / tall pantry block)
  if include_occluders:
    for occ_name, ox, oy, ow, od, oh in layout.occluders:
      obody = world.add_body(name=occ_name, pos=[ox, oy, TABLE_Z + oh / 2.0])
      obody.add_freejoint(name=f'{occ_name}_free')
      obody.add_geom(
          name=f'{occ_name}_geom',
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=[ow / 2.0, od / 2.0, oh / 2.0],
          material='occluder_mat',
          density=500.0,
          friction=[1.1, 0.02, 0.001],
      )
      obody.add_geom(
          visual_only,
          name=f'{occ_name}_stripe',
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[0.0, 0.0, oh * 0.15],
          size=[ow / 2.0 + 0.0006, od / 2.0 + 0.0006, oh * 0.12],
          material='cream_label',
      )

  # Graspable whole-kitchen items on the rear counter / stove / sink / fridge
  _build_kitchen_items(spec, world, visual_only)

  # Symmetric gripper equality & position servos (mobile base + torso + arm + gripper)
  eq = spec.add_equality(
      type=mujoco.mjtEq.mjEQ_JOINT, name1='j_finger_r', name2='j_finger_l'
  )
  eq.data[0:5] = [0.0, 1.0, 0.0, 0.0, 0.0]

  for act_name, jnt_name, kp, flim, crange in (
      ('act_base_x', 'j_base_x', 800.0, 220.0, list(BASE_X_RANGE)),
      ('act_base_y', 'j_base_y', 800.0, 220.0, list(BASE_Y_RANGE)),
      ('act_base_yaw', 'j_base_yaw', 350.0, 90.0, [-3.1416, 3.1416]),
      ('act_torso_z', 'j_torso_z', 900.0, 240.0, list(TORSO_Z_RANGE)),
      ('act_base', 'j1_base', 450.0, 56.0, [-2.8, 2.8]),
      ('act_shoulder', 'j2_shoulder', 560.0, 72.0, [-1.9, 1.9]),
      ('act_elbow', 'j3_elbow', 440.0, 56.0, [-2.8, 2.8]),
      ('act_wrist_pitch', 'j4_wrist_pitch', 260.0, 34.0, [-2.8, 2.8]),
      ('act_wrist_roll', 'j5_wrist_roll', 150.0, 18.0, [-3.14, 3.14]),
      ('act_finger_l', 'j_finger_l', 1400.0, 28.0, [MIN_HALF_GAP, MAX_HALF_GAP]),
      ('act_finger_r', 'j_finger_r', 1400.0, 28.0, [MIN_HALF_GAP, MAX_HALF_GAP]),
  ):
    act = spec.add_actuator(
        name=act_name, target=jnt_name, trntype=mujoco.mjtTrn.mjTRN_JOINT
    )
    act.set_to_position(kp=kp, dampratio=1.0)
    act.forcelimited = True
    act.forcerange = [-flim, flim]
    act.ctrllimited = True
    act.ctrlrange = crange

  home_q = solve_top_down_ik(*HOME_POS, 0.0, MOBILE_HOME_POSE, 0.0) or (0.0, -0.3, 1.4, 2.0, 0.0)
  qpos = [*MOBILE_HOME_POSE, 0.0, *home_q, 0.048, 0.048]
  # Target freejoint
  th = OBJECT_SPECS[layout.target_id][2] * 0.5
  tx, ty, tyaw = layout.target_pose
  qpos.extend([tx, ty, TABLE_Z + th, math.cos(tyaw / 2), 0, 0, math.sin(tyaw / 2)])
  for oid, ox, oy, oyaw in layout.distractors:
    dh = OBJECT_SPECS[oid][2] * 0.5
    qpos.extend([ox, oy, TABLE_Z + dh, math.cos(oyaw / 2), 0, 0, math.sin(oyaw / 2)])
  if include_occluders:
    for _, ox, oy, _, _, oh in layout.occluders:
      qpos.extend([ox, oy, TABLE_Z + oh / 2.0, 1.0, 0.0, 0.0, 0.0])
  for _, _, _, kh, _, _, kx, ky, kz in KITCHEN_ITEMS:
    qpos.extend([kx, ky, kz + kh * 0.5, 1.0, 0.0, 0.0, 0.0])
  spec.add_key(name='home', qpos=qpos, ctrl=[*MOBILE_HOME_POSE, 0.0, *home_q, 0.048, 0.048])
  return spec


def _build_robot(world: mujoco.MjsBody, visual_only: mujoco.MjsDefault) -> None:
  # Holonomic wheeled mobile base standing cleanly on the kitchen floor (z = 0)
  mobile = world.add_body(name='mobile_base', pos=[0.0, 0.0, 0.0])
  mobile.add_joint(
      name='j_base_x', type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0],
      range=list(BASE_X_RANGE), damping=35.0, armature=1.2,
  )
  mobile.add_joint(
      name='j_base_y', type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0],
      range=list(BASE_Y_RANGE), damping=35.0, armature=1.2,
  )
  mobile.add_joint(
      name='j_base_yaw', type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
      range=[-3.1416, 3.1416], damping=14.0, armature=0.4,
  )
  # Low-profile wheeled chassis + status ring + lidar puck + elevating column
  mobile.add_geom(
      name='chassis_lower', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.095], size=[MOBILE_BASE_RADIUS, 0.068],
      material='joint_dark', density=900.0,
  )
  mobile.add_geom(
      visual_only, name='chassis_deck', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.178], size=[MOBILE_BASE_RADIUS - 0.008, 0.016],
      material='arm_white',
  )
  mobile.add_geom(
      visual_only, name='chassis_ring', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.160], size=[MOBILE_BASE_RADIUS + 0.002, 0.009],
      material='accent_blue',
  )
  # Front lidar / sensor puck indicating +X forward heading
  mobile.add_geom(
      visual_only, name='chassis_front_lidar', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[MOBILE_BASE_RADIUS - 0.045, 0.0, 0.212], size=[0.036, 0.020],
      material='joint_dark',
  )
  mobile.add_geom(
      visual_only, name='chassis_heading_bar', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[MOBILE_BASE_RADIUS - 0.002, 0.0, 0.125], size=[0.008, 0.060, 0.014],
      material='accent_blue',
  )
  # Four rubber drive/caster wheels touching the floor at z = 0
  for side, wy in (('l', 0.155), ('r', -0.155)):
    mobile.add_geom(
        visual_only, name=f'wheel_drive_{side}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, wy, 0.052], euler=[math.pi / 2.0, 0.0, 0.0],
        size=[0.052, 0.020], material='rubber_pad',
    )
    mobile.add_geom(
        visual_only, name=f'wheel_hub_{side}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, wy + (0.016 if wy > 0 else -0.016), 0.052],
        euler=[math.pi / 2.0, 0.0, 0.0], size=[0.024, 0.006], material='tin_metal',
    )
  for tag, wx in (('f', 0.145), ('b', -0.145)):
    mobile.add_geom(
        visual_only, name=f'caster_{tag}', type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[wx, 0.0, 0.028], size=[0.028], material='tin_metal',
    )
  # Outer elevating column sleeve rising from deck (0.19) to MOBILE_DECK_Z (0.78)
  col_h = (MOBILE_DECK_Z - 0.19) * 0.5
  mobile.add_geom(
      name='pedestal_column', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.19 + col_h], size=[0.080, col_h],
      material='arm_white', density=700.0,
  )
  mobile.add_geom(
      visual_only, name='pedestal_base_flange', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.210], size=[0.104, 0.020], material='joint_dark',
  )
  mobile.add_geom(
      visual_only, name='pedestal_stripe', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.48], size=[0.084, 0.015], material='joint_dark',
  )
  # Structural side ribs along outer column
  for side, rx in (('f', 0.072), ('b', -0.072)):
    mobile.add_geom(
        visual_only, name=f'pedestal_rib_{side}', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[rx, 0.0, 0.19 + col_h], size=[0.014, 0.024, col_h - 0.02],
        material='stainless',
    )
  # Machined top wiper seal collar around telescoping piston
  mobile.add_geom(
      visual_only, name='pedestal_top_collar', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, MOBILE_DECK_Z - 0.016], size=[0.090, 0.018],
      material='joint_dark',
  )
  mobile.add_geom(
      visual_only, name='pedestal_accent_ring', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, MOBILE_DECK_Z - 0.042], size=[0.084, 0.008],
      material='accent_blue',
  )

  # Arm mounted on solid telescoping steel mast (j_torso_z in [0, 0.28])
  base = mobile.add_body(
      name='robot_base', pos=[0.0, 0.0, MOBILE_DECK_Z]
  )
  base.add_joint(
      name='j_torso_z', type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1],
      range=list(TORSO_Z_RANGE), damping=30.0, armature=0.8,
  )
  # Smooth brushed-steel inner telescoping piston (extends 0.42 m down -> zero gap!)
  base.add_geom(
      visual_only, name='torso_inner_mast', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, -0.21], size=[0.062, 0.21], material='stainless',
  )
  # Heavy machined mounting flange with bolts
  base.add_geom(
      name='base_pedestal',
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0, 0, BASE_HEIGHT / 2],
      size=[0.092, BASE_HEIGHT / 2],
      material='joint_dark',
      density=1800.0,
  )
  base.add_geom(
      visual_only, name='base_flange_ring', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0, 0, 0.010], size=[0.100, 0.012], material='stainless',
  )
  for b_ang in (0.0, math.pi / 2.0, math.pi, -math.pi / 2.0):
    base.add_geom(
        visual_only, name=f'base_bolt_{b_ang:.2f}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[math.cos(b_ang) * 0.088, math.sin(b_ang) * 0.088, 0.025],
        size=[0.008, 0.006], material='tin_metal',
    )

  # --- Link 1: Rotating waist turret + forked shoulder clevis ---
  link1 = base.add_body(name='link1', pos=[0, 0, BASE_HEIGHT])
  link1.add_joint(
      name='j1_base', type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
      range=[-2.8, 2.8], damping=1.8, armature=0.05,
  )
  link1.add_geom(
      name='turret', type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, 0.044],
      size=[0.072, 0.046], material='arm_white', density=1400.0,
  )
  link1.add_geom(
      visual_only, name='turret_collar', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0, 0, 0.006], size=[0.078, 0.010], material='accent_blue',
  )
  # Twin clevis cheeks bracketing the shoulder servo drum (zero seam!)
  for side, cy in (('l', 0.058), ('r', -0.058)):
    link1.add_geom(
        visual_only, name=f'shoulder_cheek_{side}', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, cy, 0.068], size=[0.044, 0.014, 0.042], material='arm_white',
    )
    link1.add_geom(
        visual_only, name=f'shoulder_cap_{side}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, cy + (0.016 if cy > 0 else -0.016), SHOULDER_OFFSET_Z],
        euler=[math.pi / 2.0, 0.0, 0.0], size=[0.042, 0.008], material='stainless',
    )
  link1.add_geom(
      name='shoulder_drum', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0, 0, SHOULDER_OFFSET_Z], euler=[math.pi / 2, 0, 0],
      size=[0.054, 0.074], material='joint_dark', density=1200.0,
  )

  # --- Link 2: Reinforced heavy-duty upper arm (full span 0..L1, zero gaps!) ---
  link2 = link1.add_body(name='link2', pos=[0, 0, SHOULDER_OFFSET_Z])
  link2.add_joint(
      name='j2_shoulder', type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0],
      range=[-1.9, 1.9], damping=2.2, armature=0.06,
  )
  link2.add_geom(
      name='upper_arm', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=[0, 0, 0.0, 0, 0, L1], size=[0.044],
      material='arm_white', density=1100.0,
  )
  # Structural side stiffener plates & rear cable conduit
  link2.add_geom(
      visual_only, name='upper_spine', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.0, L1 * 0.5], size=[0.028, 0.045, L1 * 0.34], material='arm_white',
  )
  link2.add_geom(
      visual_only, name='upper_cable', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=[-0.046, 0.0, 0.05, -0.042, 0.0, L1 - 0.05], size=[0.010],
      material='joint_dark',
  )
  link2.add_geom(
      visual_only, name='upper_ring_lo', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0, 0, L1 * 0.24], size=[0.052, 0.012], material='accent_blue',
  )
  link2.add_geom(
      visual_only, name='upper_ring_hi', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0, 0, L1 * 0.78], size=[0.051, 0.010], material='joint_dark',
  )
  # Heavy elbow servo drum + machined bearing caps
  link2.add_geom(
      name='elbow_drum', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0, 0, L1], euler=[math.pi / 2, 0, 0],
      size=[0.046, 0.066], material='joint_dark', density=1100.0,
  )
  for side, cy in (('l', 0.068), ('r', -0.068)):
    link2.add_geom(
        visual_only, name=f'elbow_cap_{side}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, cy, L1], euler=[math.pi / 2.0, 0.0, 0.0],
        size=[0.036, 0.008], material='stainless',
    )

  # --- Link 3: Reinforced heavy-duty forearm (full span 0..L2, zero gaps!) ---
  link3 = link2.add_body(name='link3', pos=[0, 0, L1])
  link3.add_joint(
      name='j3_elbow', type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0],
      range=[-2.8, 2.8], damping=1.8, armature=0.04,
  )
  link3.add_geom(
      name='forearm', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=[0, 0, 0.0, 0, 0, L2], size=[0.036],
      material='arm_white', density=950.0,
  )
  link3.add_geom(
      visual_only, name='forearm_rib', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.0, L2 * 0.48], size=[0.025, 0.039, L2 * 0.34], material='arm_white',
  )
  link3.add_geom(
      visual_only, name='forearm_cable', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=[-0.036, 0.0, 0.05, -0.032, 0.0, L2 - 0.05], size=[0.009],
      material='joint_dark',
  )
  link3.add_geom(
      visual_only, name='forearm_ring', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0, 0, L2 * 0.50], size=[0.040, 0.011], material='accent_blue',
  )
  # Wrist pitch servo drum + twin cheek caps
  link3.add_geom(
      name='wrist_drum', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0, 0, L2], euler=[math.pi / 2, 0, 0],
      size=[0.036, 0.052], material='joint_dark', density=900.0,
  )
  for side, cy in (('l', 0.054), ('r', -0.054)):
    link3.add_geom(
        visual_only, name=f'wrist_cap_{side}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, cy, L2], euler=[math.pi / 2.0, 0.0, 0.0],
        size=[0.028, 0.007], material='stainless',
    )

  # --- Link 4: Seamless wrist pitch gimbal (overlapping sphere knuckle!) ---
  link4 = link3.add_body(name='link4', pos=[0, 0, L2])
  link4.add_joint(
      name='j4_wrist_pitch', type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0],
      range=[-2.8, 2.8], damping=1.0, armature=0.02,
  )
  link4.add_geom(
      visual_only, name='wrist_knuckle', type=mujoco.mjtGeom.mjGEOM_SPHERE,
      pos=[0, 0, 0.0], size=[0.036], material='joint_dark',
  )
  link4.add_geom(
      name='wrist_body', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0, 0, WRIST_LEN * 0.5 + 0.004], size=[0.033, WRIST_LEN * 0.5 + 0.006],
      material='arm_white', density=900.0,
  )
  link4.add_geom(
      visual_only, name='wrist_flange', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0, 0, WRIST_LEN], size=[0.036, 0.008], material='stainless',
  )

  # --- Link 5: Robust parallel-jaw gripper housing + guided fingers ---
  link5 = link4.add_body(name='panda_hand', pos=[0, 0, WRIST_LEN])
  link5.add_joint(
      name='j5_wrist_roll', type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
      range=[-3.14, 3.14], damping=0.6, armature=0.01,
  )
  link5.add_geom(
      name='palm_collar', type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, 0.010],
      size=[0.034, 0.012], material='accent_blue', density=800.0,
  )
  link5.add_geom(
      name='palm_bar', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0, 0, PALM_LEN - 0.012], size=[0.026, 0.064, 0.014],
      material='joint_dark', density=850.0,
  )
  # Linear guide rails inside palm slot
  link5.add_geom(
      visual_only, name='palm_rail', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0, 0, PALM_LEN + 0.001], size=[0.018, 0.060, 0.004],
      material='stainless',
  )
  # Wrist camera housing for closed-loop post-grasp verification!
  link5.add_geom(
      visual_only, name='wrist_cam_pod', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.036, 0.0, 0.020], size=[0.012, 0.020, 0.010],
      material='joint_dark',
  )
  link5.add_camera(
      name='wrist_cam',
      pos=[0.046, 0.0, 0.018],
      xyaxes=[0.0, 1.0, 0.0, 0.96, 0.0, 0.28],
      fovy=58.0,
  )
  link5.add_site(
      name='ee_site', pos=[0, 0, PALM_LEN + FINGER_REACH],
      size=[0.008], rgba=[0.17, 0.46, 0.76, 0.5], group=2,
  )
  for side, sign, jname in (('l', 1.0, 'j_finger_l'), ('r', -1.0, 'j_finger_r')):
    finger = link5.add_body(name=f'finger_{side}', pos=[0, 0, PALM_LEN])
    finger.add_joint(
        name=jname, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, sign, 0],
        range=[MIN_HALF_GAP, MAX_HALF_GAP], damping=1.4, armature=0.005,
    )
    # Guided aluminum carriage block seated flush against palm rail
    finger.add_geom(
        visual_only, name=f'finger_{side}_carriage', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0, sign * (PAD_HALF_Y + 0.006), 0.004],
        size=[0.020, 0.012, 0.010], material='joint_dark',
    )
    # Thick reinforced finger blade overlapping smoothly into carriage & pad
    finger.add_geom(
        name=f'finger_{side}_blade', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0, sign * (PAD_HALF_Y + 0.007), FINGER_REACH * 0.48],
        size=[0.017, 0.007, FINGER_REACH * 0.48],
        material='arm_white', density=900.0,
    )
    # High-friction rubber fingertip pad (inner face EXACTLY at y = 0)
    finger.add_geom(
        name=f'finger_{side}_pad', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0, sign * PAD_HALF_Y, FINGER_REACH],
        size=[PAD_HALF_X, PAD_HALF_Y, PAD_HALF_Z],
        material='rubber_pad', density=1100.0, condim=4,
        friction=[2.2, 0.08, 0.002], solref=[0.004, 1.0],
    )


def _build_destination(
    spec: mujoco.MjSpec,
    world: mujoco.MjsBody,
    visual_only: mujoco.MjsDefault,
    dest_id: str,
    dest_xy: tuple[float, float],
) -> None:
  shape, rad, h, rgb = DEST_SPECS[dest_id]
  spec.add_material(name=f'mat_{dest_id}', rgba=[*rgb, 1.0], specular=0.25, shininess=0.35)
  body = world.add_body(name=dest_id, pos=[dest_xy[0], dest_xy[1], TABLE_Z])
  body.add_geom(
      name=f'{dest_id}_base',
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0, 0, h * 0.5],
      size=[rad, h * 0.5],
      material=f'mat_{dest_id}',
  )
  if shape == 'bowl':
    body.add_geom(
        visual_only, name=f'{dest_id}_inner',
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0, 0, h + 0.0005],
        size=[rad * 0.80, 0.001],
        rgba=[rgb[0] * 0.72, rgb[1] * 0.72, rgb[2] * 0.72, 1.0],
    )


def _build_object(
    spec: mujoco.MjSpec,
    world: mujoco.MjsBody,
    visual_only: mujoco.MjsDefault,
    oid: str,
    x: float,
    y: float,
    yaw: float,
    body_name: str | None = None,
) -> None:
  name = body_name or oid
  shape, rad, h, rgb, density = OBJECT_SPECS[oid]
  mat_name = f'mat_{name}'
  spec.add_material(name=mat_name, rgba=[*rgb, 1.0], specular=0.28, shininess=0.40)
  half_h = h * 0.5
  body = world.add_body(
      name=name,
      pos=[x, y, TABLE_Z + half_h],
      quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
  )
  body.add_freejoint(name=f'{name}_free')
  if shape == 'box':
    body.add_geom(
        name=f'{name}_col', type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[rad, rad, half_h], material=mat_name, density=density,
        condim=4, friction=[1.6, 0.05, 0.001], solref=[0.004, 1.0],
    )
    body.add_geom(
        visual_only, name=f'{name}_label', type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[rad + 0.0009, rad + 0.0009, half_h * 0.34], material='cream_label',
    )
  else:
    body.add_geom(
        name=f'{name}_col', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[rad, half_h], material=mat_name, density=density,
        condim=4, friction=[1.7, 0.05, 0.001], solref=[0.004, 1.0],
    )
    if shape == 'mug':
      body.add_geom(
          visual_only, name=f'{name}_coffee', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, half_h - 0.0004], size=[rad * 0.80, 0.001], material='espresso',
      )
      body.add_geom(
          visual_only, name=f'{name}_h1', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
          fromto=[rad * 0.85, 0, half_h * 0.45, rad + 0.015, 0, half_h * 0.35],
          size=[0.0048], material=mat_name,
      )
      body.add_geom(
          visual_only, name=f'{name}_h2', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
          fromto=[rad + 0.015, 0, half_h * 0.35, rad + 0.015, 0, -half_h * 0.35],
          size=[0.0048], material=mat_name,
      )
      body.add_geom(
          visual_only, name=f'{name}_h3', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
          fromto=[rad + 0.015, 0, -half_h * 0.35, rad * 0.85, 0, -half_h * 0.45],
          size=[0.0048], material=mat_name,
      )
    elif shape == 'cyl':
      body.add_geom(
          visual_only, name=f'{name}_label', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, -half_h * 0.30], size=[rad + 0.0009, half_h * 0.36],
          material='cream_label',
      )
      for tag, zoff in (('top', half_h - 0.0022), ('bot', -half_h + 0.0022)):
        body.add_geom(
            visual_only, name=f'{name}_rim_{tag}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0, 0, zoff], size=[rad + 0.0012, 0.0032], material='tin_metal',
        )
    elif shape == 'jar':
      body.add_geom(
          visual_only, name=f'{name}_lid', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, half_h - 0.0052], size=[rad + 0.0014, 0.0062], material='tin_metal',
      )
      body.add_geom(
          visual_only, name=f'{name}_label', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          size=[rad + 0.0009, half_h * 0.36], material='cream_label',
      )


def _build_full_kitchen(
    world: mujoco.MjsBody,
    table: mujoco.MjsBody,
    visual_only: mujoco.MjsDefault,
) -> None:
  """Builds a complete surrounding modern kitchen around the robot island.

  All surrounding walls, cabinetry, appliances, window, pendant lights, and
  accent props are visual-only (zero collision cost, zero impact on paired
  clutter episodes or robot kinematics).
  """
  # --- 1. Kitchen island cabinet base under the active tabletop ---
  cab_h = TABLE_Z - TABLE_THICKNESS - 0.09
  table.add_geom(
      name='island_cabinet',
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.02, 0.09 + cab_h / 2.0],
      size=[TABLE_HALF_X - 0.03, TABLE_HALF_Y - 0.04, cab_h / 2.0],
      material='cabinet_sage',
  )
  table.add_geom(
      name='island_kickplate',
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, 0.05, 0.045],
      size=[TABLE_HALF_X - 0.04, TABLE_HALF_Y - 0.08, 0.045],
      material='kickplate_dark',
  )
  # Island front drawers & doors facing rgbd_cam (-Y side)
  iy = -(TABLE_HALF_Y - 0.015)
  for col_x in (-0.41, 0.0, 0.41):
    table.add_geom(
        visual_only, name=f'island_drawer_{col_x:.2f}',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[col_x, iy, TABLE_Z - 0.14], size=[0.19, 0.008, 0.068],
        material='cabinet_panel',
    )
    table.add_geom(
        visual_only, name=f'island_pull_{col_x:.2f}',
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[col_x, iy - 0.020, TABLE_Z - 0.14],
        euler=[0.0, math.pi / 2.0, 0.0], size=[0.007, 0.056],
        material='brushed_brass',
    )
    table.add_geom(
        visual_only, name=f'island_door_{col_x:.2f}',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[col_x, iy, 0.35], size=[0.19, 0.008, 0.24],
        material='cabinet_panel',
    )
    knob_x = col_x + (0.13 if col_x <= 0 else -0.13)
    table.add_geom(
        visual_only, name=f'island_knob_{col_x:.2f}',
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[knob_x, iy - 0.018, 0.50], size=[0.010],
        material='brushed_brass',
    )

  # Out-of-reach island countertop props (herb planter + folded linen towel)
  px, py = -0.57, 0.33
  table.add_geom(
      visual_only, name='island_herb_pot', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[px, py, TABLE_Z + 0.052], size=[0.050, 0.052], material='terracotta',
  )
  table.add_geom(
      visual_only, name='island_herb_rim', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[px, py, TABLE_Z + 0.098], size=[0.055, 0.009], material='terracotta',
  )
  for dx, dy, dz, r in (
      (0.0, 0.0, 0.135, 0.038),
      (-0.022, 0.018, 0.155, 0.025),
      (0.024, -0.016, 0.152, 0.024),
      (0.012, 0.022, 0.162, 0.021),
  ):
    table.add_geom(
        visual_only, name=f'island_herb_{dx:.2f}_{dy:.2f}',
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[px + dx, py + dy, TABLE_Z + dz], size=[r], material='herb_green',
    )
  table.add_geom(
      visual_only, name='island_towel', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[-0.56, -0.32, TABLE_Z + 0.005], size=[0.085, 0.10, 0.005],
      euler=[0.0, 0.0, 0.16], material='towel_linen',
  )
  table.add_geom(
      visual_only, name='island_towel_stripe', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[-0.56, -0.32, TABLE_Z + 0.0108], size=[0.085, 0.016, 0.0005],
      euler=[0.0, 0.0, 0.16], material='towel_stripe',
  )

  # --- 2. Room shell: rear wall, left/right walls, ceiling ---
  k = world.add_body(name='kitchen_room', pos=[0.0, 0.0, 0.0])
  wall_y = 1.62
  room_half_x = 2.65
  room_h = 2.65

  # Rear wall + baseboard + ceiling
  k.add_geom(
      visual_only, name='rear_wall', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, wall_y + 0.05, room_h / 2.0],
      size=[room_half_x + 0.10, 0.05, room_h / 2.0],
      material='wall_plaster',
  )
  k.add_geom(
      visual_only, name='rear_baseboard', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, wall_y - 0.008, 0.055],
      size=[room_half_x, 0.012, 0.055],
      material='trim_white',
  )
  # Left & right walls
  for side, sx in (('left', -room_half_x), ('right', room_half_x)):
    k.add_geom(
        visual_only, name=f'{side}_wall', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[sx, 0.15, room_h / 2.0],
        size=[0.05, 1.55, room_h / 2.0],
        material='wall_plaster',
    )
    k.add_geom(
        visual_only, name=f'{side}_baseboard', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[sx - (0.05 if side == 'right' else -0.05), 0.15, 0.055],
        size=[0.012, 1.50, 0.055],
        material='trim_white',
    )
  # Light-bouncing room ceiling omitted from directional shadow blocking via
  # leaving upper frame open above room walls (pendants hang from truss).

  # --- 3. Rear counter run, cabinets, backsplash & upper cabinets ---
  back_d = 0.30
  back_cy = wall_y - back_d
  rear_z = 0.90
  # Kickplate + lower cabinet run (spans right of refrigerator: x in [-1.20, +2.45])
  run_cx = 0.62
  run_hx = 1.82
  k.add_geom(
      visual_only, name='rear_kickplate', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[run_cx, back_cy + 0.04, 0.045],
      size=[run_hx, back_d - 0.04, 0.045],
      material='kickplate_dark',
  )
  k.add_geom(
      visual_only, name='rear_lower_cab', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[run_cx, back_cy, 0.09 + (rear_z - 0.13) / 2.0],
      size=[run_hx, back_d, (rear_z - 0.13) / 2.0],
      material='cabinet_sage',
  )
  # Make rear countertop SOLID so whole-kitchen items rest & collide naturally!
  k.add_geom(
      name='rear_countertop', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[run_cx, back_cy - 0.015, rear_z - 0.02],
      size=[run_hx + 0.02, back_d + 0.02, 0.02],
      material='table_mat',
      friction=[0.95, 0.015, 0.001],
  )
  # Subway-tile backsplash strip behind rear countertop
  k.add_geom(
      visual_only, name='rear_backsplash', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[run_cx, wall_y - 0.008, rear_z + 0.31],
      size=[run_hx + 0.02, 0.012, 0.31],
      material='subway_tile',
  )
  # Lower cabinet door faces (skip stove cutout at x in [-0.38, 0.38])
  rear_fy = back_cy - back_d - 0.008
  for cx in (-0.90, -0.58, 0.60, 0.96, 1.32, 1.68, 2.04):
    k.add_geom(
        visual_only, name=f'rear_door_{cx:.2f}', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[cx, rear_fy, 0.42], size=[0.16, 0.008, 0.27],
        material='cabinet_panel',
    )
    k.add_geom(
        visual_only, name=f'rear_knob_{cx:.2f}', type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[cx + 0.10, rear_fy - 0.016, 0.60], size=[0.010],
        material='brushed_brass',
    )
    k.add_geom(
        visual_only, name=f'rear_drw_{cx:.2f}', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[cx, rear_fy, 0.78], size=[0.16, 0.008, 0.065],
        material='cabinet_panel',
    )
    k.add_geom(
        visual_only, name=f'rear_pull_{cx:.2f}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[cx, rear_fy - 0.018, 0.78],
        euler=[0.0, math.pi / 2.0, 0.0], size=[0.006, 0.050],
        material='brushed_brass',
    )

  # Upper wall cabinets flanking the range hood
  up_y = wall_y - 0.18
  for tag, ux, uhx in (('left', -0.78, 0.42), ('right', 1.42, 0.98)):
    k.add_geom(
        visual_only, name=f'upper_cab_{tag}', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[ux, up_y, 1.92], size=[uhx, 0.18, 0.40],
        material='cabinet_sage',
    )
    k.add_geom(
        visual_only, name=f'upper_trim_{tag}', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[ux, up_y - 0.01, 2.34], size=[uhx + 0.02, 0.195, 0.022],
        material='cabinet_panel',
    )
  for ux in (-0.98, -0.58, 0.72, 1.18, 1.64, 2.10):
    k.add_geom(
        visual_only, name=f'upper_door_{ux:.2f}', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[ux, up_y - 0.188, 1.92], size=[0.18, 0.008, 0.36],
        material='cabinet_panel',
    )
    k.add_geom(
        visual_only, name=f'upper_pull_{ux:.2f}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[ux + 0.11, up_y - 0.206, 1.66], size=[0.006, 0.055],
        material='brushed_brass',
    )

  # --- 4. Stainless-Steel French-Door Refrigerator (back left) ---
  fx = -1.78
  fy = wall_y - 0.36
  k.add_geom(
      visual_only, name='fridge_body', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[fx, fy, 1.00], size=[0.46, 0.34, 1.00], material='stainless',
  )
  # Center door seam & freezer seam
  k.add_geom(
      visual_only, name='fridge_vseam', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[fx, fy - 0.344, 1.32], size=[0.006, 0.004, 0.66], material='joint_dark',
  )
  k.add_geom(
      visual_only, name='fridge_hseam', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[fx, fy - 0.344, 0.64], size=[0.455, 0.004, 0.007], material='joint_dark',
  )
  # Vertical stainless handles + freezer bar
  for sx in (-0.05, 0.05):
    k.add_geom(
        visual_only, name=f'fridge_handle_{sx:.2f}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[fx + sx, fy - 0.375, 1.24], size=[0.011, 0.26], material='tin_metal',
    )
  k.add_geom(
      visual_only, name='freezer_handle', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[fx, fy - 0.375, 0.54],
      euler=[0.0, math.pi / 2.0, 0.0], size=[0.011, 0.26], material='tin_metal',
  )

  # --- 5. Built-in Range / Oven + Burners + Chimney Range Hood (center rear) ---
  k.add_geom(
      visual_only, name='oven_front', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, rear_fy - 0.01, 0.44], size=[0.36, 0.015, 0.36], material='stainless',
  )
  k.add_geom(
      visual_only, name='oven_glass', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, rear_fy - 0.028, 0.41], size=[0.27, 0.005, 0.22], material='oven_glass',
  )
  k.add_geom(
      visual_only, name='oven_handle', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, rear_fy - 0.052, 0.68],
      euler=[0.0, math.pi / 2.0, 0.0], size=[0.011, 0.28], material='tin_metal',
  )
  # Cooktop & 4 burner grates
  k.add_geom(
      visual_only, name='cooktop_plate', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, back_cy - 0.01, rear_z + 0.005], size=[0.37, 0.27, 0.005],
      material='oven_glass',
  )
  for bx in (-0.17, 0.17):
    for by in (back_cy - 0.11, back_cy + 0.10):
      k.add_geom(
          visual_only, name=f'burner_{bx:.2f}_{by:.2f}',
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[bx, by, rear_z + 0.014], size=[0.075, 0.006], material='joint_dark',
      )
  # Stainless steel chimney range hood
  k.add_geom(
      visual_only, name='hood_canopy', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, wall_y - 0.26, 1.59], size=[0.38, 0.25, 0.055], material='stainless',
  )
  k.add_geom(
      visual_only, name='hood_flue', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.0, wall_y - 0.14, 2.14], size=[0.14, 0.13, 0.50], material='stainless',
  )

  # --- 6. Rear Sink & Gooseneck Faucet (right side of rear counter) ---
  sx = 1.32
  k.add_geom(
      visual_only, name='sink_basin', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[sx, back_cy - 0.01, rear_z + 0.003], size=[0.30, 0.19, 0.003],
      material='joint_dark',
  )
  k.add_geom(
      visual_only, name='sink_rim', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[sx, back_cy - 0.01, rear_z + 0.002], size=[0.32, 0.21, 0.002],
      material='stainless',
  )
  k.add_geom(
      visual_only, name='faucet_stem', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[sx, back_cy + 0.21, rear_z + 0.13], size=[0.012, 0.13], material='tin_metal',
  )
  k.add_geom(
      visual_only, name='faucet_arch', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=[sx, back_cy + 0.21, rear_z + 0.26, sx, back_cy + 0.07, rear_z + 0.25],
      size=[0.011], material='tin_metal',
  )
  k.add_geom(
      visual_only, name='faucet_spout', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[sx, back_cy + 0.07, rear_z + 0.21], size=[0.010, 0.038], material='tin_metal',
  )

  # --- 7. Rear Counter Appliances (Espresso Machine + Kettle + Oak Shelf) ---
  # Decorative espresso machine body (cups/kettle/pot/jars are real graspable objects!)
  ex, ey = -0.82, back_cy + 0.08
  k.add_geom(
      visual_only, name='espresso_body', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[ex, ey, rear_z + 0.14], size=[0.11, 0.12, 0.14], material='joint_dark',
  )
  k.add_geom(
      visual_only, name='espresso_front', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[ex, ey - 0.124, rear_z + 0.14], size=[0.095, 0.006, 0.12], material='stainless',
  )
  # Oak open shelf accent on backsplash (graspable spice jars sit below on counter)
  k.add_geom(
      visual_only, name='rear_oak_shelf', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[-0.82, wall_y - 0.09, rear_z + 0.38], size=[0.36, 0.075, 0.013],
      material='oak_wood',
  )

  # --- 8. Left Wall Daylight Window & Right Wall Framed Art Print ---
  wx = -room_half_x + 0.06
  k.add_geom(
      visual_only, name='window_sky', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[wx, 0.20, 1.56], size=[0.01, 0.68, 0.56], material='window_sky',
  )
  for tag, pos, size in (
      ('top', [wx + 0.015, 0.20, 2.13], [0.025, 0.72, 0.03]),
      ('bot', [wx + 0.030, 0.20, 0.99], [0.045, 0.74, 0.03]),
      ('l', [wx + 0.015, -0.49, 1.56], [0.025, 0.03, 0.58]),
      ('r', [wx + 0.015, 0.89, 1.56], [0.025, 0.03, 0.58]),
      ('mv', [wx + 0.015, 0.20, 1.56], [0.018, 0.016, 0.56]),
      ('mh', [wx + 0.015, 0.20, 1.56], [0.018, 0.68, 0.016]),
  ):
    k.add_geom(
        visual_only, name=f'win_{tag}', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=pos, size=size, material='trim_white',
    )

  # Framed minimalist art print on right wall
  ax = room_half_x - 0.06
  k.add_geom(
      visual_only, name='art_frame', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[ax, 0.35, 1.58], size=[0.016, 0.36, 0.44], material='oak_wood',
  )
  k.add_geom(
      visual_only, name='art_canvas', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[ax - 0.012, 0.35, 1.58], size=[0.008, 0.31, 0.39], material='art_canvas',
  )
  k.add_geom(
      visual_only, name='art_shape1', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[ax - 0.018, 0.28, 1.66],
      euler=[0.0, math.pi / 2.0, 0.0], size=[0.13, 0.004], material='art_accent',
  )
  k.add_geom(
      visual_only, name='art_shape2', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[ax - 0.018, 0.43, 1.44], size=[0.004, 0.14, 0.16], material='art_sage',
  )

  # --- 9. Two Modern Pendant Lights Suspended Above the Island ---
  for idx, lx in enumerate((-0.36, 0.38)):
    k.add_geom(
        visual_only, name=f'pendant_cord_{idx}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[lx, 0.0, 2.38], size=[0.006, 0.27], material='joint_dark',
    )
    k.add_geom(
        visual_only, name=f'pendant_cap_{idx}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[lx, 0.0, 2.13], size=[0.032, 0.028], material='brushed_brass',
    )
    k.add_geom(
        visual_only, name=f'pendant_shade_{idx}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[lx, 0.0, 2.07], size=[0.125, 0.038], material='joint_dark',
    )
    k.add_geom(
        visual_only, name=f'pendant_bulb_{idx}', type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[lx, 0.0, 2.02], size=[0.042], material='lamp_glow',
    )


def _build_kitchen_items(
    spec: mujoco.MjSpec,
    world: mujoco.MjsBody,
    visual_only: mujoco.MjsDefault,
) -> None:
  """Adds real graspable physics objects across the entire rear kitchen counter."""
  for name, shape, rad, h, rgb, density, kx, ky, kz in KITCHEN_ITEMS:
    mat_name = f'mat_{name}'
    spec.add_material(
        name=mat_name,
        rgba=[*rgb, 1.0],
        specular=0.45 if shape in ('pot', 'kettle', 'soap') else 0.18,
        shininess=0.55 if shape in ('pot', 'kettle', 'soap') else 0.25,
    )
    half_h = h * 0.5
    body = world.add_body(name=name, pos=[kx, ky, kz + half_h])
    body.add_freejoint(name=f'{name}_free')

    if shape == 'box':
      body.add_geom(
          name=f'{name}_col', type=mujoco.mjtGeom.mjGEOM_BOX,
          size=[rad, rad, half_h], material=mat_name, density=density,
          condim=4, friction=[1.6, 0.05, 0.001], solref=[0.004, 1.0],
      )
      body.add_geom(
          visual_only, name=f'{name}_band', type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[0, 0, half_h * 0.15], size=[rad + 0.0009, rad + 0.0009, half_h * 0.30],
          material='accent_blue',
      )
      body.add_geom(
          visual_only, name=f'{name}_cap', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, half_h + 0.005], size=[0.011, 0.005], material='accent_blue',
      )
    elif shape == 'sponge':
      body.add_geom(
          name=f'{name}_col', type=mujoco.mjtGeom.mjGEOM_BOX,
          size=[rad * 1.25, rad, half_h], material=mat_name, density=density,
          condim=4, friction=[1.9, 0.06, 0.001], solref=[0.004, 1.0],
      )
      body.add_geom(
          visual_only, name=f'{name}_scrub', type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[0, 0, half_h - 0.004], size=[rad * 1.25 + 0.0005, rad + 0.0005, 0.0045],
          material='herb_green',
      )
    elif shape == 'pot':
      body.add_geom(
          name=f'{name}_col', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          size=[rad, half_h], material=mat_name, density=density,
          condim=4, friction=[1.7, 0.05, 0.001], solref=[0.004, 1.0],
      )
      body.add_geom(
          visual_only, name=f'{name}_lid', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, half_h - 0.004], size=[rad + 0.002, 0.005], material='stainless',
      )
      body.add_geom(
          visual_only, name=f'{name}_knob', type=mujoco.mjtGeom.mjGEOM_SPHERE,
          pos=[0, 0, half_h + 0.008], size=[0.009], material='brushed_brass',
      )
    elif shape == 'kettle':
      body.add_geom(
          name=f'{name}_col', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          size=[rad, half_h], material=mat_name, density=density,
          condim=4, friction=[1.7, 0.05, 0.001], solref=[0.004, 1.0],
      )
      body.add_geom(
          visual_only, name=f'{name}_lid', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, half_h - 0.005], size=[rad * 0.85, 0.006], material='joint_dark',
      )
      body.add_geom(
          visual_only, name=f'{name}_handle', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
          fromto=[rad + 0.014, 0, half_h * 0.55, rad + 0.014, 0, -half_h * 0.40],
          size=[0.005], material='joint_dark',
      )
    elif shape == 'soap':
      body.add_geom(
          name=f'{name}_col', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          size=[rad, half_h], material=mat_name, density=density,
          condim=4, friction=[1.7, 0.05, 0.001], solref=[0.004, 1.0],
      )
      body.add_geom(
          visual_only, name=f'{name}_neck', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, half_h + 0.008], size=[0.009, 0.008], material='trim_white',
      )
      body.add_geom(
          visual_only, name=f'{name}_pump', type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[0.008, 0, half_h + 0.018], size=[0.016, 0.006, 0.004], material='trim_white',
      )
    elif shape == 'mug':
      body.add_geom(
          name=f'{name}_col', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          size=[rad, half_h], material=mat_name, density=density,
          condim=4, friction=[1.7, 0.05, 0.001], solref=[0.004, 1.0],
      )
      body.add_geom(
          visual_only, name=f'{name}_coffee', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, half_h - 0.0004], size=[rad * 0.78, 0.001], material='espresso',
      )
      body.add_geom(
          visual_only, name=f'{name}_handle', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
          fromto=[rad + 0.012, 0, half_h * 0.35, rad + 0.012, 0, -half_h * 0.35],
          size=[0.0042], material=mat_name,
      )
    else:  # 'jar'
      body.add_geom(
          name=f'{name}_col', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          size=[rad, half_h], material=mat_name, density=density,
          condim=4, friction=[1.7, 0.05, 0.001], solref=[0.004, 1.0],
      )
      body.add_geom(
          visual_only, name=f'{name}_lid', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, half_h - 0.0052], size=[rad + 0.0012, 0.006], material='brushed_brass',
      )
      body.add_geom(
          visual_only, name=f'{name}_label', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          size=[rad + 0.0009, half_h * 0.34], material='cream_label',
      )
