"""Simulation-side Studio plugin for the cluttered pick-and-place project.

Demonstrates the abstract's exact scientific comparison live:
- Open-loop baseline: executes speech -> grounding -> grasp -> place once
  with zero post-grasp check (an injected wrong-object error propagates straight
  through to a failed episode).
- Verified closed-loop mode: estimates perception confidence from clutter &
  occlusion, asks clarifying questions / re-observes when unsure, checks
  gripper state + held identity post-grasp, and catches wrong-object picks!
"""

import math
import os
import warnings

import commands
import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np
import scene_builder

SCENE_XML = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'scene.xml'
)


def _min_jerk(u: float) -> float:
  u = max(0.0, min(1.0, u))
  return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _wrap_angle(angle: float) -> float:
  return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _mat_to_yaw(xmat: np.ndarray) -> float:
  return math.atan2(float(xmat[3]), float(xmat[0]))


class SimPlugin(plugin.SimPlugin):
  """Paired cluttered pick-and-place simulator with open-loop vs verified modes."""

  # Structural scene config (rebuild MjSpec on change)
  episode_id: int = 0
  clutter_level: str = 'L2'
  lighting: str = 'studio'
  surface: str = 'marble'

  # Live controller / evaluation config
  speed: float = 1.0
  verified_mode: bool = True
  inject_wrong_object: bool = False
  confidence_threshold: float = 0.65
  auto_loop: bool = False
  running: bool = True

  # Scene/layout state
  layout: scene_builder.EpisodeLayout | None = None
  spec: mujoco.MjSpec | None = None
  reset_requested: bool = False

  # Episode state machine
  phase: str = 'home'
  phase_elapsed: float = 0.0
  phase_duration: float = 1.0
  admire_wait: float = 0.0
  picked_body_name: str = ''
  intended_body_name: str = ''
  grounding_confidence: float = 1.0
  grasp_ok: bool | None = None
  wrong_object_grasp: bool = False
  clarifications_asked: int = 0
  reobservations: int = 0
  episode_success: bool | None = None
  episode_recorded: bool = False
  retry_after_verify: bool = False
  manual_pick: bool = False
  status_note: str = ''
  custom_command_text: str = ''
  custom_relation: str = ''
  error_msg: str = ''
  telemetry_accum: float = 0.0

  # Session metrics tally
  total_episodes: int = 0
  total_successes: int = 0
  total_wrong_grasps: int = 0
  total_failures_detected: int = 0
  total_false_alarms: int = 0
  total_clarifications: int = 0

  # Trajectory interpolation state
  start_arm_q: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
  target_arm_q: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
  start_half_gap: float = 0.048
  target_half_gap: float = 0.048
  pick_xy: tuple[float, float] = (0.0, 0.0)
  pick_z: float = scene_builder.TABLE_Z + 0.036
  pick_yaw: float = 0.0
  place_xy: tuple[float, float] = (0.0, 0.0)
  place_z: float = scene_builder.TABLE_Z + 0.036

  # Cached MuJoCo IDs
  base_qpos_idx: tuple[int, ...] = ()
  base_act_ids: tuple[int, ...] = ()
  arm_qpos_idx: tuple[int, ...] = ()
  arm_act_ids: tuple[int, ...] = ()
  finger_qpos_idx: tuple[int, int] = (0, 0)
  finger_act_ids: tuple[int, int] = (0, 0)
  target_body_id: int = -1
  dest_body_id: int = -1
  picked_body_id: int = -1

  # Mobile base navigation state
  base_waypoints: tuple[tuple[float, float, float], ...] = ()
  base_wp_idx: int = 0
  start_base_pose: tuple[float, float, float] = scene_builder.MOBILE_HOME_POSE
  target_base_pose: tuple[float, float, float] = scene_builder.MOBILE_HOME_POSE
  start_torso_z: float = 0.0
  target_torso_z: float = 0.0
  next_phase_after_drive: str = ''

  def build_spec(self) -> mujoco.MjSpec:
    self.layout = scene_builder.sample_paired_episode(
        episode_id=self.episode_id,
        clutter_level=self.clutter_level,
        lighting=self.lighting,
        surface=self.surface,
    )
    return scene_builder.build_episode_spec(self.layout)

  def _estimate_confidence(self) -> float:
    """Synthetic perception confidence proxy (replaced by Talina's Florence-2 score)."""
    if self.layout is None:
      return 1.0
    conf = 0.94
    conf -= 0.06 * len(self.layout.distractors)
    conf -= 0.14 * self.layout.n_similar
    conf -= 0.18 * len(self.layout.occluders)
    if self.inject_wrong_object:
      conf -= 0.20
    return max(0.15, min(0.99, conf))

  def _cache_ids(self, model: mujoco.MjModel) -> None:
    self.base_qpos_idx = tuple(
        int(model.joint(n).qposadr[0]) for n in scene_builder.BASE_JOINTS
    )
    self.base_act_ids = tuple(
        int(model.actuator(n).id) for n in scene_builder.BASE_ACTUATORS
    )
    self.arm_qpos_idx = tuple(
        int(model.joint(n).qposadr[0]) for n in scene_builder.ARM_JOINTS
    )
    self.arm_act_ids = tuple(
        int(model.actuator(n).id) for n in scene_builder.ARM_ACTUATORS
    )
    self.finger_qpos_idx = (
        int(model.joint('j_finger_l').qposadr[0]),
        int(model.joint('j_finger_r').qposadr[0]),
    )
    self.finger_act_ids = (
        int(model.actuator('act_finger_l').id),
        int(model.actuator('act_finger_r').id),
    )
    if self.layout is not None:
      self.target_body_id = mujoco.mj_name2id(
          model, mujoco.mjtObj.mjOBJ_BODY, self.layout.target_id
      )
      self.dest_body_id = mujoco.mj_name2id(
          model, mujoco.mjtObj.mjOBJ_BODY, self.layout.dest_id
      )

  def _choose_pick_body(self, model: mujoco.MjModel) -> tuple[str, int]:
    """Selects target or (when fault injection is active) a distractor."""
    assert self.layout is not None
    if (
        self.inject_wrong_object
        and not self.retry_after_verify
        and self.layout.distractors
    ):
      # Prefer a similar-looking distractor (most realistic grounding error!)
      for i, (oid, _, _, _) in enumerate(self.layout.distractors):
        if oid in scene_builder.SIMILAR_DISTRACTORS:
          bname = f'dist_{i}_{oid}'
          bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
          if bid >= 0:
            return (bname, int(bid))
      bname = f'dist_0_{self.layout.distractors[0][0]}'
      bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
      if bid >= 0:
        return (bname, int(bid))
    return (self.layout.target_id, int(self.target_body_id))

  def _reset_episode(
      self, model: mujoco.MjModel, data: mujoco.MjData
  ) -> None:
    self.admire_wait = 0.0
    self.grasp_ok = None
    self.wrong_object_grasp = False
    self.clarifications_asked = 0
    self.reobservations = 0
    self.episode_success = None
    self.episode_recorded = False
    self.retry_after_verify = False
    self.manual_pick = False
    self.status_note = ''
    self.custom_command_text = ''
    self.custom_relation = ''
    self.error_msg = ''
    self.grounding_confidence = self._estimate_confidence()
    cur_q = tuple(float(data.qpos[idx]) for idx in self.arm_qpos_idx)
    cur_gap = float(data.qpos[self.finger_qpos_idx[0]])
    self.start_arm_q = cur_q
    self.target_arm_q = cur_q
    self.start_half_gap = cur_gap
    self.target_half_gap = cur_gap

    # Compute collision-free place spot neatly "next to" destination bowl/plate
    assert self.layout is not None
    tgt_spec = scene_builder.OBJECT_SPECS[self.layout.target_id]
    px, py, pz, _, _ = self._resolve_drop_spot(
        'island_bowl', tgt_spec[1], tgt_spec[2],
        model=model, data=data, exclude_body=self.layout.target_id,
    )
    self.place_xy = (px, py)
    self.place_z = pz

    self.intended_body_name, self.picked_body_id = self._choose_pick_body(model)
    self.picked_body_name = self.intended_body_name
    self._enter_phase('home', data)

  def _set_move(
      self,
      data: mujoco.MjData,
      target_q: tuple[float, float, float, float, float],
      target_half_gap: float,
      base_dur: float,
  ) -> None:
    self.start_arm_q = tuple(float(data.ctrl[aid]) for aid in self.arm_act_ids)
    self.target_arm_q = target_q
    self.start_half_gap = float(data.ctrl[self.finger_act_ids[0]])
    self.target_half_gap = max(
        scene_builder.MIN_HALF_GAP,
        min(scene_builder.MAX_HALF_GAP, target_half_gap),
    )
    self.phase_elapsed = 0.0
    self.phase_duration = max(0.08, base_dur / max(0.25, self.speed))

  def _object_spec_for_body(self, bname: str) -> tuple:
    if bname in scene_builder.KITCHEN_ITEM_MAP:
      _, shape, rad, h, rgb, density, _, _, surf_z = scene_builder.KITCHEN_ITEM_MAP[bname]
      return (shape, rad, h, rgb, density, surf_z)
    if bname in scene_builder.OBJECT_SPECS:
      return (*scene_builder.OBJECT_SPECS[bname], scene_builder.TABLE_Z)
    for oid in scene_builder.OBJECT_SPECS:
      if bname.endswith(oid):
        return (*scene_builder.OBJECT_SPECS[oid], scene_builder.TABLE_Z)
    return (*scene_builder.OBJECT_SPECS['red_mug'], scene_builder.TABLE_Z)

  def _desired_torso_for_z(self, surface_z: float) -> float:
    return max(
        scene_builder.TORSO_Z_RANGE[0],
        min(scene_builder.TORSO_Z_RANGE[1], surface_z - scene_builder.TABLE_Z),
    )

  def _current_torso_z(self, data: mujoco.MjData) -> float:
    if len(self.base_qpos_idx) < 4:
      return 0.0
    return float(data.qpos[self.base_qpos_idx[3]])

  def _target_torso_ctrl(self, data: mujoco.MjData) -> float:
    if len(self.base_act_ids) < 4:
      return 0.0
    return float(data.ctrl[self.base_act_ids[3]])

  def _obstacle_footprints(
      self,
      model: mujoco.MjModel | None,
      data: mujoco.MjData | None,
      exclude_body: str = '',
  ) -> list[tuple[float, float, float, float]]:
    """Returns live (x, y, radius, z_center) footprints of all non-excluded items."""
    obs: list[tuple[float, float, float, float]] = []
    if model is None or data is None or self.layout is None:
      return obs
    # Destination container on the island (bowl / plate)
    dest_rad = scene_builder.DEST_SPECS[self.layout.dest_id][1]
    obs.append((self.layout.dest_xy[0], self.layout.dest_xy[1], dest_rad, scene_builder.TABLE_Z))
    # Out-of-reach decorative island props
    obs.append((-0.57, 0.33, 0.065, scene_builder.TABLE_Z))  # herb pot
    obs.append((-0.56, -0.32, 0.11, scene_builder.TABLE_Z))  # folded towel
    # Static rear-counter fixtures (espresso housing, sink basin)
    obs.append((-0.82, 1.40, 0.15, scene_builder.REAR_Z))    # espresso body
    obs.append((1.32, 1.31, 0.32, scene_builder.REAR_Z))     # sink basin
    # All movable items across island + occluders + rear kitchen
    candidates = list(self._available_body_names())
    for occ_name, _, _, _, _, _ in self.layout.occluders:
      candidates.append(occ_name)
    for bname in candidates:
      if bname == exclude_body:
        continue
      bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
      if bid < 0:
        continue
      if bname.startswith('occluder'):
        rad = 0.042
      else:
        rad = self._object_spec_for_body(bname)[1]
      pos = data.xpos[bid]
      obs.append((float(pos[0]), float(pos[1]), rad, float(pos[2])))
    return obs

  def _is_spot_clear(
      self,
      x: float,
      y: float,
      surf_z: float,
      item_rad: float,
      obstacles: list[tuple[float, float, float, float]],
      clearance: float = 0.032,
  ) -> bool:
    for ox, oy, orad, oz in obstacles:
      # Only compare objects resting on the same counter surface (within 0.10 m)
      if abs(oz - surf_z) > 0.12:
        continue
      if math.hypot(x - ox, y - oy) < (item_rad + orad + clearance):
        return False
    return True

  def _resolve_drop_spot(
      self,
      drop_zone: str,
      item_rad: float,
      item_h: float,
      model: mujoco.MjModel | None = None,
      data: mujoco.MjData | None = None,
      exclude_body: str = '',
  ) -> tuple[float, float, float, float, bool]:
    """Returns (place_x, place_y, place_z_center, surface_z, was_shifted).

    Strictly prevents placing an object on top of any existing object unless
    the user explicitly requested stacking via spoken command.
    """
    assert self.layout is not None
    obstacles = self._obstacle_footprints(model, data, exclude_body=exclude_body)

    if drop_zone in scene_builder.DROP_ZONES and drop_zone != 'island_bowl':
      gx, gy, surf_z = scene_builder.DROP_ZONES[drop_zone]
      if not obstacles or self._is_spot_clear(gx, gy, surf_z, item_rad, obstacles):
        return (gx, gy, surf_z + item_h * 0.5, surf_z, False)
      # Search clear spots along the rear countertop near the requested zone
      best = None
      best_d = 1e9
      for dx_off in np.linspace(-0.75, 0.75, 31):
        for cy in (1.16, 1.24, 1.32, 1.39):
          cx = gx + float(dx_off)
          if not (-1.14 <= cx <= 2.30):
            continue
          # Avoid sink basin cutout x in [0.99, 1.65]
          if 0.99 <= cx <= 1.65:
            continue
          if self._is_spot_clear(cx, cy, surf_z, item_rad, obstacles):
            d = math.hypot(cx - gx, cy - gy)
            if d < best_d:
              best_d = d
              best = (cx, cy)
      if best is not None:
        return (best[0], best[1], surf_z + item_h * 0.5, surf_z, True)
      return (gx, gy, surf_z + item_h * 0.5, surf_z, False)

    # Island zone: prefer neatly beside the destination bowl/plate
    dx, dy = self.layout.dest_xy
    dest_rad = scene_builder.DEST_SPECS[self.layout.dest_id][1]
    surf_z = scene_builder.TABLE_Z
    pref_x = dx
    pref_y = dy + dest_rad + item_rad + 0.028
    if not obstacles or self._is_spot_clear(pref_x, pref_y, surf_z, item_rad, obstacles):
      return (pref_x, pref_y, surf_z + item_h * 0.5, surf_z, False)

    # Concentric ring search around the bowl, then full island scan
    for ring_pad in (0.032, 0.085, 0.145, 0.210):
      r = dest_rad + item_rad + ring_pad
      for k in range(20):
        ang = math.pi * 0.5 + (2.0 * math.pi * k) / 20.0
        cx = dx + math.cos(ang) * r
        cy = dy + math.sin(ang) * r
        if not (-0.48 <= cx <= 0.56 and -0.35 <= cy <= 0.35):
          continue
        if self._is_spot_clear(cx, cy, surf_z, item_rad, obstacles):
          return (cx, cy, surf_z + item_h * 0.5, surf_z, True)
    # Full tabletop grid fallback
    best = None
    best_d = 1e9
    for cx in np.linspace(-0.46, 0.56, 18):
      for cy in np.linspace(-0.34, 0.34, 14):
        if self._is_spot_clear(float(cx), float(cy), surf_z, item_rad, obstacles):
          d = math.hypot(float(cx) - dx, float(cy) - dy)
          if d < best_d:
            best_d = d
            best = (float(cx), float(cy))
    if best is not None:
      return (best[0], best[1], surf_z + item_h * 0.5, surf_z, True)
    return (pref_x, pref_y, surf_z + item_h * 0.5, surf_z, False)

  def _current_base_pose(self, data: mujoco.MjData) -> tuple[float, float, float]:
    if not self.base_qpos_idx:
      return scene_builder.MOBILE_HOME_POSE
    return (
        float(data.qpos[self.base_qpos_idx[0]]),
        float(data.qpos[self.base_qpos_idx[1]]),
        float(data.qpos[self.base_qpos_idx[2]]),
    )

  def _target_base_ctrl(self, data: mujoco.MjData) -> tuple[float, float, float]:
    if not self.base_act_ids:
      return scene_builder.MOBILE_HOME_POSE
    return (
        float(data.ctrl[self.base_act_ids[0]]),
        float(data.ctrl[self.base_act_ids[1]]),
        float(data.ctrl[self.base_act_ids[2]]),
    )

  def _command_drive(
      self,
      data: mujoco.MjData,
      goal_pose: tuple[float, float, float],
      next_phase: str = '',
  ) -> None:
    gx = max(scene_builder.BASE_X_RANGE[0], min(scene_builder.BASE_X_RANGE[1], goal_pose[0]))
    gy = max(scene_builder.BASE_Y_RANGE[0], min(scene_builder.BASE_Y_RANGE[1], goal_pose[1]))
    gyaw = _wrap_angle(goal_pose[2])
    cur_x, cur_y, cur_yaw = self._target_base_ctrl(data)
    pts = scene_builder.plan_mobile_path((cur_x, cur_y), (gx, gy))
    wps: list[tuple[float, float, float]] = []
    prev_yaw = cur_yaw
    for i, (wx, wy) in enumerate(pts):
      seg_yaw = gyaw if i == len(pts) - 1 else math.atan2(wy - cur_y, wx - cur_x)
      wps.append((wx, wy, _wrap_angle(seg_yaw)))
      cur_x, cur_y = wx, wy
      prev_yaw = seg_yaw
    del prev_yaw
    self.base_waypoints = tuple(wps)
    self.base_wp_idx = 0
    self.next_phase_after_drive = next_phase
    self.start_torso_z = self._target_torso_ctrl(data)
    self._start_drive_segment(data)

  def _start_drive_segment(self, data: mujoco.MjData) -> None:
    self.phase = 'drive'
    self.start_base_pose = self._target_base_ctrl(data)
    self.target_base_pose = self.base_waypoints[self.base_wp_idx]
    self.start_torso_z = self._target_torso_ctrl(data)
    dist = math.hypot(
        self.target_base_pose[0] - self.start_base_pose[0],
        self.target_base_pose[1] - self.start_base_pose[1],
    )
    ang = abs(_wrap_angle(self.target_base_pose[2] - self.start_base_pose[2]))
    carrying = self.next_phase_after_drive == 'transit'
    dist_speed = 0.60 if carrying else 0.90
    ang_speed = 1.10 if carrying else 1.80
    base_dur = max(0.35, max(dist / dist_speed, ang / ang_speed))
    self.phase_elapsed = 0.0
    self.phase_duration = max(0.10, base_dur / max(0.25, self.speed))
    # Tuck arm slightly during driving for clean clearance (keep gripper clamped when carrying!)
    q_home = (0.0, -0.35, 1.55, 1.94, 0.0)
    self.start_arm_q = tuple(float(data.ctrl[aid]) for aid in self.arm_act_ids)
    self.target_arm_q = q_home
    self.start_half_gap = float(data.ctrl[self.finger_act_ids[0]])
    if carrying:
      ospec = self._object_spec_for_body(self.picked_body_name)
      self.target_half_gap = max(scene_builder.MIN_HALF_GAP, ospec[1] - 0.006)
    else:
      self.target_half_gap = self.start_half_gap

  def _enter_phase(self, phase: str, data: mujoco.MjData) -> None:
    self.phase = phase
    bp = self._target_base_ctrl(data)
    tz = self._target_torso_ctrl(data)
    if phase == 'home':
      q = scene_builder.solve_top_down_ik(*scene_builder.HOME_POS, 0.0, bp, tz)
      if q is None:
        q = (0.0, -0.35, 1.55, 1.94, 0.0)
      self._set_move(data, q, 0.048, 0.70)
      return

    if phase == 'clarify':
      self.clarifications_asked += 1
      self.reobservations += 1
      self.status_note = (
          f'Low confidence ({self.grounding_confidence:.2f}) — re-observing & asking user'
      )
      q = scene_builder.solve_top_down_ik(*scene_builder.HOME_POS, 0.0, bp, tz)
      if q is None:
        q = (0.0, -0.35, 1.55, 1.94, 0.0)
      self._set_move(data, q, 0.048, 0.90)
      return

    if phase == 'done':
      self.admire_wait = 0.0
      q = (0.0, -0.35, 1.55, 1.94, 0.0)
      self._set_move(data, q, 0.048, 0.80)
      return

    ospec = self._object_spec_for_body(self.picked_body_name)
    rad, h, pick_surf_z = ospec[1], ospec[2], ospec[5]
    open_gap = min(scene_builder.MAX_HALF_GAP, rad + 0.020)
    close_gap = max(scene_builder.MIN_HALF_GAP, rad - 0.004)
    hover_z = pick_surf_z + h + 0.14
    place_surf_z = self.place_z - h * 0.5
    place_hover_z = place_surf_z + h + 0.14

    if phase == 'pre_pick':
      pos = data.xpos[self.picked_body_id]
      self.pick_xy = (float(pos[0]), float(pos[1]))
      self.pick_z = max(pick_surf_z + h * 0.5, float(pos[2]))
      raw_yaw = _mat_to_yaw(data.xmat[self.picked_body_id])
      self.pick_yaw = _wrap_angle(raw_yaw) if ospec[0] in ('mug', 'kettle') else 0.0
      need_torso = self._desired_torso_for_z(pick_surf_z)
      q = scene_builder.solve_top_down_ik(
          self.pick_xy[0], self.pick_xy[1], hover_z, self.pick_yaw, bp, need_torso
      )
      if q is None or abs(tz - need_torso) > 0.04:
        goal_bp = scene_builder.closest_island_pose(self.pick_xy[0], self.pick_xy[1])
        self.target_torso_z = need_torso
        self.status_note = f'Driving to {self.picked_body_name}...'
        self._command_drive(data, goal_bp, next_phase='pre_pick')
        return
      self._set_move(data, q, open_gap, 0.85)
    elif phase == 'descend_pick':
      q = scene_builder.solve_top_down_ik(
          self.pick_xy[0], self.pick_xy[1], self.pick_z, self.pick_yaw, bp, tz
      )
      if q is None:
        self.error_msg = 'Pick IK unreachable'
        return
      self._set_move(data, q, open_gap, 0.55)
    elif phase == 'grasp':
      self._set_move(data, self.target_arm_q, close_gap, 0.38)
    elif phase == 'lift_check':
      q = scene_builder.solve_top_down_ik(
          self.pick_xy[0], self.pick_xy[1], hover_z, self.pick_yaw, bp, tz
      )
      if q is None:
        self.error_msg = 'Lift IK unreachable'
        return
      self._set_move(data, q, close_gap, 0.55)
    elif phase == 'return_wrong':
      q = scene_builder.solve_top_down_ik(
          self.pick_xy[0], self.pick_xy[1], self.pick_z + 0.004, self.pick_yaw, bp, tz
      )
      if q is not None:
        self._set_move(data, q, close_gap, 0.50)
    elif phase == 'release_wrong':
      self._set_move(data, self.target_arm_q, open_gap, 0.35)
    elif phase == 'transit':
      need_torso = self._desired_torso_for_z(place_surf_z)
      q = scene_builder.solve_top_down_ik(
          self.place_xy[0], self.place_xy[1], place_hover_z, 0.0, bp, need_torso
      )
      if q is None or abs(tz - need_torso) > 0.04:
        goal_bp = scene_builder.closest_island_pose(self.place_xy[0], self.place_xy[1])
        self.target_torso_z = need_torso
        self.status_note = 'Driving with item to drop-off zone...'
        self._command_drive(data, goal_bp, next_phase='transit')
        return
      self._set_move(data, q, close_gap, 0.90)
    elif phase == 'descend_place':
      q = scene_builder.solve_top_down_ik(
          self.place_xy[0], self.place_xy[1], self.place_z + 0.004, 0.0, bp, tz
      )
      if q is None:
        self.error_msg = 'Place IK unreachable'
        return
      self._set_move(data, q, close_gap, 0.60)
    elif phase == 'release':
      self._set_move(data, self.target_arm_q, open_gap, 0.35)
    elif phase == 'retreat':
      q = scene_builder.solve_top_down_ik(
          self.place_xy[0], self.place_xy[1], place_hover_z, 0.0, bp, tz
      )
      if q is not None:
        self._set_move(data, q, open_gap, 0.45)

  def _evaluate_episode_end(self, data: mujoco.MjData) -> None:
    if self.episode_recorded or self.target_body_id < 0:
      return
    tpos = data.xpos[self.target_body_id]
    xy_err = math.hypot(
        float(tpos[0]) - self.place_xy[0], float(tpos[1]) - self.place_xy[1]
    )
    self.episode_success = xy_err < 0.065
    self.episode_recorded = True
    self.total_episodes += 1
    if self.episode_success:
      self.total_successes += 1
    if self.wrong_object_grasp:
      self.total_wrong_grasps += 1
    if self.verified_mode and self.retry_after_verify:
      self.total_failures_detected += 1
    if self.episode_success:
      self.status_note = 'Task succeeded — target placed next to destination'
    elif self.wrong_object_grasp:
      self.status_note = 'Failed — wrong object placed (open-loop error propagation)'
    else:
      self.status_note = 'Failed — target not at destination'

  def _advance_phase(
      self, model: mujoco.MjModel, data: mujoco.MjData
  ) -> None:
    if self.phase == 'drive':
      self.base_wp_idx += 1
      if self.base_wp_idx < len(self.base_waypoints):
        self._start_drive_segment(data)
      elif self.next_phase_after_drive:
        nxt = self.next_phase_after_drive
        self.next_phase_after_drive = ''
        self._enter_phase(nxt, data)
      else:
        self.status_note = 'Arrived at kitchen location'
        self.phase = 'idle'
    elif self.phase == 'home':
      if (
          self.verified_mode
          and self.grounding_confidence < self.confidence_threshold
          and self.clarifications_asked == 0
      ):
        self._enter_phase('clarify', data)
      else:
        self._enter_phase('pre_pick', data)
    elif self.phase == 'clarify':
      self._enter_phase('pre_pick', data)
    elif self.phase == 'pre_pick':
      self._enter_phase('descend_pick', data)
    elif self.phase == 'descend_pick':
      self._enter_phase('grasp', data)
    elif self.phase == 'grasp':
      self._enter_phase('lift_check', data)
    elif self.phase == 'lift_check':
      gap = float(data.qpos[self.finger_qpos_idx[0]]) * 2.0
      is_holding = 0.015 < gap < 0.095
      if self.manual_pick:
        self.wrong_object_grasp = False
        self.grasp_ok = is_holding
        self.status_note = (
            f'Picked {self.picked_body_name} — moving next to destination'
            if is_holding
            else f'Grasp missed {self.picked_body_name}'
        )
        self._enter_phase('transit', data)
        return
      is_wrong = self.picked_body_name != self.layout.target_id
      self.wrong_object_grasp = is_wrong
      self.grasp_ok = is_holding and (not is_wrong)
      if self.verified_mode and (is_wrong or not is_holding):
        self.status_note = (
            f'Verifier caught wrong object ({self.picked_body_name})! Putting back & retrying'
            if is_wrong
            else 'Verifier detected empty grasp! Retrying'
        )
        self.clarifications_asked += 1
        self._enter_phase('return_wrong', data)
      else:
        if not is_wrong:
          self.status_note = 'Verified grasp OK — placing next to destination'
        self._enter_phase('transit', data)
    elif self.phase == 'return_wrong':
      self._enter_phase('release_wrong', data)
    elif self.phase == 'release_wrong':
      self.retry_after_verify = True
      self.wrong_object_grasp = False
      self.picked_body_name = self.layout.target_id
      self.picked_body_id = int(self.target_body_id)
      self._enter_phase('pre_pick', data)
    elif self.phase == 'transit':
      self._enter_phase('descend_place', data)
    elif self.phase == 'descend_place':
      self._enter_phase('release', data)
    elif self.phase == 'release':
      self._enter_phase('retreat', data)
    elif self.phase == 'retreat':
      if not self.manual_pick:
        self._evaluate_episode_end(data)
      else:
        self.status_note = f'Finished placing {self.picked_body_name}'
        self.manual_pick = False
      self._enter_phase('done', data)
    elif self.phase == 'done' and self.auto_loop:
      self.admire_wait += model.opt.timestep
      if self.admire_wait >= 2.2:
        self.episode_id += 1
        self.reset_requested = True
        self.spec = self.build_spec()
        self.handle.set_model(self.spec)

  def _step_controller(
      self, model: mujoco.MjModel, data: mujoco.MjData
  ) -> None:
    if not self.running or not self.arm_act_ids or self.layout is None:
      return
    if self.phase == 'idle':
      return
    self.phase_elapsed += model.opt.timestep
    u = self.phase_elapsed / self.phase_duration
    s = _min_jerk(u)
    if self.phase == 'drive' and self.base_act_ids:
      sx, sy, syaw = self.start_base_pose
      tx, ty, tyaw = self.target_base_pose
      dyaw = _wrap_angle(tyaw - syaw)
      data.ctrl[self.base_act_ids[0]] = sx + s * (tx - sx)
      data.ctrl[self.base_act_ids[1]] = sy + s * (ty - sy)
      data.ctrl[self.base_act_ids[2]] = _wrap_angle(syaw + s * dyaw)
      if len(self.base_act_ids) >= 4:
        data.ctrl[self.base_act_ids[3]] = (
            self.start_torso_z + s * (self.target_torso_z - self.start_torso_z)
        )
    for k, aid in enumerate(self.arm_act_ids):
      data.ctrl[aid] = (
          self.start_arm_q[k]
          + s * (self.target_arm_q[k] - self.start_arm_q[k])
      )
    gap = self.start_half_gap + s * (self.target_half_gap - self.start_half_gap)
    data.ctrl[self.finger_act_ids[0]] = gap
    data.ctrl[self.finger_act_ids[1]] = gap
    if u >= 1.0:
      self._advance_phase(model, data)

  def _build_telemetry(self, data: mujoco.MjData) -> user_messages.Telemetry:
    if self.layout is None:
      return user_messages.Telemetry()
    return user_messages.Telemetry(
        sim_time=float(data.time),
        episode_id=self.layout.episode_id,
        clutter_level=self.layout.clutter_level,
        command_text=self.custom_command_text or self.layout.command.text,
        target_name=self.layout.command.target_phrase,
        dest_name=self.layout.command.dest_phrase,
        relation=self.custom_relation or self.layout.command.relation,
        n_distractors=len(self.layout.distractors),
        n_similar=self.layout.n_similar,
        n_occluders=len(self.layout.occluders),
        grounding_confidence=self.grounding_confidence,
        phase=self.phase,
        running=self.running,
        verified_mode=self.verified_mode,
        picked_object=self.picked_body_name,
        grasp_ok=self.grasp_ok,
        wrong_object_grasp=self.wrong_object_grasp,
        clarifications_asked=self.clarifications_asked,
        reobservations=self.reobservations,
        episode_success=self.episode_success,
        status_note=self.status_note,
        total_episodes=self.total_episodes,
        total_successes=self.total_successes,
        total_wrong_grasps=self.total_wrong_grasps,
        total_failures_detected=self.total_failures_detected,
        total_false_alarms=self.total_false_alarms,
        total_clarifications=self.total_clarifications,
        available_objects=self._available_body_names(),
        base_pose=self._current_base_pose(data),
        error_msg=self.error_msg,
    )

  def _available_body_names(self) -> tuple[str, ...]:
    if self.layout is None:
      return ()
    names = [self.layout.target_id]
    for i, (oid, _, _, _) in enumerate(self.layout.distractors):
      names.append(f'dist_{i}_{oid}')
    for kitem in scene_builder.KITCHEN_ITEMS:
      names.append(kitem[0])
    return tuple(names)

  # --- Studio handlers ---

  @messages.handler
  def on_load_model(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    self.spec = self.build_spec()
    self.handle.set_model(self.spec)
    return True

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    model, data = event.model, event.data
    if self.layout is None:
      self.layout = scene_builder.sample_paired_episode(
          episode_id=self.episode_id,
          clutter_level=self.clutter_level,
          lighting=self.lighting,
          surface=self.surface,
      )
    self._cache_ids(model)
    if self.reset_requested or (model.nkey > 0 and data.time == 0.0):
      self.reset_requested = False
      if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
      else:
        mujoco.mj_resetData(model, data)
      mujoco.mj_forward(model, data)
    self._reset_episode(model, data)
    self.handle.send_to_viewer(self._build_telemetry(data))

  @messages.handler
  def on_reset(self, event: messages.ResetEvent) -> None:
    del event
    model, data = self.handle.model, self.handle.data
    if model is None or data is None:
      return
    if model.nkey > 0:
      mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    self._reset_episode(model, data)
    self.handle.send_to_viewer(self._build_telemetry(data))

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      self.handle.reload()

  @messages.handler
  def on_scene_config(self, snapshot: user_messages.SceneConfig) -> None:
    self.episode_id = max(0, int(snapshot.episode_id))
    self.clutter_level = (
        snapshot.clutter_level
        if snapshot.clutter_level in scene_builder.CLUTTER_LEVELS
        else 'L2'
    )
    self.lighting = snapshot.lighting
    self.surface = snapshot.surface
    self.reset_requested = True
    self.spec = self.build_spec()
    self.handle.set_model(self.spec)

  @messages.handler
  def on_controller_config(
      self, snapshot: user_messages.ControllerConfig
  ) -> None:
    self.speed = max(0.3, min(2.5, float(snapshot.speed)))
    self.verified_mode = bool(snapshot.verified_mode)
    self.inject_wrong_object = bool(snapshot.inject_wrong_object)
    self.confidence_threshold = max(0.2, min(0.95, float(snapshot.confidence_threshold)))
    self.auto_loop = bool(snapshot.auto_loop)

  @messages.handler
  def on_command(self, event: user_messages.CommandEvent) -> None:
    model, data = self.handle.model, self.handle.data
    if event.action == 'start':
      self.running = True
    elif event.action == 'pause':
      self.running = False
    elif event.action == 'restart':
      if model is not None and data is not None:
        if model.nkey > 0:
          mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        self._reset_episode(model, data)
        self.running = True
    elif event.action == 'next_episode':
      self.episode_id += 1
      self.reset_requested = True
      self.running = True
      self.spec = self.build_spec()
      self.handle.set_model(self.spec)
    if data is not None:
      self.handle.send_to_viewer(self._build_telemetry(data))

  @messages.handler
  def on_pick_item(self, event: user_messages.PickItemEvent) -> None:
    model, data = self.handle.model, self.handle.data
    if model is None or data is None or self.layout is None:
      return
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, event.body_name)
    if bid < 0:
      self.error_msg = f'Unknown object: {event.body_name}'
      return
    self.manual_pick = True
    self.error_msg = ''
    self.picked_body_name = event.body_name
    self.picked_body_id = int(bid)
    self.grasp_ok = None
    self.wrong_object_grasp = False
    self.episode_success = None
    ospec = self._object_spec_for_body(event.body_name)
    px, py, pz, _, shifted = self._resolve_drop_spot(
        event.drop_zone, ospec[1], ospec[2],
        model=model, data=data, exclude_body=event.body_name,
    )
    self.place_xy = (px, py)
    self.place_z = pz
    zone_lbl = event.drop_zone.replace('_', ' ')
    self.status_note = (
        f'Picking {event.body_name} -> clear spot near {zone_lbl}'
        if shifted
        else f'Picking {event.body_name} -> {zone_lbl}'
    )
    self.running = True
    self._enter_phase('pre_pick', data)
    self.handle.send_to_viewer(self._build_telemetry(data))

  @messages.handler
  def on_run_command_text(self, event: user_messages.RunCommandTextEvent) -> None:
    model, data = self.handle.model, self.handle.data
    if model is None or data is None or self.layout is None:
      return
    avail = self._available_body_names()
    parsed = commands.parse_spoken_command(
        event.text, avail, default_dest_id=self.layout.dest_id
    )
    self.custom_command_text = event.text.strip()
    self.custom_relation = parsed.relation
    self.grounding_confidence = parsed.confidence
    self.error_msg = ''

    if parsed.target_body is None:
      self.running = False
      self.clarifications_asked += 1
      self.status_note = parsed.note
      self.handle.send_to_viewer(self._build_telemetry(data))
      return

    if parsed.ambiguous and self.verified_mode:
      self.running = False
      self.clarifications_asked += 1
      self.status_note = f'{parsed.note} — please specify color/object!'
      self.handle.send_to_viewer(self._build_telemetry(data))
      return

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, parsed.target_body)
    if bid < 0:
      self.error_msg = f'Body not found: {parsed.target_body}'
      return
    self.manual_pick = True
    self.picked_body_name = parsed.target_body
    self.picked_body_id = int(bid)
    self.grasp_ok = None
    self.wrong_object_grasp = False
    self.episode_success = None
    ospec = self._object_spec_for_body(parsed.target_body)
    dest_key = parsed.dest_id or 'island_bowl'
    shifted = False
    if parsed.relation == 'on_top':
      # Explicitly requested vertical stacking: find referenced base object
      base_match = None
      lower_txt = event.text.lower()
      for cand in avail:
        if cand == parsed.target_body:
          continue
        oid = cand.split('_', 2)[2] if cand.startswith('dist_') else cand
        phrase = commands.OBJECT_PHRASES.get(oid, (oid.replace('_', ' '), ''))[0]
        if phrase in lower_txt.split(' on ', 1)[-1] or oid.replace('_', ' ') in lower_txt.split(' on ', 1)[-1]:
          base_match = cand
          break
      if base_match is not None:
        base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_match)
        base_spec = self._object_spec_for_body(base_match)
        bpos = data.xpos[base_bid]
        self.place_xy = (float(bpos[0]), float(bpos[1]))
        self.place_z = float(bpos[2]) + base_spec[2] * 0.5 + ospec[2] * 0.5 + 0.004
        self.status_note = f'Stacking {parsed.target_body} on top of {base_match} (requested)'
      else:
        px, py, pz, _, shifted = self._resolve_drop_spot(
            dest_key, ospec[1], ospec[2],
            model=model, data=data, exclude_body=parsed.target_body,
        )
        self.place_xy, self.place_z = (px, py), pz
        self.status_note = parsed.note
    elif dest_key in scene_builder.DROP_ZONES and dest_key != 'island_bowl':
      px, py, pz, _, shifted = self._resolve_drop_spot(
          dest_key, ospec[1], ospec[2],
          model=model, data=data, exclude_body=parsed.target_body,
      )
      self.place_xy, self.place_z = (px, py), pz
      self.status_note = f'{parsed.note} (avoided occupied spot)' if shifted else parsed.note
    elif parsed.relation == 'in':
      dx, dy = self.layout.dest_xy
      self.place_xy = (dx, dy)
      self.place_z = scene_builder.TABLE_Z + scene_builder.DEST_SPECS[self.layout.dest_id][2] + ospec[2] * 0.5 + 0.008
      self.status_note = parsed.note
    else:
      px, py, pz, _, shifted = self._resolve_drop_spot(
          'island_bowl', ospec[1], ospec[2],
          model=model, data=data, exclude_body=parsed.target_body,
      )
      self.place_xy, self.place_z = (px, py), pz
      self.status_note = f'{parsed.note} (avoided occupied spot)' if shifted else parsed.note
    self.running = True
    self._enter_phase('pre_pick', data)
    self.handle.send_to_viewer(self._build_telemetry(data))

  @messages.handler
  def on_move_base(self, event: user_messages.MoveBaseEvent) -> None:
    data = self.handle.data
    if data is None or not self.base_act_ids:
      return
    if event.station and event.station in scene_builder.KITCHEN_STATIONS:
      goal = scene_builder.KITCHEN_STATIONS[event.station]
      self.status_note = f'Driving to {event.station.replace("_", " ")}'
    else:
      goal = (event.x, event.y, event.yaw)
      self.status_note = f'Driving to ({event.x:.2f}, {event.y:.2f})'
    self.running = True
    self.error_msg = ''
    self._command_drive(data, goal, next_phase='')
    self.handle.send_to_viewer(self._build_telemetry(data))

  @messages.handler
  def on_bake(self, event: user_messages.BakeEvent) -> None:
    del event
    if self.spec is None:
      return
    with open(SCENE_XML, 'w', encoding='utf-8') as f:
      f.write(self.spec.to_xml())
    warnings.warn(f'Baked current scene to {SCENE_XML}')
    self.handle.dispatch(messages.LoadModelEvent(path=SCENE_XML))

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    self._step_controller(event.model, event.data)

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    self.telemetry_accum += event.model.opt.timestep
    if self.telemetry_accum >= 0.05:
      self.telemetry_accum = 0.0
      self.handle.send_to_viewer(self._build_telemetry(event.data))
