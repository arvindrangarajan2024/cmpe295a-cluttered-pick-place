"""Viewer-side Dear ImGui control panel for CMPE-295A Cluttered Pick-and-Place."""

import os
import pathlib

import messages as user_messages
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins

imgui = app_plugins.imgui

WORKSPACE_DIR = pathlib.Path(os.path.abspath(__file__)).parent
LEVELS = ('L0', 'L1', 'L2', 'L3')
LEVEL_LABELS = (
    'L0 — Clean',
    'L1 — Light Clutter',
    'L2 — Moderate + Occluder',
    'L3 — Heavy + Similar + Occluder',
)
LIGHTINGS = ('studio', 'warm_dim', 'cool_bright', 'side_shadow')
SURFACES = ('marble', 'wood', 'slate', 'linen')

PHASE_LABELS = {
    'home': 'Observing scene',
    'idle': 'Ready (parked)',
    'drive': 'Driving mobile base',
    'clarify': 'Low confidence — re-observing & asking',
    'pre_pick': 'Hovering over target',
    'descend_pick': 'Lowering to grasp',
    'grasp': 'Closing gripper',
    'lift_check': 'Lifting & verifying grasp',
    'return_wrong': 'Returning wrong object',
    'release_wrong': 'Releasing wrong object',
    'transit': 'Moving to destination',
    'descend_place': 'Lowering next to destination',
    'release': 'Releasing target',
    'retreat': 'Retreating clear',
    'done': 'Episode complete',
}


def _short_path(path: pathlib.Path) -> str:
  home = pathlib.Path.home()
  return (
      '~/' + str(path.relative_to(home))
      if path.is_relative_to(home)
      else str(path)
  )


DROP_ZONES = ('island_bowl', 'stove', 'sink_counter', 'espresso_counter', 'fridge_counter')
DROP_ZONE_LABELS = ('Island Bowl', 'Stove', 'Sink Counter', 'Espresso Counter', 'Fridge Counter')

class ViewerPlugin(plugin.ViewerPlugin):
  """Interactive benchmark dashboard for paired clutter & verification tests."""

  episode_id: int = 0
  level_idx: int = 2
  lighting_idx: int = 0
  surface_idx: int = 0
  speed: float = 1.0
  verified_mode: bool = True
  inject_wrong_object: bool = False
  confidence_threshold: float = 0.65
  auto_loop: bool = False
  pick_idx: int = 0
  drop_idx: int = 0
  command_input: str = 'put the red mug next to the bowl'
  telemetry: user_messages.Telemetry = user_messages.Telemetry()
  panel_open: bool = True
  _needs_focus: bool = True

  @messages.handler
  def on_telemetry(self, snapshot: user_messages.Telemetry) -> None:
    self.telemetry = snapshot

  def _send_scene_config(self) -> None:
    self.viewer.send_to_sim(
        user_messages.SceneConfig(
            episode_id=self.episode_id,
            clutter_level=LEVELS[self.level_idx],
            lighting=LIGHTINGS[self.lighting_idx],
            surface=SURFACES[self.surface_idx],
        )
    )

  def _send_controller_config(self) -> None:
    self.viewer.send_to_sim(
        user_messages.ControllerConfig(
            speed=self.speed,
            verified_mode=self.verified_mode,
            inject_wrong_object=self.inject_wrong_object,
            confidence_threshold=self.confidence_threshold,
            auto_loop=self.auto_loop,
        )
    )

  @messages.handler
  def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
    del event
    if not self.panel_open:
      imgui.SetNextWindowPos(imgui.Vec2(16.0, 56.0), int(imgui.Cond.Always))
      flags = (
          int(imgui.WindowFlags.NoTitleBar)
          | int(imgui.WindowFlags.AlwaysAutoResize)
          | int(imgui.WindowFlags.NoSavedSettings)
      )
      expanded, _ = imgui.Begin('##ReopenCapstonePanel', None, flags)
      try:
        if expanded and imgui.Button('Open CMPE-295A Panel'):
          self.panel_open = True
          self._needs_focus = True
      finally:
        imgui.End()
      return
    if self._needs_focus:
      imgui.SetNextWindowPos(imgui.Vec2(16.0, 56.0), int(imgui.Cond.Always))
      imgui.SetNextWindowSize(imgui.Vec2(320.0, 540.0), int(imgui.Cond.FirstUseEver))
      imgui.SetNextWindowCollapsed(False, int(imgui.Cond.Always))
      imgui.SetNextWindowFocus()
      self._needs_focus = False
    expanded, self.panel_open = imgui.Begin(
        'CMPE-295A Cluttered Pick-and-Place###CapstoneWindow',
        self.panel_open,
    )
    try:
      if not expanded:
        return
      t = self.telemetry
      imgui.TextDisabled(f'Workspace: {_short_path(WORKSPACE_DIR)}')
      imgui.Separator()

      # Spoken command banner + editable input
      imgui.SeparatorText('Spoken Command')
      if t.command_text:
        imgui.TextColored(
            imgui.Vec4(0.35, 0.78, 0.96, 1.0), f'"{t.command_text}"'
        )
      submitted, self.command_input = imgui.InputText(
          '##CustomCmd',
          self.command_input,
          int(imgui.InputTextFlags.EnterReturnsTrue),
      )
      imgui.SameLine()
      if imgui.Button('Run') or submitted:
        self.viewer.send_to_sim(
            user_messages.RunCommandTextEvent(text=self.command_input)
        )
      if imgui.SmallButton('Red Mug'):
        self.command_input = 'put the red mug next to the bowl'
        self.viewer.send_to_sim(
            user_messages.RunCommandTextEvent(text=self.command_input)
        )
      imgui.SameLine()
      if imgui.SmallButton('Kettle'):
        self.command_input = 'put the kettle next to the bowl'
        self.viewer.send_to_sim(
            user_messages.RunCommandTextEvent(text=self.command_input)
        )
      imgui.SameLine()
      if imgui.SmallButton('Milk'):
        self.command_input = 'bring the milk carton to the island'
        self.viewer.send_to_sim(
            user_messages.RunCommandTextEvent(text=self.command_input)
        )
      imgui.SameLine()
      if imgui.SmallButton('Pot'):
        self.command_input = 'put the cooking pot on the stove'
        self.viewer.send_to_sim(
            user_messages.RunCommandTextEvent(text=self.command_input)
        )
      imgui.SameLine()
      if imgui.SmallButton('Ambiguous'):
        self.command_input = 'put the mug next to the bowl'
        self.viewer.send_to_sim(
            user_messages.RunCommandTextEvent(text=self.command_input)
        )
      imgui.TextDisabled(
          f'Clutter: {t.clutter_level}  |  Distractors: {t.n_distractors} '
          f'({t.n_similar} similar)  |  Occluders: {t.n_occluders}'
      )
      imgui.ProgressBar(
          t.grounding_confidence,
          imgui.Vec2(-1.0, 0.0),
          f'Grounding conf: {t.grounding_confidence:.2f}',
      )

      # Phase & status
      imgui.SeparatorText('Execution Status')
      phase_txt = PHASE_LABELS.get(t.phase, t.phase)
      if not t.running:
        imgui.TextColored(imgui.Vec4(0.95, 0.72, 0.25, 1.0), 'Paused')
        imgui.SameLine()
      imgui.TextUnformatted(phase_txt)
      if t.status_note:
        col = (
            imgui.Vec4(0.28, 0.78, 0.42, 1.0)
            if t.episode_success is True
            else imgui.Vec4(0.95, 0.42, 0.35, 1.0)
            if t.episode_success is False or t.wrong_object_grasp
            else imgui.Vec4(0.88, 0.76, 0.40, 1.0)
        )
        imgui.TextColored(col, t.status_note)
      if t.error_msg:
        imgui.TextColored(imgui.Vec4(0.95, 0.30, 0.25, 1.0), t.error_msg)

      # Controls
      if t.running:
        if imgui.Button('Pause'):
          self.viewer.send_to_sim(user_messages.CommandEvent(action='pause'))
      else:
        if imgui.Button('Start'):
          self.viewer.send_to_sim(user_messages.CommandEvent(action='start'))
      imgui.SameLine()
      if imgui.Button('Replay'):
        self.viewer.send_to_sim(user_messages.CommandEvent(action='restart'))
      imgui.SameLine()
      if imgui.Button('Next Ep'):
        self.episode_id += 1
        self.pick_idx = 0
        self.viewer.send_to_sim(
            user_messages.CommandEvent(action='next_episode')
        )

      # Direct manual pick selector for ANY object in the entire kitchen
      if t.available_objects:
        imgui.SeparatorText('Pick Any Item in Kitchen')
        if self.pick_idx >= len(t.available_objects):
          self.pick_idx = 0
        _, self.pick_idx = imgui.Combo(
            'Item', self.pick_idx, list(t.available_objects)
        )
        _, self.drop_idx = imgui.Combo(
            'Drop-off', self.drop_idx, list(DROP_ZONE_LABELS)
        )
        if imgui.Button('Pick & Deliver'):
          self.viewer.send_to_sim(
              user_messages.PickItemEvent(
                  body_name=t.available_objects[self.pick_idx],
                  drop_zone=DROP_ZONES[self.drop_idx],
              )
          )

      # Mobile base navigation & manual drive controls
      imgui.SeparatorText('Move Robot in Kitchen')
      bx, by, byaw = t.base_pose
      imgui.TextDisabled(f'Base: x={bx:.2f} m, y={by:.2f} m, yaw={byaw*57.3:.0f} deg')
      for row in (
          (('Island Back', 'island_back'), ('Island Front', 'island_front'), ('Island Left', 'island_left')),
          (('Stove', 'stove'), ('Sink', 'sink'), ('Espresso', 'espresso'), ('Fridge', 'fridge')),
      ):
        for i, (label, key) in enumerate(row):
          if i > 0:
            imgui.SameLine()
          if imgui.SmallButton(label):
            self.viewer.send_to_sim(user_messages.MoveBaseEvent(station=key))
      if imgui.SmallButton('Left -X'):
        self.viewer.send_to_sim(user_messages.MoveBaseEvent(x=bx - 0.30, y=by, yaw=byaw))
      imgui.SameLine()
      if imgui.SmallButton('Right +X'):
        self.viewer.send_to_sim(user_messages.MoveBaseEvent(x=bx + 0.30, y=by, yaw=byaw))
      imgui.SameLine()
      if imgui.SmallButton('Fwd +Y'):
        self.viewer.send_to_sim(user_messages.MoveBaseEvent(x=bx, y=by + 0.25, yaw=byaw))
      imgui.SameLine()
      if imgui.SmallButton('Back -Y'):
        self.viewer.send_to_sim(user_messages.MoveBaseEvent(x=bx, y=by - 0.25, yaw=byaw))
      imgui.SameLine()
      if imgui.SmallButton('Rot 90'):
        self.viewer.send_to_sim(user_messages.MoveBaseEvent(x=bx, y=by, yaw=byaw + 1.5708))

      # Mode & fault injection
      imgui.SeparatorText('Pipeline Mode & Error Test')
      v_chg, self.verified_mode = imgui.Checkbox(
          'Verified Mode (check grasp & ask)', self.verified_mode
      )
      f_chg, self.inject_wrong_object = imgui.Checkbox(
          'Inject wrong-object grounding error', self.inject_wrong_object
      )
      c_chg, self.confidence_threshold = imgui.SliderFloat(
          'Confidence threshold', self.confidence_threshold, 0.30, 0.90
      )
      s_chg, self.speed = imgui.SliderFloat('Speed', self.speed, 0.4, 2.2)
      l_chg, self.auto_loop = imgui.Checkbox('Auto-advance episodes', self.auto_loop)
      if v_chg or f_chg or c_chg or s_chg or l_chg:
        self._send_controller_config()

      # Paired scene controls
      imgui.SeparatorText('Paired Scene Generator')
      sc_chg = False
      lvl_c, self.level_idx = imgui.Combo(
          'Clutter Level', self.level_idx, list(LEVEL_LABELS)
      )
      sc_chg |= lvl_c
      ep_c, ep_v = imgui.InputInt('Episode ID', self.episode_id)
      if ep_c:
        self.episode_id = max(0, ep_v)
        sc_chg = True
      lt_c, self.lighting_idx = imgui.Combo(
          'Lighting', self.lighting_idx, list(LIGHTINGS)
      )
      sc_chg |= lt_c
      sf_c, self.surface_idx = imgui.Combo(
          'Surface', self.surface_idx, list(SURFACES)
      )
      sc_chg |= sf_c
      if sc_chg:
        self._send_scene_config()

      # Live session metrics tally
      imgui.SeparatorText('Session Metrics')
      rate = (
          100.0 * t.total_successes / t.total_episodes
          if t.total_episodes > 0
          else 0.0
      )
      imgui.TextUnformatted(
          f'Episodes: {t.total_episodes}  |  Success: {rate:.1f}% '
          f'({t.total_successes}/{t.total_episodes})'
      )
      imgui.TextDisabled(
          f'Wrong grasps: {t.total_wrong_grasps}  |  '
          f'Caught by verifier: {t.total_failures_detected}  |  '
          f'Clarifications: {t.clarifications_asked}'
      )
      imgui.Separator()
      if imgui.Button('Bake to scene.xml'):
        self.viewer.send_to_sim(user_messages.BakeEvent())
    finally:
      imgui.End()
