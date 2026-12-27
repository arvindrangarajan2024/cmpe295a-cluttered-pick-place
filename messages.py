"""Shared Studio messages for the cluttered voice-commanded pick-and-place project."""

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class SceneConfig(messages.Snapshot):
  """UI -> sim: structural scene configuration (rebuilds the MjSpec scene)."""

  episode_id: int = 0
  clutter_level: str = 'L2'  # 'L0', 'L1', 'L2', 'L3'
  lighting: str = 'studio'  # 'studio', 'warm_dim', 'cool_bright', 'side_shadow'
  surface: str = 'marble'  # 'marble', 'wood', 'slate', 'linen'


@dataclasses.dataclass(frozen=True)
class ControllerConfig(messages.Snapshot):
  """UI -> sim: live controller and verification settings."""

  speed: float = 1.0
  verified_mode: bool = True
  inject_wrong_object: bool = False
  confidence_threshold: float = 0.65
  auto_loop: bool = False


@dataclasses.dataclass(frozen=True)
class CommandEvent(messages.Event):
  """UI -> sim: discrete action commands."""

  action: str  # 'start', 'pause', 'restart', 'next_episode'


@dataclasses.dataclass(frozen=True)
class PickItemEvent(messages.Event):
  """UI -> sim: command the robot to pick a specific object anywhere in the kitchen."""

  body_name: str
  drop_zone: str = 'island_bowl'


@dataclasses.dataclass(frozen=True)
class RunCommandTextEvent(messages.Event):
  """UI -> sim: parse and execute a custom free-form spoken command string."""

  text: str


@dataclasses.dataclass(frozen=True)
class MoveBaseEvent(messages.Event):
  """UI -> sim: smoothly drive the mobile base to (x, y, yaw) or a named station."""

  x: float = 0.0
  y: float = 0.74
  yaw: float = -1.5708
  station: str = ''


@dataclasses.dataclass(frozen=True)
class BakeEvent(messages.Event):
  """UI -> sim: write the current scene to scene.xml and load it."""


@dataclasses.dataclass(frozen=True)
class Telemetry(messages.Snapshot):
  """sim -> UI: latest-wins status and capstone metrics snapshot."""

  sim_time: float = 0.0
  episode_id: int = 0
  clutter_level: str = 'L2'
  command_text: str = ''
  target_name: str = ''
  dest_name: str = ''
  relation: str = 'next to'
  n_distractors: int = 0
  n_similar: int = 0
  n_occluders: int = 0
  grounding_confidence: float = 1.0
  phase: str = 'idle'
  running: bool = True
  verified_mode: bool = True
  picked_object: str = ''
  grasp_ok: bool | None = None
  wrong_object_grasp: bool = False
  clarifications_asked: int = 0
  reobservations: int = 0
  episode_success: bool | None = None
  status_note: str = ''
  # Running tally across completed episodes in this session
  total_episodes: int = 0
  total_successes: int = 0
  total_wrong_grasps: int = 0
  total_failures_detected: int = 0
  total_false_alarms: int = 0
  total_clarifications: int = 0
  available_objects: tuple[str, ...] = ()
  base_pose: tuple[float, float, float] = (-0.12, 0.74, -1.5708)
  error_msg: str = ''
