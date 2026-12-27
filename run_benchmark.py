"""Paired batch benchmark runner for CMPE-295A Cluttered Pick-and-Place.

Runs paired episodes across clutter levels L0-L3 comparing:
  - open_loop: executes speech -> grounding -> grasp -> place once
  - verified: confidence gate + post-grasp verifier + return-and-retry

Currently uses a configurable synthetic grounding/ASR error model (controlled
per clutter level) so the team can benchmark the full pipeline and statistical
reporting immediately before plugging in Whisper, Florence-2, and Grounding DINO.

Usage:
  python run_benchmark.py --episodes 10 --out results_paired.json
"""

import argparse
import json
import pathlib
import sys

import commands
import metrics
import mujoco
import numpy as np
import scene_builder
import sim_plugin


class _NullHandle:
  def send_to_viewer(self, msg) -> None:
    del msg


# Synthetic grounding mistake probability per clutter level (simulates
# open-vocabulary VLM confusion with distractors & partial occlusion).
DEFAULT_GROUNDING_ERR_PROB = {
    'L0': 0.00,
    'L1': 0.10,
    'L2': 0.30,
    'L3': 0.50,
}

# Synthetic ASR substitution probability (Whisper WER test)
DEFAULT_ASR_SUB_PROB = {
    'L0': 0.05,
    'L1': 0.05,
    'L2': 0.10,
    'L3': 0.15,
}


def run_episode(
    episode_id: int,
    clutter_level: str,
    method: str,
    inject_wrong: bool,
    asr_sub_prob: float,
    lighting: str,
    surface: str,
) -> metrics.EpisodeRecord:
  sp = sim_plugin.SimPlugin()
  sp.handle = _NullHandle()
  sp.episode_id = episode_id
  sp.clutter_level = clutter_level
  sp.lighting = lighting
  sp.surface = surface
  sp.verified_mode = method == 'verified'
  sp.inject_wrong_object = inject_wrong
  sp.confidence_threshold = 0.65

  spec = sp.build_spec()
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  sp._cache_ids(model)
  sp._reset_episode(model, data)

  # Measure simulated ASR WER on this episode's command
  ref_cmd = sp.layout.command.text
  hyp_cmd = commands.inject_asr_noise(
      ref_cmd, word_sub_prob=asr_sub_prob, seed=episode_id * 31 + hash(clutter_level) % 13
  )
  wer = metrics.word_error_rate(ref_cmd, hyp_cmd)

  for _ in range(30000):
    sp._step_controller(model, data)
    mujoco.mj_step(model, data)
    if sp.error_msg or sp.phase == 'done':
      break
  for _ in range(250):
    mujoco.mj_step(model, data)

  # Re-evaluate final outcome after settling
  sp._evaluate_episode_end(data)
  had_actual_error = inject_wrong and bool(sp.layout.distractors)
  detected = bool(sp.total_failures_detected > 0)

  return metrics.EpisodeRecord(
      episode_id=episode_id,
      clutter_level=clutter_level,
      method=method,
      success=bool(sp.episode_success),
      wrong_object_grasp=bool(sp.wrong_object_grasp),
      grasp_or_ground_failed=had_actual_error,
      failure_detected=detected,
      clarifications_asked=int(sp.clarifications_asked),
      pred_mask_iou=None,
      wer=wer,
  )


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('--episodes', type=int, default=8)
  parser.add_argument('--levels', nargs='+', default=['L0', 'L1', 'L2', 'L3'])
  parser.add_argument('--out', type=str, default='results_paired.json')
  args = parser.parse_args()

  lights = tuple(scene_builder.LIGHTING_PRESETS.keys())
  surfaces = tuple(scene_builder.SURFACE_THEMES.keys())
  records: list[metrics.EpisodeRecord] = []

  print(
      f'Running {args.episodes} paired episodes × {len(args.levels)} clutter '
      f'levels × 2 methods ({args.episodes * len(args.levels) * 2} total rollouts)...'
  )
  for lvl in args.levels:
    rng = np.random.default_rng(700 + hash(lvl) % 100)
    err_prob = DEFAULT_GROUNDING_ERR_PROB[lvl]
    asr_prob = DEFAULT_ASR_SUB_PROB[lvl]
    for ep in range(args.episodes):
      # Paired draw: identical episode pose, lighting, surface & error draw for both methods!
      inject_wrong = bool(rng.random() < err_prob)
      light = lights[ep % len(lights)]
      surf = surfaces[ep % len(surfaces)]
      for method in ('open_loop', 'verified'):
        rec = run_episode(
            episode_id=ep,
            clutter_level=lvl,
            method=method,
            inject_wrong=inject_wrong,
            asr_sub_prob=asr_prob,
            lighting=light,
            surface=surf,
        )
        records.append(rec)
    sys.stdout.flush()

  summary = metrics.summarize_by_clutter(records)
  print('\n=== Paired Clutter-Level Benchmark Summary ===')
  hdr = (
      f'{"Level":5s} {"Method":9s} {"Success (95% CI)":23s} '
      f'{"Wrong%":7s} {"Recall":7s} {"FPR":6s} {"Clarify":7s} {"WER":6s}'
  )
  print(hdr)
  print('-' * len(hdr))
  for (lvl, method), m in summary.items():
    sr = f"{m['success_rate']*100:5.1f}% [{m['ci95_low']*100:4.1f},{m['ci95_high']*100:4.1f}]"
    print(
        f"{lvl:5s} {method:9s} {sr:23s} "
        f"{m['wrong_object_grasp_rate']*100:6.1f}% "
        f"{m['failure_detection_recall']*100:6.1f}% "
        f"{m['false_alarm_rate']*100:5.1f}% "
        f"{m['mean_clarifications']:7.2f} "
        f"{m['mean_wer']*100:5.1f}%"
    )

  print('\n=== Paired Improvement (Verified - Open-Loop) ===')
  out_deltas = {}
  for lvl in args.levels:
    base = [r for r in records if r.clutter_level == lvl and r.method == 'open_loop']
    ver = [r for r in records if r.clutter_level == lvl and r.method == 'verified']
    d, lo, hi = metrics.paired_delta_ci(base, ver)
    out_deltas[lvl] = {'delta': d, 'ci95_low': lo, 'ci95_high': hi}
    print(f'  {lvl}: Δ success = {d*100:+5.1f}%  (95% CI [{lo*100:+5.1f}%, {hi*100:+5.1f}%])')

  out_path = pathlib.Path(args.out)
  out_payload = {
      'episodes_per_level': args.episodes,
      'levels': args.levels,
      'summary': {f'{k[0]}_{k[1]}': v for k, v in summary.items()},
      'paired_delta': out_deltas,
  }
  out_path.write_text(json.dumps(out_payload, indent=2), encoding='utf-8')
  print(f'\nSaved results to {out_path}')


if __name__ == '__main__':
  main()
