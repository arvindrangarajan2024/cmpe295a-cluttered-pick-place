"""Evaluation metrics matching every success criterion in the project abstract.

Metrics:
- Pick-and-place success rate with Wilson 95% confidence intervals
- Wrong-object grasp rate
- Recall and false-alarm rate (FPR) of failure detection
- Mean clarification questions per episode
- Mask IoU (simulated and real RGB-D benchmarks)
- Word error rate (WER) of speech recognition
"""

import collections
import dataclasses
import math
from typing import Iterable, Sequence
import numpy as np


def wilson_ci_95(successes: int, total: int) -> tuple[float, float, float]:
  """Returns (rate, lower_95, upper_95) using the Wilson score interval."""
  if total <= 0:
    return (0.0, 0.0, 0.0)
  z = 1.959963984540054
  p = successes / total
  denom = 1.0 + (z * z) / total
  center = (p + (z * z) / (2.0 * total)) / denom
  margin = (
      z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total) / denom
  )
  return (p, max(0.0, center - margin), min(1.0, center + margin))


def mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
  """Computes intersection-over-union between two boolean segmentation masks."""
  p = np.asarray(pred_mask, dtype=bool)
  g = np.asarray(gt_mask, dtype=bool)
  inter = int(np.logical_and(p, g).sum())
  union = int(np.logical_or(p, g).sum())
  if union == 0:
    return 1.0 if not p.any() and not g.any() else 0.0
  return inter / union


def word_error_rate(reference: str, hypothesis: str) -> float:
  """Computes normalized token-level Levenshtein WER."""
  ref = reference.lower().strip().split()
  hyp = hypothesis.lower().strip().split()
  if not ref:
    return 0.0 if not hyp else 1.0
  n, m = len(ref), len(hyp)
  dp = list(range(m + 1))
  for i in range(1, n + 1):
    prev = dp[0]
    dp[0] = i
    for j in range(1, m + 1):
      temp = dp[j]
      cost = 0 if ref[i - 1] == hyp[j - 1] else 1
      dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
      prev = temp
  return dp[m] / n


@dataclasses.dataclass(frozen=True)
class EpisodeRecord:
  """Per-episode result row for paired clutter-level evaluation."""

  episode_id: int
  clutter_level: str
  method: str  # 'open_loop' or 'verified'
  success: bool
  wrong_object_grasp: bool
  grasp_or_ground_failed: bool
  failure_detected: bool
  clarifications_asked: int
  pred_mask_iou: float | None = None
  wer: float | None = None


def summarize_by_clutter(
    records: Iterable[EpisodeRecord],
) -> dict[tuple[str, str], dict[str, float]]:
  """Aggregates all abstract metrics grouped by (clutter_level, method)."""
  grouped: dict[tuple[str, str], list[EpisodeRecord]] = collections.defaultdict(
      list
  )
  for r in records:
    grouped[(r.clutter_level, r.method)].append(r)

  summary: dict[tuple[str, str], dict[str, float]] = {}
  for key, rows in sorted(grouped.items()):
    n = len(rows)
    succ = sum(1 for r in rows if r.success)
    rate, lo, hi = wilson_ci_95(succ, n)
    wrong = sum(1 for r in rows if r.wrong_object_grasp)
    actual_fail = [r for r in rows if r.grasp_or_ground_failed]
    actual_ok = [r for r in rows if not r.grasp_or_ground_failed]
    recall = (
        sum(1 for r in actual_fail if r.failure_detected) / len(actual_fail)
        if actual_fail
        else 0.0
    )
    false_alarm = (
        sum(1 for r in actual_ok if r.failure_detected) / len(actual_ok)
        if actual_ok
        else 0.0
    )
    ious = [r.pred_mask_iou for r in rows if r.pred_mask_iou is not None]
    wers = [r.wer for r in rows if r.wer is not None]
    summary[key] = {
        'n': float(n),
        'success_rate': rate,
        'ci95_low': lo,
        'ci95_high': hi,
        'wrong_object_grasp_rate': wrong / n,
        'failure_detection_recall': recall,
        'false_alarm_rate': false_alarm,
        'mean_clarifications': sum(r.clarifications_asked for r in rows) / n,
        'mean_mask_iou': float(np.mean(ious)) if ious else float('nan'),
        'mean_wer': float(np.mean(wers)) if wers else float('nan'),
    }
  return summary


def paired_delta_ci(
    baseline: Sequence[EpisodeRecord], verified: Sequence[EpisodeRecord]
) -> tuple[float, float, float]:
  """Paired difference (verified - baseline) success rate & 95% normal CI."""
  b_map = {r.episode_id: r for r in baseline}
  diffs = [
      (1.0 if v.success else 0.0) - (1.0 if b_map[v.episode_id].success else 0.0)
      for v in verified
      if v.episode_id in b_map
  ]
  if not diffs:
    return (0.0, 0.0, 0.0)
  arr = np.asarray(diffs, dtype=float)
  mean = float(arr.mean())
  se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
  half = 1.959963984540054 * se
  return (mean, mean - half, mean + half)
