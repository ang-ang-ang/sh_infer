"""Small, causal action ensemble shared by local and socket replay clients."""
from __future__ import annotations

import numpy as np


class TemporalActionEnsemble:
    def __init__(self, horizon: int, decay_frames: float = 10.0):
        if horizon <= 0 or not np.isfinite(decay_frames) or decay_frames <= 0:
            raise ValueError('Positive horizon and finite positive decay are required')
        self.horizon = horizon
        self.decay_frames = decay_frames
        self.chunks: list[tuple[int, np.ndarray]] = []
        self.last_start = -1

    def add(self, start: int, actions: np.ndarray) -> None:
        values = np.asarray(actions, dtype=np.float32)
        if start <= self.last_start or start < 0:
            raise ValueError('Chunk starts must be nonnegative and strictly increasing')
        if values.ndim != 2 or len(values) != self.horizon or not np.isfinite(values).all():
            raise ValueError('Expected a finite [horizon, action_dim] chunk')
        if self.chunks and values.shape != self.chunks[-1][1].shape:
            raise ValueError('Action dimension changed')
        self.chunks = [(s, v) for s, v in self.chunks if s + self.horizon > start]
        self.chunks.append((start, values.copy()))
        self.last_start = start

    def action(self, frame: int) -> np.ndarray:
        candidates = [(s, v[frame - s]) for s, v in self.chunks if s <= frame < s + self.horizon]
        if not candidates:
            raise ValueError(f'No causal chunk covers frame {frame}')
        weights = np.exp(-np.asarray([frame - s for s, _ in candidates], dtype=np.float32) / self.decay_frames)
        return np.average(np.stack([v for _, v in candidates]), axis=0, weights=weights).astype(np.float32)


def strict_replan_starts(length: int, replan: int) -> list[int]:
    if length <= 0 or replan <= 0:
        raise ValueError('Positive length and replan are required')
    return list(range(0, length, replan))


def execution_segment(start, prediction, episode_length, replan, ensemble=None):
    """Keep exactly the VLA execution prefix; discard episode-boundary padding.

    Optional ensembling is a separate experiment, not part of the VLA reference.
    This helper is shared by the local evaluator and socket replay client.
    """
    values = np.asarray(prediction, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('Expected a finite [horizon, action_dim] prediction')
    if not 0 <= start < episode_length or not 0 < replan <= len(values):
        raise ValueError('Invalid execution start, episode length, or replan size')
    keep = min(replan, episode_length - start)
    if ensemble is None:
        return values[:keep].copy()
    ensemble.add(start, values)
    return np.stack([ensemble.action(frame) for frame in range(start, start + keep)])
