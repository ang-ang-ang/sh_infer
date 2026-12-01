"""Bounded-memory open-loop access to packed LeRobot v3 episodes."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .lerobot_schema import VIEW_KEYS, load_info, resolve_field_map


class EpisodeVideo:
    """Lazy PIL image sequence; timestamps are relative to the packed MP4."""

    def __init__(self, path, timestamps, tolerance):
        self.path = path
        self.timestamps = timestamps
        self.tolerance = tolerance

    def __len__(self):
        return len(self.timestamps)

    def __getitem__(self, index):
        from giga_datasets.datasets.lerobot_dataset import _decode_video_frames_pyav_streaming
        from PIL import Image

        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        timestamp = float(self.timestamps[index])
        frame = _decode_video_frames_pyav_streaming(self.path, [timestamp], self.tolerance)[0]
        return Image.fromarray((frame.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))


def load_episode(root, episode_index, action_dim=16, fps_default=30):
    root = Path(root)
    info = load_info(root)
    mapping = resolve_field_map(info)
    fps = float(info.get("fps", fps_default))
    ep_files = sorted((root / "meta/episodes").rglob("*.parquet"))
    if not ep_files:
        raise FileNotFoundError(f"No LeRobot v3 episode metadata in {root}")
    episodes = pd.concat([pd.read_parquet(path) for path in ep_files], ignore_index=True)
    matches = episodes[episodes.episode_index == episode_index]
    if len(matches) != 1:
        raise ValueError(f"Expected one metadata row for episode {episode_index}, found {len(matches)}")
    row = matches.iloc[0]
    state_key, action_key = mapping["observation.state"], mapping["action"]
    # An episode can span multiple parquet shards. Filter each shard by its
    # episode column instead of assuming data/file_index identifies all rows.
    columns = [state_key, action_key, "episode_index", "frame_index", "timestamp"]
    tables = [pd.read_parquet(path, columns=columns, filters=[("episode_index", "==", episode_index)])
              for path in sorted((root / "data").rglob("*.parquet"))]
    data = pd.concat(tables, ignore_index=True).sort_values("frame_index")
    length = int(row["length"])
    if len(data) != length or not np.array_equal(data.frame_index, np.arange(length)):
        raise ValueError(f"Episode {episode_index}: missing, duplicate or unordered frames")
    state = np.stack(data[state_key]).astype(np.float32)
    action = np.stack(data[action_key]).astype(np.float32)
    if state.shape != (length, action_dim) or action.shape != state.shape:
        raise ValueError(f"Invalid state/action shapes: {state.shape}, {action.shape}")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError(f"Episode {episode_index}: non-finite vectors")
    views = []
    for canonical in VIEW_KEYS:
        key = mapping[canonical]
        path = root / info["video_path"].format(
            video_key=key, chunk_index=int(row[f"videos/{key}/chunk_index"]),
            file_index=int(row[f"videos/{key}/file_index"]), episode_index=episode_index,
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        timestamps = data.timestamp.to_numpy(dtype=np.float64) + float(row[f"videos/{key}/from_timestamp"])
        views.append(EpisodeVideo(path, timestamps, min(0.02, 0.49 / fps)))
    t5_path = root / "t5_embedding" / f"episode_{episode_index:06d}.pt"
    t5 = torch.load(t5_path, map_location="cpu", weights_only=True)
    if isinstance(t5, dict):
        t5 = t5.get("t5_embedding", t5.get("prompt_embeds"))
    if not isinstance(t5, torch.Tensor) or t5.ndim != 2 or t5.shape[1] != 4096 or not torch.isfinite(t5).all():
        raise ValueError(f"Invalid embedding: {t5_path}")
    tasks = row["tasks"]
    task = tasks[0] if isinstance(tasks, (list, np.ndarray)) else tasks
    return *views, state, action, t5.float(), str(task)


def rollout_starts(length, horizon, replan):
    """Return VLA-compatible replanning starts on a strict episode grid.

    The VLA episode evaluator queries observations at ``0, replan, ...`` until
    the episode ends.  Its LeRobot loader pads the action target beyond the
    boundary, but metrics retain only the real frames.  GigaWorld follows the
    same rule: the final model request may be shorter than ``horizon`` in the
    recorded ground truth, while the model still returns a full action chunk.

    ``horizon`` remains an argument for API compatibility and validation.  It
    does not move the final start backward to manufacture a complete window;
    doing so would use a different observation than VLA.
    """
    if length <= 0 or horizon <= 0 or replan <= 0:
        raise ValueError("length, horizon and replan must be positive")
    if replan > horizon:
        raise ValueError(f"replan ({replan}) cannot exceed horizon ({horizon})")
    from .temporal_ensemble import strict_replan_starts
    return strict_replan_starts(length, replan)
