"""Shared field/normalization contract for training, statistics and evaluation.

Mappings only rename fields. Vector order, units, timestamps and source files
remain unchanged. A custom 16D vector does not imply F1 joint/gripper semantics.
"""
import json
from pathlib import Path

VIEW_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
FIELD_ALIASES = {
    "observation.state": "state",
    "action": "actions",
    VIEW_KEYS[0]: "head_image",
    VIEW_KEYS[1]: "left_wrist_image",
    VIEW_KEYS[2]: "right_wrist_image",
}
# The legacy F1 layout is fourteen consecutive arm dimensions followed by two
# grippers.  It is intentionally separate from the recorded custom-bimanual
# layout below, whose grippers are interleaved between the two arms.
F1_DELTA_MASK = [True] * 14 + [False, False]

# Layout established by the MCAP -> LeRobot converter used for data/preprossed:
# left_arm[0:7], left_gripper[7], right_arm[8:15], right_gripper[15].
# It is opt-in because LeRobot metadata only calls the vectors "state" and
# "actions"; generic metadata alone cannot safely infer this robot layout.
BIMANUAL_JOINT_DELTA_MASK = [True] * 7 + [False] + [True] * 7 + [False]


def load_info(root):
    return json.loads((Path(root) / "meta/info.json").read_text(encoding="utf-8"))


def resolve_field_map(info, require_images=True):
    """Return canonical -> source keys; reject ambiguous/missing required fields."""
    features = info["features"]
    mapping = {}
    for canonical, alias in FIELD_ALIASES.items():
        if not require_images and canonical in VIEW_KEYS:
            continue
        present = [key for key in (canonical, alias) if key in features]
        if len(present) != 1:
            raise ValueError(f"Expected exactly one of {canonical!r}, {alias!r}; found {present}")
        mapping[canonical] = present[0]
    for key in ("observation.state", "action"):
        feature = features[mapping[key]]
        if feature.get("shape") != [16]:
            raise ValueError(f"{mapping[key]} must have shape [16], got {feature.get('shape')}")
    if require_images:
        for key in VIEW_KEYS:
            if features[mapping[key]]["dtype"] != "video":
                raise ValueError(f"{mapping[key]} must be a video feature")
    return mapping


def canonicalize_sample(sample, field_map=None):
    """Return a shallow copy, including renamed temporal padding masks."""
    result = dict(sample)
    for canonical, source in (field_map or FIELD_ALIASES).items():
        if source in sample and canonical not in result:
            result[canonical] = sample[source]
        if f"{source}_is_pad" in sample and f"{canonical}_is_pad" not in result:
            result[f"{canonical}_is_pad"] = sample[f"{source}_is_pad"]
    return result


def default_delta_mask(info):
    mapping = resolve_field_map(info, require_images=False)
    # Keep the established F1 contract for the original canonical dataset.
    # OSS custom_bimanual only declares names=['state']/['actions']; no joint
    # identity or gripper positions can be inferred from that metadata.
    if mapping["action"] == "actions" or info.get("robot_type") == "custom_bimanual":
        return [False] * 16
    return list(F1_DELTA_MASK)


def delta_mask_from_stats(stats, info=None):
    mask = stats.get("metadata", {}).get("delta_mask")
    if mask is None:
        if info is not None and not any(default_delta_mask(info)):
            raise ValueError("Custom LeRobot data requires new norm stats with metadata.delta_mask; recompute statistics.")
        mask = F1_DELTA_MASK  # Compatibility with the original F1 norm file.
    if len(mask) != 16 or any(type(value) is not bool for value in mask):
        raise ValueError("metadata.delta_mask must contain exactly 16 booleans")
    return list(mask)
