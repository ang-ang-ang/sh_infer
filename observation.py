"""Lossless wire format: header length, JSON metadata, then three RGB8 arrays."""
import json
import struct
import numpy as np
from .service_http import MAX_IMAGES

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def encode(observation_id, images, state, timestamp_ns):
    arrays = [np.asarray(images[name]) for name in CAMERAS]
    if any(a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3 for a in arrays):
        raise ValueError("Expected three RGB8 camera views")
    meta = {"id": observation_id, "state": np.asarray(state).tolist(), "timestamp_ns": timestamp_ns,
            "shapes": [a.shape for a in arrays]}
    header = json.dumps(meta, allow_nan=False).encode()
    if 4 + len(header) + sum(a.nbytes for a in arrays) > MAX_IMAGES:
        raise ValueError("Observation exceeds HTTP size limit")
    return b"".join([struct.pack("!I", len(header)), header] + [a.tobytes() for a in arrays])


def decode(body):
    if len(body) < 4:
        raise ValueError("Missing observation header")
    length, = struct.unpack_from("!I", body)
    offset = 4 + length
    if not 0 < length <= 4096 or offset > len(body):
        raise ValueError("Invalid observation header")
    meta = json.loads(body[4:offset])
    state = np.asarray(meta["state"], dtype=np.float32)
    if state.shape != (16,) or not np.isfinite(state).all():
        raise ValueError("Expected a finite 16-D observation")
    if (not isinstance(meta["id"], str) or not 1 <= len(meta["id"]) <= 128
            or type(meta["timestamp_ns"]) is not int or meta["timestamp_ns"] <= 0):
        raise ValueError("Invalid observation identity or timestamp")
    if len(meta["shapes"]) != len(CAMERAS):
        raise ValueError("Missing camera views")
    images = {}
    for name, shape in zip(CAMERAS, meta["shapes"]):
        if (len(shape) != 3 or shape[2] != 3 or
                any(type(n) is not int or not 1 <= n <= 8192 for n in shape)):
            raise ValueError("Invalid RGB8 dimensions")
        size = shape[0] * shape[1] * 3
        if offset + size > len(body):
            raise ValueError("Truncated RGB8 image")
        images[name] = np.frombuffer(body, np.uint8, count=size, offset=offset).reshape(shape)
        offset += size
    if offset != len(body):
        raise ValueError("Unexpected bytes after observation")
    return meta["id"], images, state
