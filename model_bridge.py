"""Adapter around the existing GigaWorld action-only inference path."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time

import numpy as np


def _load_inference_module(project_root: Path):
    script = project_root / "scripts" / "inference_openloop.py"
    if not script.is_file():
        raise FileNotFoundError(f"Missing GigaWorld inference script: {script}")
    name = "sh_infer_gigaworld_inference"
    # The inference snapshot keeps its third-party packages beside the model
    # code.  Add those roots before executing the module, so the adapter works
    # from any current working directory and does not import a different
    # GigaWorld checkout that happens to be installed globally.
    roots = [
        project_root,
        project_root / "third_party" / "giga-datasets",
        project_root / "third_party" / "giga-models",
        project_root / "third_party" / "giga-train",
    ]
    for root in reversed(roots):
        if root.is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
    import os
    os.environ.setdefault("GIGA_MODELS_LIGHT_IMPORT", "1")
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, script)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load {script}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


class SHPolicy:
    """Load the SH 20,000-step checkpoint and return absolute 48x16 actions."""

    def __init__(self, config: dict):
        import torch

        self.torch = torch
        self.config = config
        model = config["model"]
        self.device = model["device"]
        if not torch.cuda.is_available() and str(self.device).startswith("cuda"):
            raise RuntimeError("CUDA is required for the configured SH GigaWorld policy")
        self.module = _load_inference_module(Path(model["project_root"]))
        self.data_path = str(Path(model["data_path"]).resolve())
        self.policy = self.module.get_policy(
            checkpoint=str(Path(model["checkpoint"]).resolve()),
            base_model=str(Path(model["base_model"]).resolve()),
            norm_stats=str(Path(model["norm_stats"]).resolve()),
            data_paths=[self.data_path],
            data_idx=0,
            device=self.device,
            fixed_t5_path=None,
            model_dtype=model.get("dtype", "bf16"),
            compile_transformer=bool(model.get("compile_transformer", False)),
            sample_seed=int(model.get("seed", 42)),
            num_inference_steps=int(model.get("denoising_steps", 10)),
        )
        self.prompt_embedding = self._load_embedding(Path(model["prompt_embedding"]))
        self.action_horizon = int(self._read_norm_stats(Path(model["norm_stats"])).get("metadata", {}).get("action_horizon", 48))
        if self.action_horizon != 48:
            raise ValueError(f"SH checkpoint must produce a 48-step action chunk, got {self.action_horizon}")

    @staticmethod
    def _read_norm_stats(path: Path):
        import json

        with path.open(encoding="utf-8") as stream:
            return json.load(stream)

    def _load_embedding(self, path: Path):
        import torch

        if not path.is_file():
            raise FileNotFoundError(f"Missing task embedding: {path}")
        if path.suffix.lower() == ".npy":
            embedding = np.load(path, allow_pickle=False)
            tensor = torch.from_numpy(np.asarray(embedding, dtype=np.float32))
        else:
            loaded = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(loaded, dict):
                loaded = loaded.get("t5_embedding", next(iter(loaded.values())))
            tensor = torch.as_tensor(loaded).float()
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        if tensor.shape != (1, 64, 4096) or not torch.isfinite(tensor).all():
            raise ValueError(f"Task embedding must be finite [1,64,4096], got {tuple(tensor.shape)}")
        return tensor

    def predict(self, images: dict, state: np.ndarray):
        import torch

        state = np.asarray(state, dtype=np.float32)
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError("Expected a finite SH model state with shape [16]")
        sample_images = {
            key: torch.from_numpy(np.asarray(images[name], dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
            for key, name in (
                ("observation.images.cam_high", "cam_high"),
                ("observation.images.cam_left_wrist", "cam_left_wrist"),
                ("observation.images.cam_right_wrist", "cam_right_wrist"),
            )
        }
        sample = {
            **sample_images,
            "observation.state": torch.from_numpy(state),
            "prompt_embedding": self.prompt_embedding,
            "prompt": None,
            "_quiet": True,
            "_skip_ref_image_save": True,
        }
        started = time.perf_counter()
        with torch.inference_mode():
            actions = np.asarray(self.policy.inference(sample), dtype=np.float64)
        elapsed = time.perf_counter() - started
        if actions.shape != (48, 16) or not np.isfinite(actions).all():
            raise ValueError(f"GigaWorld returned invalid actions: shape={actions.shape}")
        return actions, elapsed
