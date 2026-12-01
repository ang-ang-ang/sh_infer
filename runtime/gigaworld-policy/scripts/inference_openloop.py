import argparse
import contextlib
import math
import os
import sys
import time
import types

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_THIRD_PARTY_ROOT = os.path.join(_PROJECT_ROOT, "third_party")
_GIGA_ROOT = os.environ.get("WAM_GIGA_ROOT", _THIRD_PARTY_ROOT)
for path in [
    _PROJECT_ROOT,
    os.path.join(_GIGA_ROOT, "giga-datasets"),
    os.path.join(_GIGA_ROOT, "giga-models"),
    os.path.join(_GIGA_ROOT, "giga-train"),
]:
    if path and os.path.isdir(path) and path not in sys.path:
        sys.path.insert(0, path)
os.environ["GIGA_MODELS_LIGHT_IMPORT"] = "1"

# ---------------------------------------------------------------------------
# Default inference paths. Keep empty for the open-source config; pass paths via
# CLI flags or the run_inference_openloop*.sh environment variables.
# ---------------------------------------------------------------------------
DEFAULT_BASE_MODEL = ""
DEFAULT_CHECKPOINT = ""
DEFAULT_NORM_STATS = ""
DEFAULT_DATA_PATHS: list[str] = []
DEFAULT_DATA_IDX = 1
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11411
DEFAULT_DEVICE = "cuda:0"

import copy
import html
import json
import pickle
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import PIL
import regex as re
import torch
import torch.nn.functional as torch_F
from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
from diffusers.image_processor import PipelineImageInput
from diffusers.loaders import WanLoraLoaderMixin
from diffusers.models import AutoencoderKLWan
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from diffusers.utils import is_ftfy_available, is_torch_xla_available, logging
from diffusers.utils.torch_utils import randn_tensor
from diffusers.video_processor import VideoProcessor
from PIL import Image
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPVisionModel, UMT5EncoderModel

from world_action_model.models import CasualWorldActionTransformer, CasualWorldActionTransformer_MoT
from world_action_model.lerobot_schema import canonicalize_sample, delta_mask_from_stats, load_info
from world_action_model.lerobot_episode import rollout_starts
from world_action_model.temporal_ensemble import TemporalActionEnsemble, execution_segment
from giga_models.sockets import RobotInferenceClient, RobotInferenceServer

if is_torch_xla_available():
    import torch_xla.core.xla_model as xm

    XLA_AVAILABLE = True
else:
    XLA_AVAILABLE = False

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

if is_ftfy_available():
    import ftfy


def basic_clean(text):
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text):
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


def prompt_clean(text):
    text = whitespace_clean(basic_clean(text))
    return text


# Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_img2img.retrieve_latents
def retrieve_latents(encoder_output: torch.Tensor, generator: Optional[torch.Generator] = None, sample_mode: str = "sample"):
    if hasattr(encoder_output, "latent_dist") and sample_mode == "sample":
        return encoder_output.latent_dist.sample(generator)
    elif hasattr(encoder_output, "latent_dist") and sample_mode == "argmax":
        return encoder_output.latent_dist.mode()
    elif hasattr(encoder_output, "latents"):
        return encoder_output.latents
    else:
        raise AttributeError("Could not access latents of provided encoder_output")


class WAPipeline(DiffusionPipeline, WanLoraLoaderMixin):
    model_cpu_offload_seq = "text_encoder->image_encoder->transformer->transformer_2->vae"
    _callback_tensor_inputs = ["latents", "prompt_embeds", "negative_prompt_embeds"]
    _optional_components = ["transformer", "transformer_2", "image_encoder", "image_processor"]

    def __init__(
        self,
        tokenizer: AutoTokenizer,
        text_encoder: UMT5EncoderModel,
        vae: AutoencoderKLWan,
        scheduler: FlowMatchEulerDiscreteScheduler,
        image_processor: CLIPImageProcessor = None,
        image_encoder: CLIPVisionModel = None,
        transformer: Union[CasualWorldActionTransformer, CasualWorldActionTransformer_MoT] = None,
        transformer_2: Union[CasualWorldActionTransformer, CasualWorldActionTransformer_MoT] = None,
        boundary_ratio: Optional[float] = None,
        expand_timesteps: bool = False,
    ):
        super().__init__()

        self.register_modules(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            image_encoder=image_encoder,
            transformer=transformer,
            scheduler=scheduler,
            image_processor=image_processor,
            transformer_2=transformer_2,
        )
        self.register_to_config(boundary_ratio=boundary_ratio, expand_timesteps=expand_timesteps)

        self.vae_scale_factor_temporal = self.vae.config.scale_factor_temporal if getattr(self, "vae", None) else 4
        self.vae_scale_factor_spatial = self.vae.config.scale_factor_spatial if getattr(self, "vae", None) else 8
        self.video_processor = VideoProcessor(vae_scale_factor=self.vae_scale_factor_spatial)
        self.image_processor = image_processor
        self.action_scheduler = copy.deepcopy(scheduler)

    def _get_t5_prompt_embeds(
        self,
        prompt: Union[str, List[str]] = None,
        num_videos_per_prompt: int = 1,
        max_sequence_length: int = 512,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        device = device or self._execution_device
        dtype = dtype or self.text_encoder.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        prompt = [prompt_clean(u) for u in prompt]
        batch_size = len(prompt)

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        prompt_embeds = self.text_encoder(text_input_ids.to(device), mask.to(device)).last_hidden_state
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        prompt_embeds = torch.stack([torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))]) for u in prompt_embeds], dim=0)

        # duplicate text embeddings for each generation per prompt, using mps friendly method
        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_videos_per_prompt, seq_len, -1)

        return prompt_embeds

    def encode_image(
        self,
        image: PipelineImageInput,
        device: Optional[torch.device] = None,
    ):
        device = device or self._execution_device
        image = self.image_processor(images=image, return_tensors="pt").to(device)
        image_embeds = self.image_encoder(**image, output_hidden_states=True)
        return image_embeds.hidden_states[-2]

    # Copied from diffusers.pipelines.wan.pipeline_wan.WanPipeline.encode_prompt
    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        do_classifier_free_guidance: bool = True,
        num_videos_per_prompt: int = 1,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        max_sequence_length: int = 226,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        device = device or self._execution_device

        prompt = [prompt] if isinstance(prompt, str) else prompt
        if prompt is not None:
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        if prompt_embeds is None:
            prompt_embeds = self._get_t5_prompt_embeds(
                prompt=prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )

        if do_classifier_free_guidance and negative_prompt_embeds is None:
            negative_prompt = negative_prompt or ""
            negative_prompt = batch_size * [negative_prompt] if isinstance(negative_prompt, str) else negative_prompt

            if prompt is not None and type(prompt) is not type(negative_prompt):
                raise TypeError(f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} !=" f" {type(prompt)}.")
            elif batch_size != len(negative_prompt):
                raise ValueError(
                    f"`negative_prompt`: {negative_prompt} has batch size {len(negative_prompt)}, but `prompt`:"
                    f" {prompt} has batch size {batch_size}. Please make sure that passed `negative_prompt` matches"
                    " the batch size of `prompt`."
                )

            negative_prompt_embeds = self._get_t5_prompt_embeds(
                prompt=negative_prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )

        return prompt_embeds, negative_prompt_embeds

    def check_inputs(
        self,
        prompt,
        negative_prompt,
        image,
        height,
        width,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        image_embeds=None,
        callback_on_step_end_tensor_inputs=None,
        guidance_scale_2=None,
    ):
        if image is not None and image_embeds is not None:
            raise ValueError(
                f"Cannot forward both `image`: {image} and `image_embeds`: {image_embeds}. Please make sure to" " only forward one of the two."
            )
        if image is None and image_embeds is None:
            raise ValueError("Provide either `image` or `prompt_embeds`. Cannot leave both `image` and `image_embeds` undefined.")
        if image is not None and not isinstance(image, torch.Tensor) and not isinstance(image, PIL.Image.Image):
            raise ValueError(f"`image` has to be of type `torch.Tensor` or `PIL.Image.Image` but is {type(image)}")
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 16 but are {height} and {width}.")

        if callback_on_step_end_tensor_inputs is not None and not all(k in self._callback_tensor_inputs for k in callback_on_step_end_tensor_inputs):
            raise ValueError(
                f"`callback_on_step_end_tensor_inputs` has to be in {self._callback_tensor_inputs}, but found {[k for k in callback_on_step_end_tensor_inputs if k not in self._callback_tensor_inputs]}"
            )

        if prompt is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt`: {prompt} and `prompt_embeds`: {prompt_embeds}. Please make sure to" " only forward one of the two."
            )
        elif negative_prompt is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `negative_prompt`: {negative_prompt} and `negative_prompt_embeds`: {negative_prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif prompt is None and prompt_embeds is None:
            raise ValueError("Provide either `prompt` or `prompt_embeds`. Cannot leave both `prompt` and `prompt_embeds` undefined.")
        elif prompt is not None and (not isinstance(prompt, str) and not isinstance(prompt, list)):
            raise ValueError(f"`prompt` has to be of type `str` or `list` but is {type(prompt)}")
        elif negative_prompt is not None and (not isinstance(negative_prompt, str) and not isinstance(negative_prompt, list)):
            raise ValueError(f"`negative_prompt` has to be of type `str` or `list` but is {type(negative_prompt)}")

        if self.config.boundary_ratio is None and guidance_scale_2 is not None:
            raise ValueError("`guidance_scale_2` is only supported when the pipeline's `boundary_ratio` is not None.")

        if self.config.boundary_ratio is not None and image_embeds is not None:
            raise ValueError("Cannot forward `image_embeds` when the pipeline's `boundary_ratio` is not configured.")

    def prepare_latents(
        self,
        image: PipelineImageInput,
        batch_size: int,
        num_channels_latents: int = 16,
        height: int = 480,
        width: int = 832,
        num_frames: int = 81,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        last_image: Optional[torch.Tensor] = None,
        action_chunk: Optional[torch.Tensor] = None,
        action_dim: Optional[int] = 14,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        num_latent_frames = (num_frames - 1) // self.vae_scale_factor_temporal + 1
        latent_height = height // self.vae_scale_factor_spatial
        latent_width = width // self.vae_scale_factor_spatial

        shape = (batch_size, num_channels_latents, num_latent_frames, latent_height, latent_width)
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
            action_shape = (batch_size, action_chunk, action_dim)
            action = randn_tensor(action_shape, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device=device, dtype=dtype)

        image = image.unsqueeze(2)  # [batch_size, channels, 1, height, width]

        if self.config.expand_timesteps:
            video_condition = image

        elif last_image is None:
            video_condition = torch.cat([image, image.new_zeros(image.shape[0], image.shape[1], num_frames - 1, height, width)], dim=2)
        else:
            last_image = last_image.unsqueeze(2)
            video_condition = torch.cat(
                [image, image.new_zeros(image.shape[0], image.shape[1], num_frames - 2, height, width), last_image],
                dim=2,
            )
        video_condition = video_condition.to(device=device, dtype=self.vae.dtype)

        latents_mean = torch.tensor(self.vae.config.latents_mean).view(1, self.vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
        latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)

        if isinstance(generator, list):
            latent_condition = [retrieve_latents(self.vae.encode(video_condition), sample_mode="argmax") for _ in generator]
            latent_condition = torch.cat(latent_condition)
        else:
            latent_condition = retrieve_latents(self.vae.encode(video_condition), sample_mode="argmax")
            latent_condition = latent_condition.repeat(batch_size, 1, 1, 1, 1)

        latent_condition = latent_condition.to(dtype)
        latent_condition = (latent_condition - latents_mean) * latents_std

        if self.config.expand_timesteps:
            first_frame_mask = torch.ones(1, 1, num_latent_frames, latent_height, latent_width, dtype=dtype, device=device)
            first_frame_mask[:, :, 0] = 0
            return latents, latent_condition, first_frame_mask, action

        mask_lat_size = torch.ones(batch_size, 1, num_frames, latent_height, latent_width)

        if last_image is None:
            mask_lat_size[:, :, list(range(1, num_frames))] = 0
        else:
            mask_lat_size[:, :, list(range(1, num_frames - 1))] = 0
        first_frame_mask = mask_lat_size[:, :, 0:1]
        first_frame_mask = torch.repeat_interleave(first_frame_mask, dim=2, repeats=self.vae_scale_factor_temporal)
        mask_lat_size = torch.concat([first_frame_mask, mask_lat_size[:, :, 1:, :]], dim=2)
        mask_lat_size = mask_lat_size.view(batch_size, -1, self.vae_scale_factor_temporal, latent_height, latent_width)
        mask_lat_size = mask_lat_size.transpose(1, 2)
        mask_lat_size = mask_lat_size.to(latent_condition.device)

        return latents, torch.concat([mask_lat_size, latent_condition], dim=1)

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def do_classifier_free_guidance(self):
        return self._guidance_scale > 1

    @property
    def num_timesteps(self):
        return self._num_timesteps

    @property
    def current_timestep(self):
        return self._current_timestep

    @property
    def interrupt(self):
        return self._interrupt

    @property
    def attention_kwargs(self):
        return self._attention_kwargs

    @torch.no_grad()
    def __call__(
        self,
        image: PipelineImageInput,
        action_chunk: int,
        state: Optional[torch.Tensor] = None,
        prompt: Union[str, List[str]] = None,
        negative_prompt: Union[str, List[str]] = None,
        height: int = 480,
        width: int = 832,
        num_frames: int = 81,
        num_inference_steps: int = 50,
        guidance_scale: float = 5.0,
        guidance_scale_2: Optional[float] = None,
        num_videos_per_prompt: Optional[int] = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        image_embeds: Optional[torch.Tensor] = None,
        last_image: Optional[torch.Tensor] = None,
        output_type: Optional[str] = "np",
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end: Optional[Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 512,
        action_dim: int = 32,
    ):
        if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
            callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(
            prompt,
            negative_prompt,
            image,
            height,
            width,
            prompt_embeds,
            negative_prompt_embeds,
            image_embeds,
            callback_on_step_end_tensor_inputs,
            guidance_scale_2,
        )

        if num_frames % self.vae_scale_factor_temporal != 1:
            logger.warning(f"`num_frames - 1` has to be divisible by {self.vae_scale_factor_temporal}. Rounding to the nearest number.")
            num_frames = num_frames // self.vae_scale_factor_temporal * self.vae_scale_factor_temporal + 1
        num_frames = max(num_frames, 1)

        if self.config.boundary_ratio is not None and guidance_scale_2 is None:
            guidance_scale_2 = guidance_scale

        self._guidance_scale = guidance_scale
        self._guidance_scale_2 = guidance_scale_2
        self._attention_kwargs = attention_kwargs
        self._current_timestep = None
        self._interrupt = False

        device = self._execution_device

        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        # 3. Encode input prompt
        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt=prompt,
            negative_prompt=negative_prompt,
            do_classifier_free_guidance=self.do_classifier_free_guidance,
            num_videos_per_prompt=num_videos_per_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            max_sequence_length=max_sequence_length,
            device=device,
        )
        # Encode image embedding
        transformer_dtype = self.transformer.dtype if self.transformer is not None else self.transformer_2.dtype
        prompt_embeds = prompt_embeds.to(transformer_dtype)
        if negative_prompt_embeds is not None:
            negative_prompt_embeds = negative_prompt_embeds.to(transformer_dtype)

        # only wan 2.1 i2v transformer accepts image_embeds
        if self.transformer is not None and self.transformer.config.image_dim is not None:
            if image_embeds is None:
                if last_image is None:
                    image_embeds = self.encode_image(image, device)
                else:
                    image_embeds = self.encode_image([image, last_image], device)
            image_embeds = image_embeds.repeat(batch_size, 1, 1)
            image_embeds = image_embeds.to(transformer_dtype)

        # 4. Prepare timesteps
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps
        self.action_scheduler.set_timesteps(num_inference_steps, device=device)
        action_timesteps = self.action_scheduler.timesteps
        assert torch.all(timesteps == action_timesteps)

        # 5. Prepare latent variables
        num_channels_latents = self.vae.config.z_dim
        image = self.video_processor.preprocess(image, height=height, width=width).to(device, dtype=torch.float32)
        if last_image is not None:
            last_image = self.video_processor.preprocess(last_image, height=height, width=width).to(device, dtype=torch.float32)
        state = state.unsqueeze(0).to(device=device, dtype=self.dtype)
        latents_outputs = self.prepare_latents(
            image,
            batch_size * num_videos_per_prompt,
            num_channels_latents,
            height,
            width,
            num_frames,
            torch.float32,
            device,
            generator,
            latents,
            last_image,
            action_chunk,
            action_dim=action_dim,
        )
        if self.config.expand_timesteps:
            # wan 2.2 5b i2v use firt_frame_mask to mask timesteps
            latents, condition, first_frame_mask, action = latents_outputs
        else:
            latents, condition = latents_outputs

        # 6. Denoising loop
        action = action.to(dtype=transformer_dtype, device=device)
        num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
        self._num_timesteps = len(timesteps)

        if self.config.boundary_ratio is not None:
            boundary_timestep = self.config.boundary_ratio * self.scheduler.config.num_train_timesteps
        else:
            boundary_timestep = None

        if not self.config.expand_timesteps:
            raise NotImplementedError("The action-only fast path expects expand_timesteps=True.")
        num_state_tokens = state.shape[1]
        num_action_tokens = action.shape[1]
        ref_latents_for_action = condition[:, :, :1].to(transformer_dtype)
        empty_noisy_latents_for_action = condition[:, :, 1:1].to(transformer_dtype)
        frame_per_tokens = first_frame_mask.shape[-1] * first_frame_mask.shape[-2] // 4
        num_latent_tokens = frame_per_tokens * first_frame_mask.shape[2]
        num_clean_latent_tokens = frame_per_tokens
        action_timestep_template = torch.zeros(
            1,
            num_state_tokens + num_action_tokens + num_latent_tokens,
            device=ref_latents_for_action.device,
            dtype=ref_latents_for_action.dtype,
        )
        action_noise_t_index = num_state_tokens + num_clean_latent_tokens

        cache_models = [self.transformer]
        if getattr(self, "transformer_2", None) is not None:
            cache_models.append(self.transformer_2)
        old_action_only_prefix_cache_enabled = [
            getattr(model, "_enable_action_only_prefix_cache", False) for model in cache_models
        ]
        for model in cache_models:
            model._enable_action_only_prefix_cache = True
            if hasattr(model, "reset_action_only_prefix_cache"):
                model.reset_action_only_prefix_cache()

        try:
            with self.progress_bar(total=len(timesteps)) as progress_bar:
                for i, t in enumerate(timesteps):
                    if self.interrupt:
                        continue

                    self._current_timestep = t

                    if boundary_timestep is None or t >= boundary_timestep:
                        # wan2.1 or high-noise stage in wan2.2
                        current_model = self.transformer
                        current_guidance_scale = guidance_scale
                    else:
                        # low-noise stage in wan2.2
                        current_model = self.transformer_2
                        current_guidance_scale = guidance_scale_2

                    timestep = action_timestep_template.clone()
                    timestep[:, action_noise_t_index:] = t.to(timestep.dtype)

                    skip_cache_context = (
                        getattr(current_model, "_enable_action_only_prefix_cache", False)
                        and getattr(self, "_skip_action_only_cache_context", True)
                        and not self.do_classifier_free_guidance
                    )
                    cache_context = (
                        contextlib.nullcontext()
                        if skip_cache_context
                        else current_model.cache_context("cond")
                    )
                    with cache_context:
                        if getattr(self, "_torch_compile_mark_step", False):
                            mark_step = getattr(getattr(torch, "compiler", None), "cudagraph_mark_step_begin", None)
                            if mark_step is not None:
                                mark_step()

                        action_pred = current_model(
                            ref_latents=ref_latents_for_action,
                            noisy_latents=empty_noisy_latents_for_action,
                            timestep=timestep,
                            encoder_hidden_states=prompt_embeds,
                            return_dict=False,
                            action=action,
                            state=state,
                            action_only=True,
                        )

                    if self.do_classifier_free_guidance:
                        with current_model.cache_context("uncond"):
                            noise_uncond = current_model(
                                hidden_states=latent_model_input,
                                timestep=timestep,
                                encoder_hidden_states=negative_prompt_embeds,
                                encoder_hidden_states_image=image_embeds,
                                attention_kwargs=attention_kwargs,
                                return_dict=False,
                                action=action,
                                action_only=True,
                            )
                            noise_pred = noise_uncond + current_guidance_scale * (noise_pred - noise_uncond)

                    # compute the previous noisy sample x_t -> x_t-1
                    action = self.action_scheduler.step(action_pred, t, action, return_dict=False)[0]

                    if callback_on_step_end is not None:
                        callback_kwargs = {}
                        for k in callback_on_step_end_tensor_inputs:
                            callback_kwargs[k] = locals()[k]
                        callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                        latents = callback_outputs.pop("latents", latents)
                        prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                        negative_prompt_embeds = callback_outputs.pop("negative_prompt_embeds", negative_prompt_embeds)

                    # call the callback, if provided
                    if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                        progress_bar.update()

                    if XLA_AVAILABLE:
                        xm.mark_step()
        finally:
            for model, old_enabled in zip(cache_models, old_action_only_prefix_cache_enabled):
                model._enable_action_only_prefix_cache = old_enabled
                if hasattr(model, "reset_action_only_prefix_cache"):
                    model.reset_action_only_prefix_cache()

        if not return_dict:
            return action


from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F


def process_images(input_images, dst_width, dst_height):
    height = input_images.height
    width = input_images.width
    if float(dst_height) / height < float(dst_width) / width:
        new_height = int(round(float(dst_width) / width * height))
        new_width = dst_width
    else:
        new_height = dst_height
        new_width = int(round(float(dst_height) / height * width))
    input_images = F.resize(input_images, (new_height, new_width), InterpolationMode.BILINEAR)
    # center crop
    x1 = (new_width - dst_width) // 2
    y1 = (new_height - dst_height) // 2
    input_images = F.crop(input_images, y1, x1, dst_height, dst_width)
    return input_images

def get_ref_image_3views(images, dst_size, layout="tshape"):
    dst_width, dst_height = dst_size
    img_front, img_left, img_right = images

    if layout == "tshape":
        top_h = dst_height//2
        bottom_h = dst_height - top_h
        left_w = dst_width // 2
        right_w = dst_width - left_w

        cam_high = process_images(img_front, dst_width=dst_width, dst_height=top_h)
        cam_left = process_images(img_left, dst_width=left_w, dst_height=bottom_h)
        cam_right = process_images(img_right, dst_width=right_w, dst_height=bottom_h)
        out = Image.new("RGB", (dst_width, dst_height))
        out.paste(cam_high, (0, 0))
        out.paste(cam_left, (0, top_h))
        out.paste(cam_right, (left_w, top_h))
    elif layout in {"horizontal"}:
        target_h = int(img_front.height)
        target_w = int(img_front.width)
        img_front_r = F.resize(img_front, (target_h, target_w), InterpolationMode.BILINEAR)
        img_left_r = F.resize(img_left, (target_h, target_w), InterpolationMode.BILINEAR)
        img_right_r = F.resize(img_right, (target_h, target_w), InterpolationMode.BILINEAR)

        out = Image.new("RGB", (target_w * 3, target_h))
        out.paste(img_front_r, (0, 0))
        out.paste(img_left_r, (target_w, 0))
        out.paste(img_right_r, (target_w * 2, 0))
        out = F.resize(out, (dst_height, dst_width), InterpolationMode.BILINEAR)
    else:
        raise ValueError(f"Unknown layout: {layout}")
    return out


def _require_nonempty_path(value: str | None, name: str) -> str:
    if value is None or str(value).strip() == "":
        raise ValueError(f"{name} must be set")
    return str(value)


def _resolve_data_paths(data_paths: list[str] | None) -> list[str]:
    if data_paths is None:
        data_paths = DEFAULT_DATA_PATHS
    data_paths = [path for path in data_paths if str(path).strip()]
    if not data_paths:
        raise ValueError("--data-path must be set at least once")
    return data_paths

def get_task_dir_from_checkpoint(checkpoint: str) -> str:
    """Resolve experiment task dir from checkpoint path under .../<task>/models/..."""
    checkpoint_path = os.path.abspath(checkpoint)
    if os.path.isfile(checkpoint_path):
        checkpoint_path = os.path.dirname(checkpoint_path)

    parts = checkpoint_path.split(os.sep)
    if "models" in parts:
        models_idx = parts.index("models")
        return os.sep.join(parts[:models_idx])

    return os.path.abspath(os.path.join(checkpoint_path, os.pardir, os.pardir))


def get_step_subdir_from_checkpoint(checkpoint: str) -> str:
    """Extract step subdir name like step_50000 from checkpoint path."""
    checkpoint_path = os.path.abspath(checkpoint)
    if os.path.isfile(checkpoint_path):
        checkpoint_path = os.path.dirname(checkpoint_path)

    for part in reversed(checkpoint_path.split(os.sep)):
        match = re.match(r"checkpoint_.*_step_(\d+)$", part)
        if match:
            return f"step_{match.group(1)}"
        match = re.match(r"step_(\d+)$", part)
        if match:
            return f"step_{match.group(1)}"

    return os.path.basename(checkpoint_path)


def get_output_dirs_from_checkpoint(checkpoint: str) -> Tuple[str, str]:
    task_dir = get_task_dir_from_checkpoint(checkpoint)
    step_subdir = get_step_subdir_from_checkpoint(checkpoint)
    save_dir = os.path.join(task_dir, "open_loopresults", step_subdir)
    ref_image_save_dir = os.path.join(task_dir, "visualization", step_subdir)
    return save_dir, ref_image_save_dir


def load_fixed_prompt_embedding(t5_path: str, device: str) -> torch.Tensor:
    t5 = torch.load(t5_path, map_location="cpu")
    if isinstance(t5, dict):
        t5 = t5.get("t5_embedding", next(iter(t5.values())))
    t5 = t5.float()

    if t5.ndim == 2:
        t5 = t5[:64]
        if t5.shape[0] < 64:
            t5 = torch_F.pad(t5, (0, 0, 0, 64 - t5.shape[0]), value=0.0)
        t5 = t5.unsqueeze(0)
    elif t5.ndim == 3:
        t5 = t5[:, :64]
        if t5.shape[1] < 64:
            t5 = torch_F.pad(t5, (0, 0, 0, 64 - t5.shape[1]), value=0.0)
    else:
        raise ValueError(f"Unsupported T5 embedding shape from {t5_path}: {tuple(t5.shape)}")

    return t5.to(device)


def resolve_torch_dtype(dtype_name):
    if dtype_name is None:
        return None
    if isinstance(dtype_name, torch.dtype):
        return dtype_name
    normalized = str(dtype_name).lower().replace("torch.", "")
    aliases = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "float": torch.float32,
    }
    if normalized not in aliases:
        raise ValueError(f"Unsupported model dtype: {dtype_name}")
    return aliases[normalized]



def compile_policy_action_blocks(policy, mode="reduce-overhead", fullgraph=False, scope="action-blocks"):
    if not hasattr(torch, "compile"):
        raise RuntimeError("This PyTorch build does not provide torch.compile")

    compiled = []
    for name in ("transformer", "transformer_2"):
        module = getattr(policy, name, None)
        if module is None:
            continue
        if scope == "action-stack":
            fn = getattr(module, "forward_action_stack_with_prefix_cache", None)
            if fn is None:
                continue
            module._compiled_forward_action_stack_with_prefix_cache = torch.compile(
                fn, mode=mode, fullgraph=fullgraph
            )
            compiled.append(f"{name}.forward_action_stack_with_prefix_cache")
            continue

        blocks = getattr(module, "blocks", None)
        if blocks is None:
            continue
        compiled_count = 0
        for block in blocks:
            fn = getattr(block, "forward_action_with_prefix_cache", None)
            if fn is None:
                continue
            block.forward_action_with_prefix_cache = torch.compile(fn, mode=mode, fullgraph=fullgraph)
            compiled_count += 1
        if compiled_count:
            compiled.append(f"{name}.blocks.forward_action_with_prefix_cache[{compiled_count}]")
    policy._torch_compile_mark_step = bool(compiled)
    return compiled


def get_policy(
    checkpoint=DEFAULT_CHECKPOINT,
    base_model=DEFAULT_BASE_MODEL,
    norm_stats=DEFAULT_NORM_STATS,
    data_paths=None,
    data_idx=DEFAULT_DATA_IDX,
    device=DEFAULT_DEVICE,
    fixed_t5_path=None,
    model_dtype="bf16",
    compile_transformer=True,
    compile_mode="reduce-overhead",
    compile_fullgraph=False,
    compile_scope="action-blocks",
    sample_seed=42,
    num_inference_steps=10,
):
    checkpoint = _require_nonempty_path(checkpoint, "--checkpoint")
    base_model = _require_nonempty_path(base_model, "--base-model")
    norm_stats = _require_nonempty_path(norm_stats, "--norm-stats")
    data_paths = _resolve_data_paths(data_paths)

    _, ref_image_save_dir = get_output_dirs_from_checkpoint(checkpoint)
    os.makedirs(ref_image_save_dir, exist_ok=True)
    print(f"Saving ref images to: {ref_image_save_dir}")

    if device.startswith("cuda"):
        torch.cuda.set_device(device)

    torch_dtype = resolve_torch_dtype(model_dtype)
    print(f"Loading base model from: {base_model}")
    print(f"Loading checkpoint from: {checkpoint}")
    print(f"Loading model dtype: {torch_dtype}")
    vae = AutoencoderKLWan.from_pretrained(base_model, subfolder="vae", torch_dtype=torch_dtype)
    transformer = CasualWorldActionTransformer_MoT.from_pretrained(checkpoint, torch_dtype=torch_dtype)
    transformer.eval()
    scheduler = FlowMatchEulerDiscreteScheduler(shift=5.0)
    # The robot server always supplies a cached WAN-T5 embedding and the policy
    # config has image_dim=None. Loading the base Diffusers pipeline would also
    # materialize its 5B video transformer and UMT5 text encoder even though this
    # action-only path never calls them. Construct the minimal pipeline instead.
    pipe = WAPipeline(
        tokenizer=None,
        text_encoder=None,
        vae=vae,
        scheduler=scheduler,
        image_processor=None,
        image_encoder=None,
        transformer=transformer,
        transformer_2=None,
        boundary_ratio=None,
        expand_timesteps=True,
    )
    pipe.to(device=device, dtype=torch_dtype)
    pipe._model_dtype_name = str(torch_dtype)
    if compile_transformer:
        print(
            f"Compiling action-only MoT blocks with torch.compile(mode={compile_mode!r}, "
            f"scope={compile_scope!r}, fullgraph={compile_fullgraph})"
        )
        compiled_modules = compile_policy_action_blocks(
            pipe, mode=compile_mode, fullgraph=compile_fullgraph, scope=compile_scope
        )
        print(f"Compiled modules: {compiled_modules}")

    print(f"Loading norm stats from: {norm_stats}")
    with open(norm_stats, "r") as f:
        stats_dict = json.load(f)

    dst_size = (320, 384)
    action_chunk = int(stats_dict.get("metadata", {}).get(
        "action_horizon", os.environ.get("GWP_ACTION_HORIZON", "48")
    ))
    if action_chunk <= 0:
        raise ValueError(f"Invalid action horizon in norm stats: {action_chunk}")
    guidance_scale = 0.0
    num_inference_steps = int(num_inference_steps)
    if num_inference_steps <= 0:
        raise ValueError("num_inference_steps must be positive")

    f1_action_dim = 16
    model_action_dim = int(transformer.config.in_action_channels)
    if model_action_dim != f1_action_dim or int(transformer.config.out_action_channels) != f1_action_dim:
        raise ValueError(f"F1 adapter requires a 16D policy checkpoint, got {model_action_dim}D")
    f1_delta_mask = np.asarray(delta_mask_from_stats(stats_dict, load_info(data_paths[0]) if data_paths else None))
    state_min = torch.tensor(stats_dict['norm_stats']['observation.state']['q01'])[..., :f1_action_dim].to(device=device)
    state_max = torch.tensor(stats_dict['norm_stats']['observation.state']['q99'])[..., :f1_action_dim].to(device=device)

    delta_min = torch.tensor(stats_dict['norm_stats']['action']['q01'][:f1_action_dim])[..., :f1_action_dim].to(device=device)
    delta_max = torch.tensor(stats_dict['norm_stats']['action']['q99'][:f1_action_dim])[..., :f1_action_dim].to(device=device)
    eps = 1e-8
    state_range = (state_max - state_min).clamp_min(eps)
    delta_range = (delta_max - delta_min).clamp_min(eps)

    if fixed_t5_path is None and data_paths:
        fixed_t5_path = os.path.join(data_paths[0], "t5_embedding", f"episode_{int(data_idx):06d}.pt")

    fixed_prompt_embedding = None
    if fixed_t5_path:
        if not os.path.isfile(fixed_t5_path):
            print(f"Fixed T5 embedding not found, requests must provide prompt_embedding or prompt: {fixed_t5_path}")
        else:
            fixed_prompt_embedding = load_fixed_prompt_embedding(fixed_t5_path, device)
            print(f"Loaded fixed T5 embedding from: {fixed_t5_path}, shape={tuple(fixed_prompt_embedding.shape)}")

    def inference(self, data):
        data = canonicalize_sample(data)
        images = {
            'observation.images.cam_high': data['observation.images.cam_high'],  # 3 H W, tensor float64
            'observation.images.cam_left_wrist': data['observation.images.cam_left_wrist'],  # 3 H W, tensor float64
            'observation.images.cam_right_wrist': data['observation.images.cam_right_wrist'],  # 3 H W, tensor float64
        }

        state = data['observation.state'].to(device)

        pil_images = [
            PIL.Image.fromarray((images['observation.images.cam_high'].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)),
            PIL.Image.fromarray((images['observation.images.cam_left_wrist'].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)),
            PIL.Image.fromarray((images['observation.images.cam_right_wrist'].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)),
        ]
        ref_image = get_ref_image_3views(pil_images, dst_size)

        state = state[..., :f1_action_dim]

        chunk_idx = data.get("chunk_idx", 0)
        request_seed = data.get("sample_seed", sample_seed)
        inference_generator = None
        if request_seed is not None:
            inference_generator = torch.Generator(device=torch.device(device))
            inference_generator.manual_seed(int(request_seed))
        quiet = bool(data.get("_quiet", False))
        if not data.get("_skip_ref_image_save", False):
            episode_idx = data.get("episode_idx", data_idx)
            ref_episode_dir = os.path.join(ref_image_save_dir, f"episode_{int(episode_idx)}")
            os.makedirs(ref_episode_dir, exist_ok=True)
            ref_image.save(os.path.join(ref_episode_dir, f"chunk_{chunk_idx:04d}.png"))
        eps = 1e-8
        norm_state = ((state - state_min) / state_range) * 2 - 1

        norm_state = norm_state.to(device)
        if norm_state.ndim == 1:
            norm_state = norm_state.unsqueeze(0)
        prompt_embedding = data.get('prompt_embedding', None)
        prompt = data.get('prompt', None)
        if prompt_embedding is None and prompt is None:
            prompt_embedding = fixed_prompt_embedding
        if prompt_embedding is None and prompt is None:
            raise ValueError("Request did not include prompt_embedding or prompt, and no fixed T5 embedding was loaded.")
        if prompt_embedding is not None:
            prompt_embedding = prompt_embedding.to(device)
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize(torch.device(device))
        model_start_time = time.perf_counter()
        pred_action = pipe(
            height=dst_size[1],
            width=dst_size[0],
            action_chunk=action_chunk,
            state=norm_state,
            num_frames=5,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            image=ref_image,
            return_dict=False,
            prompt_embeds=prompt_embedding,
            prompt=prompt,
            action_dim=model_action_dim,
            generator=inference_generator,
        )
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize(torch.device(device))
        model_end_time = time.perf_counter()
        self._last_model_inference_s = model_end_time - model_start_time
        if not quiet:
            print(f"Model inference time: {self._last_model_inference_s:.6f} seconds", flush=True)

        pred_action = pred_action[..., :f1_action_dim]
        pred_action = ((pred_action + 1) / 2) * delta_range + delta_min
        pred_action = pred_action.cpu().numpy()
        pred_action = pred_action[0] + state.repeat(action_chunk, 1).cpu().numpy() * f1_delta_mask
        return pred_action

    pipe.inference = types.MethodType(inference, pipe)
    return pipe


def load_lerobot_v3_episode(root, episode_index, action_dim=16, fps_default=30):
    from world_action_model.lerobot_episode import load_episode
    return load_episode(root, episode_index, action_dim=action_dim, fps_default=fps_default)


def inference_client(
    checkpoint=DEFAULT_CHECKPOINT,
    data_paths=None,
    data_idx=DEFAULT_DATA_IDX,
    host=DEFAULT_HOST,
    port=DEFAULT_PORT,
    replan_steps=None,
    sample_seed=42,
    max_chunks=None,
    norm_stats=None,
    temporal_ensemble=False,
    ensemble_decay=10.0,
):
    checkpoint = _require_nonempty_path(checkpoint, "--checkpoint")
    data_paths = _resolve_data_paths(data_paths)
    save_dir, _ = get_output_dirs_from_checkpoint(checkpoint)

    with open(norm_stats or DEFAULT_NORM_STATS, encoding="utf-8") as stream:
        action_chunk = int(json.load(stream).get("metadata", {}).get("action_horizon", 48))
    if action_chunk <= 0:
        raise ValueError(f"Invalid action horizon: {action_chunk}")
    replan = action_chunk if replan_steps is None else int(replan_steps)
    if not 1 <= replan <= action_chunk:
        raise ValueError(f'replan_steps must be in [1, {action_chunk}]')
    if temporal_ensemble and (not np.isfinite(ensemble_decay) or ensemble_decay <= 0):
        raise ValueError("ensemble_decay must be positive when temporal_ensemble is enabled")
    print(f"Replan steps: {replan} (action_chunk={action_chunk})")

    root = data_paths[0] if isinstance(data_paths, list) else data_paths
    if len(data_paths) != 1:
        raise ValueError("Open-loop evaluation accepts one dataset root at a time")
    if norm_stats:
        with open(norm_stats, encoding="utf-8") as stream:
            evaluation_delta_mask = np.asarray(delta_mask_from_stats(json.load(stream), load_info(root)))
    else:
        from world_action_model.lerobot_schema import default_delta_mask
        evaluation_delta_mask = np.asarray(default_delta_mask(load_info(root)))
    id = data_idx
    print(f"Loading LeRobot v3.0 episode from: {root} (episode index={id})")
    (
        front_view_images,
        left_view_images,
        right_view_images,
        all_state,
        all_action,
        episode_t5_embedding,
        episode_task,
    ) = load_lerobot_v3_episode(root, id)
    print(
        f"Episode {id}: task='{episode_task}', frames={len(front_view_images)}, "
        f"state={all_state.shape}, action={all_action.shape}"
    )
    starts = rollout_starts(len(front_view_images), action_chunk, replan)
    if max_chunks is not None:
        if max_chunks <= 0:
            raise ValueError("max_chunks must be positive")
        starts = starts[:max_chunks]
    rollout_num = len(starts)
    all_pred_actions = []
    all_gt_actions = []
    all_gt_delta = []
    all_pred_delta = []
    all_mse = []
    all_mse_per_dim = []
    ensemble = TemporalActionEnsemble(action_chunk, ensemble_decay) if temporal_ensemble else None
    pipe = RobotInferenceClient(host=host, port=port)

    os.makedirs(save_dir, exist_ok=True)
    print(f"Saving open-loop results to: {save_dir}")

    def save_action_as_plot(gt_action, pred_action, save_path):
        T = gt_action.shape[0]
        import matplotlib.pyplot as plt

        columns = 4
        rows = int(math.ceil(gt_action.shape[1] / columns))
        plt.figure(figsize=(20, 2.5 * rows))
        for i in range(gt_action.shape[1]):
            plt.subplot(rows, columns, i + 1)
            plt.plot(range(T), gt_action[:, i], label='gt')
            plt.plot(range(T), pred_action[:, i], label='pred')
            plt.title(f'Action Dimension {i}')
            plt.xlabel('Frame')
            plt.ylabel('Value')
            plt.legend()
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

    from einops import rearrange
    from tqdm import tqdm

    for chunk_number, i in enumerate(tqdm(starts)):
        print(f"Processing rollout {i//replan + 1}/{rollout_num}")
        start_frame = i
        end_frame = i + action_chunk
        state = all_state[start_frame][:16]
        state = torch.from_numpy(state).float().unsqueeze(0)
        gt_action = all_action[start_frame:end_frame,:16].copy()

        img_front = front_view_images[start_frame]
        img_left = left_view_images[start_frame]
        img_right = right_view_images[start_frame]

        img_front = np.array(img_front) / 255.0
        img_left = np.array(img_left) / 255.0
        img_right = np.array(img_right) / 255.0

        camera_high_chw = rearrange(img_front, 'h w c -> c h w')
        camera_left_chw = rearrange(img_left, 'h w c -> c h w')
        camera_right_chw = rearrange(img_right, 'h w c -> c h w')
        prompt_embedding = episode_t5_embedding[:64]
        prompt_embedding = torch_F.pad(prompt_embedding, (0, 0, 0, 64 - prompt_embedding.shape[0]), value=0.0)[None]
        observation = {
            'observation.state': state,
            'observation.images.cam_high': torch.from_numpy(camera_high_chw),
            'observation.images.cam_left_wrist': torch.from_numpy(camera_left_chw),
            'observation.images.cam_right_wrist': torch.from_numpy(camera_right_chw),
            'prompt_embedding': prompt_embedding,
            'chunk_idx': i,
            'episode_idx': id,
            # Keep diffusion noise identical across checkpoint evaluations.
            'sample_seed': None if sample_seed is None else int(sample_seed) + int(id) * 100_000 + int(i),
        }

        pred_action = pipe.inference(observation)
        pred_action = np.asarray(pred_action)
        if pred_action.shape != (action_chunk, all_action.shape[-1]) or not np.isfinite(pred_action).all():
            raise ValueError(f"Invalid predicted actions at frame {i}: shape={pred_action.shape}")

        # Per-chunk metrics/plots use the full predicted horizon.
        chunk_mse = np.mean((pred_action[:len(gt_action)] - gt_action) ** 2)
        chunk_mse_per_dim = np.mean((pred_action[:len(gt_action)] - gt_action) ** 2, axis=0)
        all_mse.append(chunk_mse)
        all_mse_per_dim.append(chunk_mse_per_dim)
        print(f"[chunk {i:04d}] action MSE: {chunk_mse:.6f}, per dim: {chunk_mse_per_dim}")

        # Aggregate every evaluated frame once, including the final window.
        exec_pred = execution_segment(i, pred_action, len(all_action), replan, ensemble)
        take = len(exec_pred)
        exec_gt = gt_action[:take]
        all_pred_actions.append(exec_pred)
        all_gt_actions.append(exec_gt)

        exec_state = state.repeat(exec_gt.shape[0], 1).cpu().numpy()
        all_gt_delta.append(exec_gt - exec_state * evaluation_delta_mask)
        all_pred_delta.append(exec_pred - exec_state * evaluation_delta_mask)

        chunk_save_dir = os.path.join(save_dir, 'all', f'episode_{id}', f'chunk_{i:04d}')
        os.makedirs(chunk_save_dir, exist_ok=True)
        save_action_as_plot(gt_action, pred_action[:len(gt_action)], os.path.join(chunk_save_dir, 'action_plot.png'))
        gt_delta_full = gt_action - state.repeat(len(gt_action), 1).cpu().numpy() * evaluation_delta_mask
        pred_delta_full = pred_action - state.repeat(action_chunk, 1).cpu().numpy() * evaluation_delta_mask
        save_action_as_plot(gt_delta_full, pred_delta_full[:len(gt_action)], os.path.join(chunk_save_dir, 'delta_plot.png'))

    all_gt_actions = np.concatenate(all_gt_actions)
    all_pred_actions = np.concatenate(all_pred_actions)
    all_gt_delta = np.concatenate(all_gt_delta)
    all_pred_delta = np.concatenate(all_pred_delta)

    save_name = f'{id}'
    save_action_as_plot(all_gt_actions, all_pred_actions, os.path.join(save_dir, f"{save_name}_action_plot.png"))
    save_action_as_plot(all_gt_delta, all_pred_delta, os.path.join(save_dir, f"{save_name}_delta_plot.png"))
    print(os.path.join(save_dir, f"{save_name}_action_plot.png"))

    avg_mse = np.mean(all_mse)
    avg_mse_per_dim = np.mean(np.stack(all_mse_per_dim), axis=0)
    overall_mse = np.mean((all_pred_actions - all_gt_actions) ** 2)
    overall_mse_per_dim = np.mean((all_pred_actions - all_gt_actions) ** 2, axis=0)
    print(f"\n=== Action MSE Summary (denormalized, {len(all_mse)} chunks) ===")
    print(f"Average chunk MSE: {avg_mse:.6f}")
    print(f"Overall MSE (all timesteps): {overall_mse:.6f}")
    print(f"Average MSE per dimension: {avg_mse_per_dim}")
    print(f"Overall MSE per dimension: {overall_mse_per_dim}")
    np.savez_compressed(
        os.path.join(save_dir, f"{save_name}_actions.npz"),
        predicted_action=all_pred_actions,
        ground_truth_action=all_gt_actions,
        predicted_delta=all_pred_delta,
        ground_truth_delta=all_gt_delta,
    )
    with open(os.path.join(save_dir, f"{save_name}_metrics.json"), "w", encoding="utf-8") as stream:
        json.dump(
            {
                "episode_index": int(id),
                "task": str(episode_task),
                "action_dim": int(all_pred_actions.shape[-1]),
                "action_chunk": action_chunk,
                "replan_steps": replan,
                "temporal_ensemble": bool(temporal_ensemble),
                "ensemble_decay_frames": float(ensemble_decay) if temporal_ensemble else None,
                "replan_schedule": "strict_grid_to_episode_end",
                "num_chunks": len(all_mse),
                "sampling_seed": sample_seed,
                "evaluated_frames": len(all_pred_actions),
                "fps": load_info(root)["fps"],
                "delta_mask": evaluation_delta_mask.tolist(),
                "max_chunks": max_chunks,
                "evaluation_type": "open_loop_recorded_observations",
                "average_chunk_mse": float(avg_mse),
                "overall_mse": float(overall_mse),
                "average_mse_per_dimension": avg_mse_per_dim.tolist(),
                "overall_mse_per_dimension": overall_mse_per_dim.tolist(),
            },
            stream,
            ensure_ascii=False,
            indent=2,
        )

def parse_args():
    parser = argparse.ArgumentParser(
        description="Open-loop WAM inference. Pass paths via CLI flags or run_inference_openloop*.sh environment variables."
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help="Fine-tuned transformer checkpoint path (directory or weight file).",
    )
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help="Base Wan diffusers model path. Required for server mode.",
    )
    parser.add_argument(
        "--norm-stats",
        default=DEFAULT_NORM_STATS,
        help="Norm stats JSON used for state/action denormalization.",
    )
    parser.add_argument(
        "--data-path",
        dest="data_paths",
        action="append",
        default=None,
        help="Packed dataset root. Repeat for multiple roots. Required for client mode.",
    )
    parser.add_argument(
        "--data-idx",
        type=int,
        default=DEFAULT_DATA_IDX,
        help="Episode index inside the loaded dataset.",
    )
    parser.add_argument(
        "--replan-steps", "--chunk-size",
        type=int,
        default=None,
        help=(
            "Open-loop replanning horizon. The model predicts a full action chunk, "
            "but only the first --replan-steps actions are executed/evaluated before "
            "the window slides forward."
        ),
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="RobotInference server/client host.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="RobotInference server/client port.")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base diffusion-noise seed. Chunks use seed + episode_index * 100000 + frame offset.",
    )
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Torch device, e.g. cuda or cuda:0.")
    parser.add_argument(
        "--fixed-t5-path",
        default=None,
        help=(
            "T5 embedding .pt file used by the server when a request only contains images and state. "
            "Defaults to <data-path>/t5_embedding/episode_<data-idx>.pt."
        ),
    )
    parser.add_argument("--model-dtype", default="bf16", choices=["bf16", "bfloat16", "fp16", "float16", "fp32", "float32"])
    parser.add_argument(
        "--no-compile-transformer",
        dest="compile_transformer",
        action="store_false",
        help="Disable torch.compile for cached action-only MoT block forwards.",
    )
    parser.add_argument(
        "--compile-transformer",
        dest="compile_transformer",
        action="store_true",
        help="Enable torch.compile for cached action-only MoT block forwards. Enabled by default.",
    )
    parser.add_argument(
        "--compile-scope",
        choices=["action-blocks", "action-stack"],
        default="action-blocks",
        help="Compilation scope for the server path. action-stack compiles one callable around all cached action blocks.",
    )
    parser.add_argument(
        "--compile-mode",
        default="reduce-overhead",
        help="torch.compile mode. reduce-overhead enables compiler-managed CUDA graph capture when possible.",
    )
    parser.add_argument(
        "--compile-fullgraph",
        action="store_true",
        help="Pass fullgraph=True to torch.compile for stricter graph capture checks.",
    )
    parser.set_defaults(compile_transformer=True)
    parser.add_argument("--max-chunks", type=int, default=None, help="Limit open-loop chunks for a smoke test; default evaluates the full episode.")
    parser.add_argument(
        "--temporal-ensemble", action="store_true",
        help="Causally fuse overlapping action chunks already received by the client.",
    )
    parser.add_argument(
        "--ensemble-decay", type=float, default=10.0,
        help="Exponential age constant in frames for --temporal-ensemble.",
    )
    parser.add_argument("--server", action="store_true", help="Run inference server instead of open-loop client.")
    return parser.parse_args()


def main(args):
    policy = get_policy(
        checkpoint=args.checkpoint,
        base_model=args.base_model,
        norm_stats=args.norm_stats,
        data_paths=args.data_paths,
        data_idx=args.data_idx,
        device=args.device,
        fixed_t5_path=args.fixed_t5_path,
        model_dtype=args.model_dtype,
        compile_transformer=args.compile_transformer,
        compile_mode=args.compile_mode,
        compile_fullgraph=args.compile_fullgraph,
        compile_scope=args.compile_scope,
        sample_seed=args.seed,
    )
    server = RobotInferenceServer(policy, host=args.host, port=args.port)
    server.run()


def test_policy(args):
    inference_client(
        checkpoint=args.checkpoint,
        data_paths=args.data_paths,
        data_idx=args.data_idx,
        host=args.host,
        port=args.port,
        replan_steps=args.replan_steps,
        sample_seed=args.seed,
        max_chunks=args.max_chunks,
        norm_stats=args.norm_stats,
        temporal_ensemble=args.temporal_ensemble,
        ensemble_decay=args.ensemble_decay,
    )


if __name__ == "__main__":
    args = parse_args()
    if args.server:
        main(args)
    else:
        test_policy(args)
