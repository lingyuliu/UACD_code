# !/bin/python3
# isort: skip_file
import argparse
import os
import types
import math
import time
import wandb
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union
from copy import deepcopy

import numpy as np
import torch
torch.hub.set_dir('./')
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from accelerate.utils import set_seed
from dataclasses import dataclass
from diffusers import FlowMatchEulerDiscreteScheduler, AutoencoderKLWan
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from diffusers.optimization import get_scheduler
from diffusers.utils import BaseOutput, logging, check_min_version
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import SchedulerMixin
from diffusers.models.attention import FeedForward
from diffusers.models.attention_processor import Attention, AttentionProcessor
from diffusers.models.embeddings import (
    PixArtAlphaTextProjection, TimestepEmbedding, Timesteps, get_1d_rotary_pos_embed,
    CombinedTimestepGuidanceTextProjEmbeddings, CombinedTimestepTextProjEmbeddings)
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import (
    FP32LayerNorm, AdaLayerNormContinuous, AdaLayerNormZero, AdaLayerNormZeroSingle)

from diffusers.utils import (
    BaseOutput,
    USE_PEFT_BACKEND,
    check_min_version,
    is_torch_version,
    logging,
    scale_lora_layers,
    unscale_lora_layers,
)

from dataset.latent_datasets import LatentDataset, latent_collate_function
from distill.discriminator_wan import Discriminator
from distill.solver import extract_into_tensor
from models.mochi_hf.mochi_latents_utils import normalize_dit_input
from models.mochi_hf.pipeline_mochi import linear_quadratic_schedule
from models.wan_hf.modeling_wan import WanTransformer3DModel
from models.wan_hf.pipeline_wan import WanPipeline
from utils.checkpoint import resume_lora_optimizer, save_checkpoint, save_lora_checkpoint
from utils.communications import broadcast, sp_parallel_dataloader_wrapper, all_gather, all_to_all_4D
from utils.dataset_utils import LengthGroupedSampler
from utils.fsdp_util import apply_fsdp_checkpointing, get_discriminator_fsdp_kwargs, get_dit_fsdp_kwargs
from utils.load import load_transformer
from utils.parallel_states import (
    destroy_sequence_parallel_group, get_sequence_parallel_state, initialize_sequence_parallel_state)
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm
from peft import LoraConfig
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy


def wan_forward_origin(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,

        student=True,
        output_features=False,
        output_features_stride=2,
        final_layer=False,
        unpachify_layer=False,
        midfeat_layer=False,
        return_align_feat=False,
        align_layer=-1,

) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    if student:
        self.disable_adapters()

    if attention_kwargs is not None:
        attention_kwargs = attention_kwargs.copy()
        lora_scale = attention_kwargs.pop("scale", 1.0)
    else:
        lora_scale = 1.0

    if USE_PEFT_BACKEND:
        scale_lora_layers(self, lora_scale)
    else:
        if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
            logger.warning(
                "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
            )

    batch_size, num_channels, num_frames, height, width = hidden_states.shape
    p_t, p_h, p_w = self.config.patch_size
    post_patch_num_frames = num_frames // p_t
    post_patch_height = height // p_h
    post_patch_width = width // p_w

    rotary_emb = self.rope(hidden_states)

    hidden_states = self.patch_embedding(hidden_states)
    hidden_states = hidden_states.flatten(2).transpose(1, 2)

    temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = self.condition_embedder(
        timestep, encoder_hidden_states, encoder_hidden_states_image
    )
    timestep_proj = timestep_proj.unflatten(1, (6, -1))

    if encoder_hidden_states_image is not None:
        encoder_hidden_states = torch.concat([encoder_hidden_states_image, encoder_hidden_states], dim=1)

    if output_features:
        features_list = []

    align_hidden_states = None
    if return_align_feat and align_layer < 0:
        align_layer = len(self.blocks) + align_layer  # 负数索引换成真实 block idx

    # 4. Transformer blocks
    if torch.is_grad_enabled() and self.gradient_checkpointing:
        for idx, block in enumerate(self.blocks):
            hidden_states = self._gradient_checkpointing_func(
                block, hidden_states, encoder_hidden_states, timestep_proj, rotary_emb
            )
            if return_align_feat and idx == align_layer:
                align_hidden_states = hidden_states
    else:
        for idx, block in enumerate(self.blocks):
            hidden_states = block(hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)

            if output_features and idx % output_features_stride == 0:
                features_list.append(hidden_states)
            if return_align_feat and idx == align_layer:
                align_hidden_states = hidden_states

    # 5. Output norm, projection & unpatchify
    shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
    shift = shift.to(hidden_states.device)
    scale = scale.to(hidden_states.device)

    hidden_states = (self.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
    hidden_states = self.proj_out(hidden_states)

    hidden_states = hidden_states.reshape(
        batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
    )
    hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
    output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    if output_features:
        if final_layer:
            ori_features_list = torch.stack(features_list, dim=0)
            new_feat_list = []
            for xfeat in features_list:
                tmp = (self.norm_out(xfeat.float()) * (1 + scale) + shift).type_as(xfeat)
                tmp = self.proj_out(tmp)
                tmp = tmp.reshape(
                    batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
                )
                tmp = tmp.permute(0, 7, 1, 4, 2, 5, 3, 6)
                tmp = tmp.flatten(6, 7).flatten(4, 5).flatten(2, 3)
                new_feat_list.append(tmp)
            features_list = torch.stack(new_feat_list, dim=0)
        else:
            ori_features_list = torch.stack(features_list, dim=0)
            features_list = torch.stack(features_list, dim=0)
    else:
        features_list = None
        ori_features_list = None

    if USE_PEFT_BACKEND:
        unscale_lora_layers(self, lora_scale)

    if not return_dict:
        return (output, features_list, ori_features_list, align_hidden_states)

    return Transformer2DModelOutput(sample=output)


def wan_forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,

        student=True,
        output_features=False,
        output_features_stride=2,
        final_layer=False,
        unpachify_layer=False,
        midfeat_layer=False,
        return_align_feat=False,
        align_layer=-1,

) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    if student:
        self.set_adapter('lora1')
        self.enable_adapters()
    else:
        return self.wan_forward_origin(
            hidden_states=hidden_states,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_image=encoder_hidden_states_image,
            return_dict=return_dict,
            attention_kwargs=attention_kwargs,
            student=student,
            output_features=output_features,
            output_features_stride=output_features_stride,
            final_layer=final_layer,
            unpachify_layer=unpachify_layer,
            midfeat_layer=midfeat_layer,
            return_align_feat=return_align_feat,
            align_layer=align_layer,
        )

    if attention_kwargs is not None:
        attention_kwargs = attention_kwargs.copy()
        lora_scale = attention_kwargs.pop("scale", 1.0)
    else:
        lora_scale = 1.0

    if USE_PEFT_BACKEND:
        scale_lora_layers(self, lora_scale)
    else:
        if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
            logger.warning(
                "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
            )

    batch_size, num_channels, num_frames, height, width = hidden_states.shape
    p_t, p_h, p_w = self.config.patch_size
    post_patch_num_frames = num_frames // p_t
    post_patch_height = height // p_h
    post_patch_width = width // p_w

    rotary_emb = self.rope(hidden_states)

    hidden_states = self.patch_embedding(hidden_states)
    hidden_states = hidden_states.flatten(2).transpose(1, 2)

    temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = self.condition_embedder_lora(
        timestep, encoder_hidden_states, encoder_hidden_states_image
    )
    timestep_proj = timestep_proj.unflatten(1, (6, -1))

    if encoder_hidden_states_image is not None:
        encoder_hidden_states = torch.concat([encoder_hidden_states_image, encoder_hidden_states], dim=1)

    if output_features:
        features_list = []

    align_hidden_states = None
    if return_align_feat and align_layer < 0:
        align_layer = len(self.blocks) + align_layer

    # 4. Transformer blocks
    if torch.is_grad_enabled() and self.gradient_checkpointing:
        for idx, block in enumerate(self.blocks):
            hidden_states = self._gradient_checkpointing_func(
                block, hidden_states, encoder_hidden_states, timestep_proj, rotary_emb
            )
            if return_align_feat and idx == align_layer:
                align_hidden_states = hidden_states
    else:
        for idx, block in enumerate(self.blocks):
            hidden_states = block(hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)

            if output_features and idx % output_features_stride == 0:
                features_list.append(hidden_states)
            if return_align_feat and idx == align_layer:
                align_hidden_states = hidden_states

    # 5. Output norm, projection & unpatchify
    shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
    shift = shift.to(hidden_states.device)
    scale = scale.to(hidden_states.device)

    hidden_states = (self.norm_out_lora(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
    hidden_states = self.proj_out_lora(hidden_states)

    hidden_states = hidden_states.reshape(
        batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
    )
    hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
    output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    if output_features:
        if final_layer:
            ori_features_list = torch.stack(features_list, dim=0)
            new_feat_list = []
            for xfeat in features_list:
                tmp = (self.norm_out_lora(xfeat.float()) * (1 + scale) + shift).type_as(xfeat)
                tmp = self.proj_out_lora(tmp)
                tmp = tmp.reshape(
                    batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
                )
                tmp = tmp.permute(0, 7, 1, 4, 2, 5, 3, 6)
                tmp = tmp.flatten(6, 7).flatten(4, 5).flatten(2, 3)
                new_feat_list.append(tmp)
            features_list = torch.stack(new_feat_list, dim=0)
        else:
            ori_features_list = torch.stack(features_list, dim=0)
            features_list = torch.stack(features_list, dim=0)
    else:
        features_list = None
        ori_features_list = None

    if USE_PEFT_BACKEND:
        unscale_lora_layers(self, lora_scale)

    if not return_dict:
        return (output, features_list, ori_features_list, align_hidden_states)

    return Transformer2DModelOutput(sample=output)


class EulerSolver:
    def __init__(self, sigmas, timesteps=1000, euler_timesteps=50):
        self.step_ratio = timesteps // euler_timesteps
        self.euler_timesteps = (np.arange(1, euler_timesteps + 1) *
                                self.step_ratio).round().astype(np.int64) - 1
        self.euler_timesteps_prev = np.asarray([0] + self.euler_timesteps[:-1].tolist())

        self.sigmas = sigmas[self.euler_timesteps]
        self.sigmas_prev = np.asarray(
            [sigmas[0]] + sigmas[self.euler_timesteps[:-1]].tolist()
        )

        self.euler_timesteps = torch.from_numpy(self.euler_timesteps).long()
        self.euler_timesteps_prev = torch.from_numpy(self.euler_timesteps_prev).long()
        self.sigmas = torch.from_numpy(self.sigmas)
        self.sigmas_prev = torch.from_numpy(self.sigmas_prev)

    def to(self, device):
        self.euler_timesteps = self.euler_timesteps.to(device)
        self.euler_timesteps_prev = self.euler_timesteps_prev.to(device)
        self.sigmas = self.sigmas.to(device)
        self.sigmas_prev = self.sigmas_prev.to(device)
        return self

    def euler_step(self, sample, model_pred, timestep_index):
        sigma = extract_into_tensor(self.sigmas, timestep_index, model_pred.shape)
        sigma_prev = extract_into_tensor(self.sigmas_prev, timestep_index, model_pred.shape)
        x_prev = sample + (sigma_prev - sigma) * model_pred
        return x_prev

    def euler_style_multiphase_pred(
            self,
            sample,
            model_pred,
            timestep_index,
            multiphase,
            is_target=False,
    ):
        inference_indices = np.linspace(0, len(self.euler_timesteps), num=multiphase, endpoint=False)
        inference_indices = np.floor(inference_indices).astype(np.int64)
        inference_indices = (torch.from_numpy(inference_indices).long().to(self.euler_timesteps.device))
        expanded_timestep_index = timestep_index.unsqueeze(1).expand(-1, inference_indices.size(0))
        valid_indices_mask = expanded_timestep_index >= inference_indices
        last_valid_index = valid_indices_mask.flip(dims=[1]).long().argmax(dim=1)
        last_valid_index = inference_indices.size(0) - 1 - last_valid_index
        timestep_index_end = inference_indices[last_valid_index]

        if is_target:
            sigma = extract_into_tensor(self.sigmas_prev, timestep_index, sample.shape)
        else:
            sigma = extract_into_tensor(self.sigmas, timestep_index, sample.shape)
        sigma_prev = extract_into_tensor(self.sigmas_prev, timestep_index_end, sample.shape)
        x_prev = sample + (sigma_prev - sigma) * model_pred

        return x_prev, timestep_index_end


def main_print(content):
    if int(os.environ["LOCAL_RANK"]) <= 0:
        print(content)


def reshard_fsdp(model):
    for m in FSDP.fsdp_modules(model):
        if m._has_params and m.sharding_strategy is not ShardingStrategy.NO_SHARD:
            torch.distributed.fsdp._runtime_utils._reshard(m, m._handle, True)


def get_norm(model_pred, norms, gradient_accumulation_steps):
    fro_norm = (torch.linalg.matrix_norm(model_pred, ord="fro") / gradient_accumulation_steps)
    largest_singular_value = (torch.linalg.matrix_norm(model_pred, ord=2) / gradient_accumulation_steps)
    absolute_mean = torch.mean(torch.abs(model_pred)) / gradient_accumulation_steps
    absolute_max = torch.max(torch.abs(model_pred)) / gradient_accumulation_steps
    dist.all_reduce(fro_norm, op=dist.ReduceOp.AVG)
    dist.all_reduce(largest_singular_value, op=dist.ReduceOp.AVG)
    dist.all_reduce(absolute_mean, op=dist.ReduceOp.AVG)
    norms["fro"] += torch.mean(fro_norm).item()
    norms["largest singular value"] += torch.mean(largest_singular_value).item()
    norms["absolute mean"] += absolute_mean.item()
    norms["absolute max"] += absolute_max.item()


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _get_disc_dino_projs(discriminator):
    mod = getattr(discriminator, "module", discriminator)
    return mod.dino_projs


def gan_d_loss(
        discriminator,
        teacher_transformer,
        sample_fake,
        sample_real,
        timestep,
        encoder_hidden_states,
        encoder_attention_mask,
        weight,
        discriminator_head_stride,
        vision_encoder,
        repa_raw_frames,
        d_align_weight=1,
        align_layer_idx=-3,
):
    loss = 0.0
    with torch.no_grad():
        (_, fake_features, fake_features_ori, _) = teacher_transformer(
            sample_fake, timestep, encoder_hidden_states,
            output_features=True, output_features_stride=2,
            return_dict=False, final_layer=True, unpachify_layer=True, student=False,
        )
        (_, real_features, real_features_ori, _) = teacher_transformer(
            sample_real, timestep, encoder_hidden_states,
            output_features=True, output_features_stride=2,
            return_dict=False, final_layer=True, unpachify_layer=True, student=False,
        )

    num_feature_maps = real_features_ori.shape[0]
    align_layers = list(range(num_feature_maps))[align_layer_idx:]
    do_align = d_align_weight > 0 and vision_encoder is not None and repa_raw_frames is not None

    fake_outputs = discriminator(fake_features_ori)
    if do_align:
        real_outputs, real_align_feats = discriminator(real_features_ori, align_layers=align_layers)
    else:
        real_outputs = discriminator(real_features_ori)
        real_align_feats = None
    for fake_output, real_output in zip(fake_outputs, real_outputs):
        loss += (torch.mean(weight * torch.relu(fake_output.float() + 1)) +
                 torch.mean(weight * torch.relu(1 - real_output.float()))) / (
                            discriminator.head_num * discriminator.num_h_per_head)

    align_loss = torch.tensor(0.0, device=loss.device)
    if do_align:
        dino_projs = _get_disc_dino_projs(discriminator)
        assert len(real_align_feats) == len(dino_projs), (
            f"align layers ({len(real_align_feats)}) != dino_projs ({len(dino_projs)}), "
            f"check --align_layer_idx={align_layer_idx}"
        )

        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            raw = repa_raw_frames.float()  # B, C, T, H, W
            if raw.max() > 1.5:
                raw = raw / 255.0
            elif raw.min() < -0.05:
                raw = (raw + 1.0) / 2.0
            raw = raw.clamp(0.0, 1.0)
            mean = raw.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
            std = raw.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
            raw = (raw - mean) / std

            B, C, T, H, W = raw.shape
            max_t = min(T, 16)
            indices = torch.linspace(0, T - 1, max_t, dtype=torch.long, device=raw.device)
            raw_sampled = raw[:, :, indices]  # B, C, T_s, H, W
            T_s = raw_sampled.shape[2]
            input_res = (224, 224)
            raw_flat = raw_sampled.transpose(1, 2).flatten(0, 1)  # (B*T_s, C, H, W)
            if raw_flat.numel() == 0:
                dino_feat = torch.zeros(B, 768, device=raw.device)
            else:
                raw_resized = F.interpolate(raw_flat, size=input_res, mode='bicubic', align_corners=False)
                batch_size_dino = 32
                feat_list = []
                for i in range(0, raw_resized.size(0), batch_size_dino):
                    batch = raw_resized[i:i + batch_size_dino]
                    out = vision_encoder.forward_features(batch)['x_norm_patchtokens']  # (N, H_p, W_p, embed_dim)
                    global_feat = out.float().mean(dim=(1, 2))  # (N, embed_dim)
                    feat_list.append(global_feat)
                dino_feat = torch.cat(feat_list, dim=0)  # (B*T_s, embed_dim)
                dino_feat = dino_feat.reshape(B, T_s, -1).mean(dim=1)  # (B, embed_dim)


        total_align = 0.0
        for layer_i, feat in enumerate(real_align_feats):

            hidden_video = feat.float().view(B, -1, feat.shape[-1]).mean(dim=1)  # (B, 1024)
            proj = dino_projs[layer_i]
            teacher_proj = proj(hidden_video.to(proj.weight.dtype)).float()  # (B, 768)
            cos_sim = F.cosine_similarity(teacher_proj, dino_feat, dim=-1)
            total_align = total_align + (-cos_sim.mean())
        align_loss = total_align / len(real_align_feats)

        loss = loss + d_align_weight * align_loss

    return loss, align_loss


def gan_g_loss(
        discriminator,
        teacher_transformer,
        sample_fake,
        sample_real,
        timestep,
        encoder_hidden_states,
        encoder_attention_mask,
        weight,
        discriminator_head_stride,
):
    loss = 0.0
    (_, features, features_ori, _) = teacher_transformer(
        sample_fake, timestep, encoder_hidden_states,
        output_features=True, output_features_stride=2,
        return_dict=False, final_layer=True, unpachify_layer=True, student=False,
    )
    with torch.no_grad():
        (_, features_real, features_real_ori, _) = teacher_transformer(
            sample_real, timestep, encoder_hidden_states,
            output_features=True, output_features_stride=2,
            return_dict=False, final_layer=True, unpachify_layer=True, student=False,
        )

    loss_feat = F.mse_loss(features, features_real) * 10.0
    fake_outputs = discriminator(features_ori)
    for fake_output in fake_outputs:
        loss += torch.mean(weight * torch.relu(1 - fake_output.float())) / (discriminator.head_num * discriminator.num_h_per_head)
    loss = loss * 5.0
    return loss + loss_feat


def distill_one_step_adv(
        transformer,
        model_type,
        teacher_transformer,
        ema_transformer,
        optimizer,
        discriminator,
        discriminator_optimizer,
        lr_scheduler,
        loader,
        noise_scheduler,
        solver,
        noise_random_generator,
        sp_size,
        max_grad_norm,
        uncond_prompt_embed,
        uncond_prompt_mask,
        num_euler_timesteps,
        multiphase,
        not_apply_cfg_solver,
        distill_cfg,
        adv_weight,
        discriminator_head_stride,
        cur_step,
        vision_encoder,
        align_loss_weight=1.0,
        align_layer_idx=-1,
        u_w = 1,
):
    total_loss = 0.0
    optimizer.zero_grad()
    discriminator_optimizer.zero_grad()

    for _ in range(1):
        (latents, encoder_hidden_states, latents_attention_mask,
         encoder_attention_mask, repa_raw_frames) = next(loader)

        model_input = normalize_dit_input(model_type, latents)
        noise = torch.randn_like(model_input)
        bsz = model_input.shape[0]
        index = torch.randint(0, 50, (bsz,), device=model_input.device).long()
        if sp_size > 1:
            broadcast(index)

        sigmas = extract_into_tensor(solver.sigmas, index, model_input.shape)
        sigmas_prev = extract_into_tensor(solver.sigmas_prev, index, model_input.shape)
        timesteps = (sigmas * noise_scheduler.config.num_train_timesteps).view(-1)
        timesteps_prev = (sigmas_prev * noise_scheduler.config.num_train_timesteps).view(-1)
        noisy_model_input = sigmas * noise + (1.0 - sigmas) * model_input

        # Predict the noise residual (student)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            student_predv, _, _, align_hidden = transformer(
                hidden_states=noisy_model_input,
                encoder_hidden_states=encoder_hidden_states,
                timestep=timesteps,
                return_dict=False,
                student=True,
                return_align_feat=True,
                align_layer=align_layer_idx,
            )

        model_pred, end_index = solver.euler_style_multiphase_pred(
            noisy_model_input, student_predv, index, multiphase)

        adv_index = torch.empty_like(index)
        for i in range(end_index.size(0)):
            adv_index[i] = torch.randint(end_index[i].item(), 50, (1,),
                                         dtype=end_index.dtype, device=end_index.device)

        sigmas_end = extract_into_tensor(solver.sigmas_prev, end_index, model_input.shape)
        sigmas_adv = extract_into_tensor(solver.sigmas_prev, adv_index, model_input.shape)
        timesteps_adv = (sigmas_adv * noise_scheduler.config.num_train_timesteps).view(-1)

        with torch.no_grad():
            w = distill_cfg
            with torch.autocast("cuda", dtype=torch.bfloat16):
                teacher_output = teacher_transformer(
                    noisy_model_input, timesteps, encoder_hidden_states,
                    return_dict=False, student=False,
                )[0].float()
            x_prev = solver.euler_step(noisy_model_input, teacher_output, index)

        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if ema_transformer is not None:
                    target_pred1 = ema_transformer(
                        x_prev.float(), timesteps_prev, encoder_hidden_states,
                        return_dict=False, student=True,
                    )[0]
                else:
                    target_pred1 = transformer(
                        x_prev.float(), timesteps_prev, encoder_hidden_states,
                        return_dict=False, student=True,
                    )[0]

            target1, end_index1 = solver.euler_style_multiphase_pred(
                x_prev, target_pred1, index, multiphase, True)

        noise2 = torch.randn_like(model_input)
        noisy_model_input2 = sigmas * noise2 + (1.0 - sigmas) * model_input
        with torch.no_grad():
            w = distill_cfg
            with torch.autocast("cuda", dtype=torch.bfloat16):
                teacher_output2 = teacher_transformer(
                    noisy_model_input2, timesteps, encoder_hidden_states,
                    return_dict=False, student=False,
                )[0].float()
            x_prev2 = solver.euler_step(noisy_model_input2, teacher_output2, index)

        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if ema_transformer is not None:
                    target_pred2 = ema_transformer(
                        x_prev2.float(), timesteps_prev, encoder_hidden_states,
                        return_dict=False, student=True,
                    )[0]
                else:
                    target_pred2 = transformer(
                        x_prev2.float(), timesteps_prev, encoder_hidden_states,
                        return_dict=False, student=True,
                    )[0]

            target2, end_index2 = solver.euler_style_multiphase_pred(
                x_prev2, target_pred2, index, multiphase, True)

        # print("two mean:",abs(target1-target2).mean())
        target = (target1 + target2) / 2

        adv_noise = torch.randn_like(target)
        real_adv = ((1 - sigmas_adv) * model_input + (sigmas_adv - sigmas_end) * adv_noise) / (1 - sigmas_end)
        fake_adv = ((1 - sigmas_adv) * model_pred + (sigmas_adv - sigmas_end) * adv_noise) / (1 - sigmas_end)

        uncertainty = ((model_pred.float() - target.float()) ** 2).detach()

        base_loss = torch.sqrt((model_pred.float() - target.float()) ** 2 + 1e-6)

        with torch.no_grad():
            u_mean = uncertainty.mean() + 1e-8
            u_scaled = uncertainty / u_mean

        weight = torch.exp(-u_scaled*u_w)
        loss_elem = weight * base_loss + u_scaled
        distill_loss = loss_elem.mean()

        g_loss = distill_loss

        if True:
            discriminator.requires_grad_(False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g_gan_loss = adv_weight * gan_g_loss(
                    discriminator, teacher_transformer,
                    fake_adv.float(), real_adv.float(),
                    timesteps_adv, encoder_hidden_states.float(),
                    encoder_attention_mask, 1.0, discriminator_head_stride,
                )
            g_loss += g_gan_loss

        g_loss.backward()
        g_loss = g_loss.detach().clone()
        dist.all_reduce(g_loss, op=dist.ReduceOp.AVG)

        if ema_transformer is not None:
            reshard_fsdp(ema_transformer)
            for p_averaged, p_model in zip(ema_transformer.parameters(), transformer.parameters()):
                with torch.no_grad():
                    p_averaged.copy_(torch.lerp(p_averaged.detach(), p_model.detach(), 1 - 0.95))

        g_grad_norm = transformer.clip_grad_norm_(max_grad_norm).item()
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()

        if True:
            discriminator_optimizer.zero_grad()
            discriminator.requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                d_loss, proj_loss = gan_d_loss(
                    discriminator, teacher_transformer,
                    fake_adv.detach(), real_adv.detach(),
                    timesteps_adv, encoder_hidden_states,
                    encoder_attention_mask, 1.0, discriminator_head_stride,
                    vision_encoder=vision_encoder,
                    repa_raw_frames=repa_raw_frames,
                    d_align_weight=align_loss_weight,
                    align_layer_idx=align_layer_idx,
                )
        d_loss.backward()
        with torch.no_grad():
            proj_grad_sq = 0.0
            for p in _get_disc_dino_projs(discriminator).parameters():
                if p.grad is not None:
                    proj_grad_sq += p.grad.detach().float().pow(2).sum().item()
            proj_grad_norm = proj_grad_sq ** 0.5
        d_grad_norm = discriminator.clip_grad_norm_(max_grad_norm).item()
        discriminator_optimizer.step()
        discriminator_optimizer.zero_grad()

    return g_loss, g_grad_norm, d_loss, d_grad_norm, distill_loss, weight.max(), weight.min(), weight.mean(), proj_loss, u_mean, proj_grad_norm


def main(args):
    torch.backends.cuda.matmul.allow_tf32 = True

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.cuda.current_device()
    initialize_sequence_parallel_state(args.sp_size)

    if args.seed is not None:
        set_seed(args.seed + rank)
    noise_random_generator = None

    if rank <= 0 and args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    args.use_lora = True
    args.use_ema = False
    main_print(f"--> loading model from {args.pretrained_model_name_or_path}")

    transformer = load_transformer(
        args.model_type, args.dit_model_name_or_path, args.pretrained_model_name_or_path,
        torch.float32 if args.master_weight_type == "fp32" else torch.bfloat16,
    )
    transformer.__class__.forward = wan_forward
    transformer.__class__.wan_forward_origin = wan_forward_origin

    teacher_transformer = load_transformer(
        args.model_type, args.dit_model_name_or_path, args.pretrained_model_name_or_path,
        torch.float32 if args.master_weight_type == "fp32" else torch.bfloat16,
    )

    if hasattr(transformer.config, 'hidden_size'):
        hidden_dim = transformer.config.hidden_size
    else:
        hidden_dim = transformer.blocks[0].attn1.to_q.in_features
    discriminator = Discriminator(args.discriminator_head_stride, total_layers=30,hidden_dim=hidden_dim,layer_nums=-args.align_layer_idx)

    transformer_lora_config = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha,
        init_lora_weights=True, target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    transformer.add_adapter(transformer_lora_config, adapter_name="lora1")
    transformer.add_layer()
    transformer.init_layer()


    main_print(f"  Total training parameters = {sum(p.numel() for p in transformer.parameters() if p.requires_grad) / 1e6} M")
    main_print(f"--> Initializing FSDP with sharding strategy: {args.fsdp_sharding_startegy}")

    fsdp_kwargs, no_split_modules = get_dit_fsdp_kwargs(
        transformer, args.fsdp_sharding_startegy, True, args.use_cpu_offload, args.master_weight_type)
    discriminator_fsdp_kwargs = get_discriminator_fsdp_kwargs(args.master_weight_type)


    transformer.config.lora_rank = args.lora_rank
    transformer.config.lora_alpha = args.lora_alpha
    transformer.config.lora_target_modules = ["to_k", "to_q", "to_v", "to_out.0"]
    transformer._no_split_modules = [m.__name__ for m in no_split_modules]
    fsdp_kwargs["auto_wrap_policy"] = fsdp_kwargs["auto_wrap_policy"](transformer)
    transformer = transformer.to(torch.bfloat16)

    ema_transformer = deepcopy(transformer) if args.use_ema else None

    vision_encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14').to(device)
    vision_encoder.eval()
    del vision_encoder.head
    vision_encoder.head = nn.Identity()
    for param in vision_encoder.parameters():
        param.requires_grad = False

    fsdp_kwargs['use_orig_params'] = False
    discriminator_fsdp_kwargs['use_orig_params'] = False

    discriminator.dino_projs.to(device=device, dtype=torch.bfloat16)
    for param in discriminator.dino_projs.parameters():
        param.requires_grad = True
    discriminator_fsdp_kwargs['ignored_modules'] = [discriminator.dino_projs]

    transformer = FSDP(transformer, **fsdp_kwargs)
    teacher_transformer = FSDP(teacher_transformer, **fsdp_kwargs)
    if args.use_ema:
        ema_transformer = FSDP(ema_transformer, **fsdp_kwargs)
    discriminator = FSDP(discriminator, **discriminator_fsdp_kwargs)
    main_print("--> model loaded")

    if args.gradient_checkpointing:
        apply_fsdp_checkpointing(transformer, no_split_modules, args.selective_checkpointing)
        apply_fsdp_checkpointing(teacher_transformer, no_split_modules, args.selective_checkpointing)
        if args.use_ema:
            apply_fsdp_checkpointing(ema_transformer, no_split_modules, args.selective_checkpointing)

    transformer.train()
    teacher_transformer.requires_grad_(False)

    noise_scheduler = FlowMatchEulerDiscreteScheduler(shift=args.shift)
    if args.scheduler_type == "pcm_linear_quadratic":
        linear_steps = int(noise_scheduler.config.num_train_timesteps * args.linear_range)
        sigmas = linear_quadratic_schedule(noise_scheduler.config.num_train_timesteps,
                                           args.linear_quadratic_threshold, linear_steps)
        sigmas = torch.tensor(sigmas).to(dtype=torch.float32)
    else:
        sigmas = noise_scheduler.sigmas

    solver = EulerSolver(sigmas.numpy()[::-1], noise_scheduler.config.num_train_timesteps,
                         euler_timesteps=args.num_euler_timesteps)
    solver.to(device)

    params_to_optimize = list(filter(lambda p: p.requires_grad, transformer.parameters()))
    optimizer = torch.optim.AdamW(params_to_optimize, lr=args.learning_rate, betas=(0.9, 0.999),
                                  weight_decay=args.weight_decay, eps=1e-8)

    d_params = list(discriminator.parameters())
    seen = {id(p) for p in d_params}
    dino_projs_extra = [p for p in _get_disc_dino_projs(discriminator).parameters() if id(p) not in seen]
    d_params += dino_projs_extra
    main_print(f"  D optimizer tensors: {len(d_params)} (dino_projs added explicitly: {len(dino_projs_extra)})")
    discriminator_optimizer = torch.optim.AdamW(d_params, lr=args.discriminator_learning_rate,
                                                betas=(0.0, 0.999), weight_decay=args.weight_decay, eps=1e-8)

    init_steps = 0
    if args.resume_from_lora_checkpoint:
        transformer, optimizer, init_steps = resume_lora_optimizer(transformer, args.resume_from_lora_checkpoint, optimizer)
    elif args.resume_from_checkpoint:
        transformer, optimizer, discriminator, discriminator_optimizer, init_steps = resume_training_generator_discriminator(
            transformer, optimizer, discriminator, discriminator_optimizer, args.resume_from_checkpoint, rank)

    lr_scheduler = get_scheduler(args.lr_scheduler, optimizer=optimizer,
                                 num_warmup_steps=args.lr_warmup_steps * world_size,
                                 num_training_steps=args.max_train_steps * world_size,
                                 num_cycles=args.lr_num_cycles, power=args.lr_power,
                                 last_epoch=init_steps - 1)

    from dataset.t2v_datasets import WANVideoDataset
    train_dataset = WANVideoDataset(height=480, width=832, fps=16, max_num_frames=81)

    uncond_prompt_embed = train_dataset.uncond_prompt_embed
    uncond_prompt_mask = train_dataset.uncond_prompt_mask

    sampler = (LengthGroupedSampler(
        args.train_batch_size, rank=rank, world_size=world_size,
        lengths=train_dataset.lengths, group_frame=args.group_frame,
        group_resolution=args.group_resolution,
    ) if (args.group_frame or args.group_resolution) else DistributedSampler(
        train_dataset, rank=rank, num_replicas=world_size, shuffle=False))

    train_dataloader = DataLoader(
        train_dataset, sampler=sampler, collate_fn=latent_collate_function,
        pin_memory=True, batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers, drop_last=True)

    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / args.gradient_accumulation_steps * args.sp_size / args.train_sp_batch_size)
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    if rank <= 0:
        project = args.tracker_project_name or "fastvideo"
        wandb.init(project=project, config=args)

    total_batch_size = world_size * args.gradient_accumulation_steps / args.sp_size * args.train_sp_batch_size
    main_print("***** Running training *****")
    main_print(f"  Num examples = {len(train_dataset)}")
    main_print(f"  Dataloader size = {len(train_dataloader)}")
    main_print(f"  Num Epochs = {args.num_train_epochs}")
    main_print(f"  Resume training from step {init_steps}")
    main_print(f"  Instantaneous batch size per device = {args.train_batch_size}")
    main_print(f"  Total train batch size = {total_batch_size}")
    main_print(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    main_print(f"  Total optimization steps = {args.max_train_steps}")

    progress_bar = tqdm(range(0, args.max_train_steps), initial=init_steps, desc="Steps", disable=local_rank > 0)

    loader = sp_parallel_dataloader_wrapper(train_dataloader, device, args.train_batch_size, args.sp_size,
                                            args.train_sp_batch_size)

    step_times = deque(maxlen=100)

    def get_num_phases(multi_phased_distill_schedule, step):
        multi_phases = multi_phased_distill_schedule.split(",")
        phase = multi_phases[-1].split("-")[-1]
        for step_phases in multi_phases:
            phase_step, phase = step_phases.split("-")
            if step <= int(phase_step):
                return int(phase)
        return phase

    for i in range(init_steps):
        _ = next(loader)

    distill_loss_mean = 0
    generator_loss_mean = 0

    for step in range(init_steps + 1, args.max_train_steps + 1):
        start_time = time.time()
        num_phases = get_num_phases(args.multi_phased_distill_schedule, step)
        print("num_phases:", num_phases)

        generator_loss, generator_grad_norm, discriminator_loss, discriminator_grad_norm, distill_loss, u_scaled_max,u_scaled_min,u_scaled_mean,proj_loss,umean,proj_grad_norm = distill_one_step_adv(
            transformer, args.model_type, teacher_transformer, ema_transformer,
            optimizer, discriminator, discriminator_optimizer, lr_scheduler,
            loader, noise_scheduler, solver, noise_random_generator, args.sp_size,
            args.max_grad_norm, uncond_prompt_embed, uncond_prompt_mask,
            args.num_euler_timesteps, num_phases, args.not_apply_cfg_solver,
            args.distill_cfg, args.adv_weight, args.discriminator_head_stride,
            step, vision_encoder,
            align_loss_weight=args.align_loss_weight,
            align_layer_idx=args.align_layer_idx,
            u_w=args.u_w,
        )

        step_time = time.time() - start_time
        step_times.append(step_time)
        avg_step_time = sum(step_times) / len(step_times)

        distill_loss_mean = (distill_loss_mean + distill_loss) / 2
        generator_loss_mean = (generator_loss_mean + generator_loss) / 2

        progress_bar.set_postfix({
            "g_loss": f"{generator_loss_mean:.4f}", "distill_loss": f"{distill_loss_mean:.4f}",
            "u_scaled_max": f"{u_scaled_max:.4f}", "u_scaled_min": f"{u_scaled_min:.4f}",
            "u_scaled_mean": f"{u_scaled_mean:.4f}","umean": f"{umean:.4f}",
            "d_loss": f"{discriminator_loss:.4f}",
            "proj_loss": f"{proj_loss:.4f}",
            "proj_grad_norm": f"{proj_grad_norm:.4f}",
            "g_grad_norm": generator_grad_norm, "d_grad_norm": discriminator_grad_norm,
            "step_time": f"{step_time:.2f}s",
        })
        progress_bar.update(1)
        if rank <= 0:
            wandb.log({
                "generator_loss": generator_loss_mean, "distill_loss": distill_loss_mean,
                "u_scaled_max": u_scaled_max, "u_scaled_min": u_scaled_min, "u_scaled_mean": u_scaled_mean,
                "discriminator_loss": discriminator_loss, "proj_loss": proj_loss, "umean": umean,
                "proj_grad_norm": proj_grad_norm,
                "generator_grad_norm": generator_grad_norm,
                "discriminator_grad_norm": discriminator_grad_norm,
                "learning_rate": lr_scheduler.get_last_lr()[0],
                "step_time": step_time, "avg_step_time": avg_step_time,
            }, step=step)

        if step % args.checkpointing_steps == 0 or step == 1:
            # ... (checkpoint saving code, unchanged)
            if args.use_lora:
                import shutil
                if args.checkpoints_total_limit is not None and local_rank <= 0:
                    checkpoints = os.listdir(args.output_dir)
                    checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                    checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))
                    if len(checkpoints) >= args.checkpoints_total_limit:
                        num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                        removing_checkpoints = checkpoints[:num_to_remove]
                        for removing_checkpoint in removing_checkpoints:
                            shutil.rmtree(os.path.join(args.output_dir, removing_checkpoint))
                save_checkpoint(transformer, rank, args.output_dir, step)
            else:
                save_checkpoint(transformer, rank, args.output_dir, step)
            dist.barrier()

    # final save
    if args.use_lora:
        save_lora_checkpoint(transformer, optimizer, rank, args.output_dir, args.max_train_steps)
        save_checkpoint(transformer, rank, args.output_dir, args.max_train_steps)
    else:
        save_checkpoint(transformer, rank, args.output_dir, args.max_train_steps)

    if get_sequence_parallel_state():
        destroy_sequence_parallel_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # ... (原有的所有参数) ...
    parser.add_argument("--model_type", type=str, default="mochi")
    parser.add_argument("--data_json_path", type=str, required=True)
    parser.add_argument("--num_height", type=int, default=480)
    parser.add_argument("--num_width", type=int, default=848)
    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument("--dataloader_num_workers", type=int, default=10)
    parser.add_argument("--train_batch_size", type=int, default=16)
    parser.add_argument("--num_latent_t", type=int, default=28)
    parser.add_argument("--group_frame", action="store_true")
    parser.add_argument("--group_resolution", action="store_true")
    parser.add_argument("--pretrained_model_name_or_path", type=str)
    parser.add_argument("--dit_model_name_or_path", type=str)
    parser.add_argument("--cache_dir", type=str, default="./cache_dir")
    parser.add_argument("--ema_decay", type=float, default=0.95)
    parser.add_argument("--ema_start_step", type=int, default=0)
    parser.add_argument("--cfg", type=float, default=0.1)
    parser.add_argument("--validation_prompt_dir", type=str)
    parser.add_argument("--validation_sampling_steps", type=str, default="64")
    parser.add_argument("--validation_guidance_scale", type=str, default="4.5")
    parser.add_argument("--validation_steps", type=float, default=64)
    parser.add_argument("--log_validation", action="store_true")
    parser.add_argument("--tracker_project_name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--checkpoints_total_limit", type=int, default=None)
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument("--shift", type=float, default=1.0)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--resume_from_lora_checkpoint", type=str, default=None)
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--discriminator_learning_rate", type=float, default=1e-5)
    parser.add_argument("--scale_lr", action="store_true", default=False)
    parser.add_argument("--lr_warmup_steps", type=int, default=10)
    parser.add_argument("--max_grad_norm", default=1.0, type=float)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--selective_checkpointing", type=float, default=1.0)
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--mixed_precision", type=str, default=None, choices=["no", "fp16", "bf16"])
    parser.add_argument("--use_cpu_offload", action="store_true")
    parser.add_argument("--sp_size", type=int, default=1)
    parser.add_argument("--train_sp_batch_size", type=int, default=1)
    parser.add_argument("--use_lora", action="store_true", default=False)
    parser.add_argument("--lora_alpha", type=int, default=256)
    parser.add_argument("--lora_rank", type=int, default=128)
    parser.add_argument("--fsdp_sharding_startegy", default="full")
    parser.add_argument("--lr_scheduler", type=str, default="constant")
    parser.add_argument("--num_euler_timesteps", type=int, default=100)
    parser.add_argument("--lr_num_cycles", type=int, default=1)
    parser.add_argument("--lr_power", type=float, default=1.0)
    parser.add_argument("--not_apply_cfg_solver", action="store_true")
    parser.add_argument("--distill_cfg", type=float, default=5.0)
    parser.add_argument("--scheduler_type", type=str, default="pcm")
    parser.add_argument("--linear_quadratic_threshold", type=float, default=0.025)
    parser.add_argument("--adv_weight", type=float, default=0.1)
    parser.add_argument("--discriminator_head_stride", type=int, default=2)
    parser.add_argument("--linear_range", type=float, default=0.5)
    parser.add_argument("--weight_decay", type=float, default=0.001)
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--multi_phased_distill_schedule", type=str, default=None)
    parser.add_argument("--pred_decay_weight", type=float, default=0.0)
    parser.add_argument("--pred_decay_type", default="l1")
    parser.add_argument("--hunyuan_teacher_disable_cfg", action="store_true")
    parser.add_argument("--master_weight_type", type=str, default="fp32")
    # 新增 REPA 对齐损失参数
    parser.add_argument("--align_loss_weight", type=float, default=1,
                        help="Weight for the DINOv2 REPA alignment loss. Set >0 to enable.")
    parser.add_argument("--align_layer_idx", type=int, default=-5,
                        help="Index of the transformer block from which to extract features for alignment (0-indexed). "
                             "Use -1 for the last block.")
    parser.add_argument("--u_w", type=float, default=1,
                        help="")
    args = parser.parse_args()
    main(args)