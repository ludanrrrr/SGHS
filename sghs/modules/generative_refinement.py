# generative_refinement.py
from dataclasses import dataclass
from typing import Dict, Any, Tuple, Optional

import torch
import torch.nn.functional as F

from transformers import CLIPTextModel, AutoTokenizer
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    UNet2DConditionModel,
    StableDiffusionInpaintPipeline,
    UniPCMultistepScheduler,
)
from diffusers.loaders import LoraLoaderMixin
from diffusers.models.attention_processor import (
    AttnAddedKVProcessor,
    AttnAddedKVProcessor2_0,
    LoRAAttnAddedKVProcessor,
    LoRAAttnProcessor,
    LoRAAttnProcessor2_0,
    SlicedAttnAddedKVProcessor,
)

from edge_enhancement_module import FixedEdgeGuidedEnhancementModule
import torchvision.transforms.v2 as transforms_v2

from procossing import preprocessing_test  # 用于 test 预处理


# ---------- 简化版边缘特征提取，与训练脚本保持一致 ----------

def extract_edge_features_fixed(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    
    images = images.to(device=device, dtype=torch.float32)

    if images.min() < -0.1:
        images_norm = (images + 1) / 2
    else:
        images_norm = torch.clamp(images, 0, 1)

    if images_norm.shape[1] == 3:
        gray = (
            0.299 * images_norm[:, 0:1] +
            0.587 * images_norm[:, 1:2] +
            0.114 * images_norm[:, 2:3]
        )
    else:
        gray = images_norm

    b, c, h, w = gray.shape

    if w > 1:
        edge_h = torch.abs(gray[:, :, :, 1:] - gray[:, :, :, :-1])
        edge_h = F.pad(edge_h, (0, 1, 0, 0), mode="constant", value=0)
    else:
        edge_h = torch.zeros_like(gray)

    if h > 1:
        edge_v = torch.abs(gray[:, :, 1:, :] - gray[:, :, :-1, :])
        edge_v = F.pad(edge_v, (0, 0, 0, 1), mode="constant", value=0)
    else:
        edge_v = torch.zeros_like(gray)

    edge = (edge_h + edge_v) / 2.0
    return torch.clamp(edge, 0, 1)


# ---------- 配置与主类 ----------

@dataclass
class RefinementConfig:
    pretrained_model_name_or_path: str
    revision: Optional[str] = None
    identifier: str = "<A>"
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_bias: str = "none"
    unet_lr: float = 2e-4
    text_lr: float = 4e-5


class GenerativeRefinement:
  

    def __init__(self, cfg: RefinementConfig, device: str = "cuda") -> None:
        self.cfg = cfg
        self.device = torch.device(device)

        # --- 基础 Stable Diffusion 组件 ---
        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.pretrained_model_name_or_path,
            subfolder="tokenizer",
            revision=cfg.revision,
            use_fast=False,
        )
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            cfg.pretrained_model_name_or_path, subfolder="scheduler"
        )
        self.vae = AutoencoderKL.from_pretrained(
            cfg.pretrained_model_name_or_path, subfolder="vae", revision=cfg.revision
        )
        self.unet = UNet2DConditionModel.from_pretrained(
            cfg.pretrained_model_name_or_path, subfolder="unet", revision=cfg.revision
        )
        self.text_encoder = CLIPTextModel.from_pretrained(
            cfg.pretrained_model_name_or_path, subfolder="text_encoder", revision=cfg.revision
        )

        self.vae.requires_grad_(False)
        self.unet.requires_grad_(False)
        self.text_encoder.requires_grad_(False)

        self.vae.to(self.device)
        self.unet.to(self.device)
        self.text_encoder.to(self.device)

        # --- LoRA 注入 ---
        self._inject_lora()

        # --- EGA 模块 ---
        self.ega_module = FixedEdgeGuidedEnhancementModule(in_channels=3).to(self.device)

        # --- 一些默认参数 ---
        self.weight_dtype = torch.float32
        self.latent_scale = 0.18215

    # ---------- LoRA 相关 ----------

    def _inject_lora(self) -> None:
        """
        在 UNet 的 attention 中注入 LoRA 模块，接口和你当前训练脚本一致。
        """
        unet_lora_attn_procs = {}
        self.unet_lora_parameters = []

        for name, attn_processor in self.unet.attn_processors.items():
            cross_attention_dim = None if name.endswith("attn1.processor") else self.unet.config.cross_attention_dim
            if name.startswith("mid_block"):
                hidden_size = self.unet.config.block_out_channels[-1]
            elif name.startswith("up_blocks"):
                block_id = int(name[len("up_blocks.")])
                hidden_size = list(reversed(self.unet.config.block_out_channels))[block_id]
            elif name.startswith("down_blocks"):
                block_id = int(name[len("down_blocks.")])
                hidden_size = self.unet.config.block_out_channels[block_id]
            else:
                continue

            if isinstance(
                attn_processor,
                (AttnAddedKVProcessor, SlicedAttnAddedKVProcessor, AttnAddedKVProcessor2_0),
            ):
                lora_attn_processor_class = LoRAAttnAddedKVProcessor
            else:
                lora_attn_processor_class = (
                    LoRAAttnProcessor2_0 if hasattr(F, "scaled_dot_product_attention") else LoRAAttnProcessor
                )

            module = lora_attn_processor_class(
                hidden_size=hidden_size,
                cross_attention_dim=cross_attention_dim,
                rank=self.cfg.lora_rank,
                lora_alpha=self.cfg.lora_alpha,
                lora_dropout=self.cfg.lora_dropout,
                bias=self.cfg.lora_bias,
            )
            unet_lora_attn_procs[name] = module
            self.unet_lora_parameters.extend(module.parameters())

        self.unet.set_attn_processor(unet_lora_attn_procs)

        # Text encoder LoRA
        self.text_lora_parameters = LoraLoaderMixin._modify_text_encoder(
            self.text_encoder, dtype=torch.float32, rank=self.cfg.lora_rank
        )

    # ---------- 单步训练 ----------

    def training_step(
        self,
        batch: Dict[str, torch.Tensor],
        global_step: int,
        use_ega: bool = True,
        ega_weight: float = 0.2,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        执行单个训练 step，包含：
          - 标准 diffusion MSE loss
          - 可选的 image-space EGA loss（结构 + 颜色）

        Args:
            batch: 来自 DataLoader 的 batch，字段与当前 train.py 一致：
                   input_ids, images, masks, weightings, conditioning_images
            global_step: 当前迭代步数，用于控制何时启用 EGA
        """
        images = batch["images"].to(self.device, dtype=self.weight_dtype)
        masks = batch["masks"].to(self.device, dtype=self.weight_dtype)
        weightings = batch["weightings"].to(self.device, dtype=self.weight_dtype)
        cond_images = batch["conditioning_images"].to(self.device, dtype=self.weight_dtype)

        # --- latent 编码 ---
        latents = self.vae.encode(images).latent_dist.sample() * self.latent_scale
        cond_latents = self.vae.encode(cond_images).latent_dist.sample() * self.latent_scale

        masks = F.interpolate(masks, size=latents.shape[2:])
        weightings = F.interpolate(weightings, size=latents.shape[2:])

        # --- 加噪 ---
        noise = torch.randn_like(latents)
        bsz = latents.shape[0]
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (bsz,), device=self.device
        ).long()
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

        inputs = torch.cat([noisy_latents, masks, cond_latents], dim=1)
        encoder_hidden_states = self.text_encoder(batch["input_ids"].to(self.device))[0]

        # --- UNet 预测 ---
        model_pred = self.unet(inputs, timesteps, encoder_hidden_states).sample

        # --- 基础 MSE loss ---
        base_loss = (weightings * F.mse_loss(model_pred.float(), noise.float(), reduction="none")).mean()

        # --- 可选 EGA loss ---
        ega_loss = torch.tensor(0.0, device=self.device)
        color_loss = torch.tensor(0.0, device=self.device)

        if use_ega and global_step > 50:
            with torch.no_grad():
                pred_images = self.vae.decode(latents / self.latent_scale).sample
                pred_images = torch.clamp((pred_images + 1) / 2, 0, 1)

                gt_images = torch.clamp((images + 1) / 2, 0, 1)

            edge_feats = extract_edge_features_fixed(pred_images, self.device)
            enhanced = self.ega_module(pred_images, edge_feats)
            enhanced = torch.clamp(enhanced, 0, 1)

            struct_loss = F.l1_loss(enhanced, gt_images)
            enhanced_mean = torch.mean(enhanced, dim=[2, 3])
            gt_mean = torch.mean(gt_images, dim=[2, 3])
            color_loss = F.l1_loss(enhanced_mean, gt_mean)

            ega_loss = struct_loss + 0.2 * color_loss

        if ega_loss.item() > 0:
            total_loss = base_loss + ega_weight * ega_loss
        else:
            total_loss = base_loss

        logs = {
            "loss": float(total_loss.detach().cpu()),
            "base_loss": float(base_loss.detach().cpu()),
            "ega_loss": float(ega_loss.detach().cpu()),
            "color_loss": float(color_loss.detach().cpu()),
        }
        return total_loss, logs

    # ---------- 推理 / 测试 ----------

    def _build_inpaint_pipeline(self, lora_path: Optional[str] = None) -> StableDiffusionInpaintPipeline:
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            self.cfg.pretrained_model_name_or_path,
            torch_dtype=torch.float16,
        )
        if lora_path is not None:
            pipe.load_lora_weights(lora_path)
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        pipe = pipe.to(self.device)
        return pipe

    @torch.no_grad()
    def infer_from_warp_pair(
        self,
        warp1,
        warp2,
        mask1,
        mask2,
        prompt: Optional[str] = None,
        lora_path: Optional[str] = None,
        use_ega: bool = True,
        num_inference_steps: int = 50,
    ):
        """
        对一组 (warp1, warp2, mask1, mask2) 做推理，内部调用 preprocessing_test 与 EGA。:contentReference[oaicite:9]{index=9}
        """
        if prompt is None:
            prompt = self.cfg.identifier

        image, mask_image = preprocessing_test(warp1, warp2, mask1, mask2)

        pipe = self._build_inpaint_pipeline(lora_path=lora_path)
        generator = torch.Generator(device=self.device)

        base_result = pipe(
            prompt=prompt,
            image=image,
            mask_image=mask_image,
            num_inference_steps=num_inference_steps,
            generator=generator,
            height=512,
            width=1024,
        ).images[0]

        if not use_ega:
            return base_result

        # EGA 后处理
        tensor = transforms_v2.ToTensor()(base_result).unsqueeze(0).to(self.device)
        tensor = torch.clamp(tensor, 0, 1)
        edge_feat = extract_edge_features_fixed(tensor, self.device)
        enhanced = self.ega_module(tensor, edge_feat)
        enhanced = torch.clamp(enhanced, 0, 1)
        enhanced_img = transforms_v2.ToPILImage()(enhanced.squeeze(0).cpu())
        return enhanced_img
