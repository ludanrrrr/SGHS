# train.py
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import torch
from torch.utils.tensorboard import SummaryWriter

from sghs.modules.data_preparation import DataPreparation, DataPreparationConfig
from sghs.modules.generative_refinement import GenerativeRefinement, RefinementConfig


@dataclass
class TrainConfig:
    # data
    train_root: str = "train"  # 你的训练数据目录
    batch_size: int = 4
    num_workers: int = 4
    resolution_h: int = 512
    resolution_w: int = 1024

    # model
    pretrained_model_name_or_path: str = "runwayml/stable-diffusion-inpainting"
    revision: Optional[str] = None
    identifier: str = "<A>"

    # training
    num_train_steps: int = 1000
    log_every: int = 10
    save_every: int = 200
    lr_unet: float = 2e-4
    lr_text: float = 4e-5
    output_dir: str = "checkpoints"

    # EGA
    use_ega: bool = True
    ega_weight: float = 0.2


def main(cfg: TrainConfig):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(cfg.output_dir, exist_ok=True)

    # ---------- 数据准备 ----------
    dp_cfg = DataPreparationConfig(
        train_root=cfg.train_root,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        resolution=(cfg.resolution_h, cfg.resolution_w),
        prompt_identifier=cfg.identifier,
    )

    # 先用 RefinementConfig 里的 tokenizer，再传给 DataPreparation
    ref_cfg = RefinementConfig(
        pretrained_model_name_or_path=cfg.pretrained_model_name_or_path,
        revision=cfg.revision,
        identifier=cfg.identifier,
        unet_lr=cfg.lr_unet,
        text_lr=cfg.lr_text,
    )
    refiner = GenerativeRefinement(ref_cfg, device=device)

    data_prep = DataPreparation(dp_cfg, tokenizer=refiner.tokenizer)
    train_loader = data_prep.build_train_dataloader()

    # ---------- 优化器 ----------
    optimizer = torch.optim.AdamW(
        [
            {"params": refiner.unet_lora_parameters, "lr": cfg.lr_unet},
            {"params": refiner.text_lora_parameters, "lr": cfg.lr_text},
        ],
        weight_decay=1e-2,
    )

    # ---------- 日志 ----------
    writer = SummaryWriter(log_dir=Path(cfg.output_dir) / "logs")
    global_step = 0

    # ---------- 训练循环 ----------
    while global_step < cfg.num_train_steps:
        for batch in train_loader:
            global_step += 1
            optimizer.zero_grad(set_to_none=True)

            loss, logs = refiner.training_step(
                batch=batch,
                global_step=global_step,
                use_ega=cfg.use_ega,
                ega_weight=cfg.ega_weight,
            )
            loss.backward()
            optimizer.step()

            # logging
            if global_step % cfg.log_every == 0:
                print(
                    f"[step {global_step}] "
                    f"loss={logs['loss']:.4f} "
                    f"base={logs['base_loss']:.4f} "
                    f"ega={logs['ega_loss']:.4f}"
                )
                for k, v in logs.items():
                    writer.add_scalar(k, v, global_step)

            # save
            if global_step % cfg.save_every == 0:
                ckpt_dir = Path(cfg.output_dir) / f"step_{global_step}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                refiner.unet.save_attn_procs(ckpt_dir / "unet_lora")
                refiner.text_encoder.save_pretrained(ckpt_dir / "text_encoder")
                torch.save(asdict(cfg), ckpt_dir / "train_config.pt")
                print(f"Saved checkpoint to {ckpt_dir}")

            if global_step >= cfg.num_train_steps:
                break

    writer.close()
    print("Training finished.")


if __name__ == "__main__":
    cfg = TrainConfig()
    main(cfg)
