# SGHS: Semantically-Guided Homography Stitching (Reference Implementation)



The goal of this repository is to **expose the overall pipeline and module
interfaces**, rather than to provide a fully optimized production system.

## Project structure

```text
sghs/
  modules/
    semantic_alignment.py    # feature-based alignment (Stage 1)
    data_preparation.py      # dataset & preprocessing (Stage 2)
    generative_refinement.py # diffusion + LoRA + EGA (Stage 3)
  train.py                   # main training loop
  infer.py                   # demo inference on warp/mask pairs
configs/                     # optional config files
