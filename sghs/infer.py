# infer.py
import argparse
from pathlib import Path

import cv2

from sghs.modules.generative_refinement import GenerativeRefinement, RefinementConfig


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warp1", type=str, required=True)
    parser.add_argument("--warp2", type=str, required=True)
    parser.add_argument("--mask1", type=str, required=True)
    parser.add_argument("--mask2", type=str, required=True)
    parser.add_argument("--lora", type=str, default=None)
    parser.add_argument("--output", type=str, default="result.png")
    parser.add_argument(
        "--pretrained_model",
        type=str,
        default="runwayml/stable-diffusion-inpainting",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    warp1 = cv2.imread(args.warp1)
    warp2 = cv2.imread(args.warp2)
    mask1 = cv2.imread(args.mask1, cv2.IMREAD_GRAYSCALE)
    mask2 = cv2.imread(args.mask2, cv2.IMREAD_GRAYSCALE)

    cfg = RefinementConfig(
        pretrained_model_name_or_path=args.pretrained_model,
        identifier="<A>",
    )
    refiner = GenerativeRefinement(cfg, device="cuda")

    result = refiner.infer_from_warp_pair(
        warp1=warp1,
        warp2=warp2,
        mask1=mask1,
        mask2=mask2,
        lora_path=args.lora,
        use_ega=True,
    )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)
    print(f"Saved result to {args.output}")


if __name__ == "__main__":
    main()
