"""Render the methodology Craftax-Classic observation figure.

Outputs two PNGs to thesis/figures/screenshots/:
  - methodology-craftax-observation-native.png   (63x63, upscaled 5x to 315x315)
  - methodology-craftax-observation-blurred.png  (same scene, Gaussian blur sigma=2.0)

Run from this sub-project's root:
    uv run python scripts/render_thesis_craftax_observation.py
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from exp6.environments.craftax_wrapper import CraftaxWrapper

SEED = 42
UPSCALE = 5
BLUR_SIGMA = 2.0
OUT_DIR = Path(__file__).resolve().parents[2] / "thesis" / "figures" / "screenshots"


def upscale_nearest(img_uint8: np.ndarray, factor: int) -> np.ndarray:
    h, w = img_uint8.shape[:2]
    return np.array(Image.fromarray(img_uint8).resize((w * factor, h * factor), Image.NEAREST))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = CraftaxWrapper(seed=SEED, max_episode_steps=500)
    obs, _ = env.reset(seed=SEED)
    obs_uint8 = (obs * 255).astype(np.uint8)

    native = upscale_nearest(obs_uint8, UPSCALE)
    Image.fromarray(native).save(OUT_DIR / "methodology-craftax-observation-native.png")

    ksize = int(np.ceil(BLUR_SIGMA * 3)) * 2 + 1
    blurred = cv2.GaussianBlur(obs, (ksize, ksize), sigmaX=BLUR_SIGMA, sigmaY=BLUR_SIGMA)
    blurred_uint8 = np.clip(blurred * 255, 0, 255).astype(np.uint8)
    blurred_up = upscale_nearest(blurred_uint8, UPSCALE)
    Image.fromarray(blurred_up).save(OUT_DIR / "methodology-craftax-observation-blurred.png")

    print(f"wrote: {OUT_DIR / 'methodology-craftax-observation-native.png'}")
    print(f"wrote: {OUT_DIR / 'methodology-craftax-observation-blurred.png'}")


if __name__ == "__main__":
    main()
