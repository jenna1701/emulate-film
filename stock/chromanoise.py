"""A fictional color-negative stock with independently textured dye layers."""

import argparse

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter

from portra_400 import apply_portra_tone_and_color, parse_matrix, save_image


BASE = {
    "label": "Standard Daylight",
    "matrix": [[1.02, 0.01, -0.02], [0.00, 1.00, 0.00], [-0.01, 0.02, 0.98]],
    "exposure_ev": 0.0,
    "contrast": 1.06,
    "black_lift": 0.015,
    "highlight_rolloff": 0.85,
    "subtractive_sat": 0.08,
    "sat_boost": 1.02,
    "halation_threshold": 1.0,
    "halation_strength": 0.0,
    "shadow_tint": [0.0, 0.002, 0.004],
    "highlight_tint": [0.008, 0.004, -0.003],
    "grain": 0.1,
    "grain_blur": 0.6,
    "chroma_noise": 0.0,
    "layer_size": [0.65, 1.0, 1.5],
    "layer_clumping": [0.1, 0.2, 0.35],
    "layer_density": [0.75, 1.0, 1.35],
    "dye_coupling": [[1.0, 0.08, 0.03], [0.05, 1.0, 0.08], [0.02, 0.08, 1.0]],
}

PRESETS = {
    "chromanoise": dict(BASE),
    "overexposed": dict(
        BASE, label="Overexposed", exposure_ev=0.4, contrast=0.96,
        highlight_rolloff=1.15, sat_boost=0.95, grain=0.03,
    ),
    "golden-hour": dict(
        BASE, label="Golden Hour",
        matrix=[[1.05, 0.02, -0.02], [0.01, 1.0, -0.01], [-0.02, 0.02, 0.96]],
        highlight_tint=[0.02, 0.01, -0.01], grain=0.045,
    ),
    "tungsten": dict(
        BASE, label="Tungsten",
        matrix=[[0.96, 0.02, 0.02], [0.0, 1.0, 0.0], [-0.01, 0.02, 1.04]],
        shadow_tint=[-0.004, 0.002, 0.012], grain=0.05,
    ),
    "pushed": dict(
        BASE, label="Pushed", contrast=1.18, black_lift=0.01,
        highlight_rolloff=0.75, grain=0.065, grain_blur=0.75,
    ),
    "desaturated": dict(
        BASE, label="Desaturated", sat_boost=0.01, grain=0.3,
    ),
}


def apply_chromanoise_grain(
    srgb_img: np.ndarray, amount: float, grain_blur: float,
    layer_size: list, layer_clumping: list, layer_density: list,
    dye_coupling: list, seed: int = 42,
) -> np.ndarray:
    """Approximate independent layer texture and cross-layer dye response in sRGB."""
    if amount <= 0.0:
        return srgb_img

    h, w, _ = srgb_img.shape
    scale = np.clip(max(h, w) / 1500.0, 0.5, 2.5)
    rng = np.random.default_rng(seed)
    layers = np.empty_like(srgb_img)
    for channel in range(3):
        raw = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
        sigma = grain_blur * layer_size[channel] * scale
        fine = gaussian_filter(raw, sigma=sigma, mode="nearest")
        coarse = gaussian_filter(raw, sigma=2.0 * sigma, mode="nearest")
        clump = layer_clumping[channel]
        weight = 4.0 * srgb_img[..., channel] * (1.0 - srgb_img[..., channel])
        layers[..., channel] = ((1.0 - clump) * fine + clump * coarse) * layer_density[channel] * weight

    coupled = np.einsum("ij,hwj->hwi", np.asarray(dye_coupling, dtype=np.float32), layers)
    return np.clip(srgb_img + amount * coupled, 0.0, 1.0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Emulate a fictional Chromanoise color-negative stock.")
    parser.add_argument("input", nargs="?", default="input.jpg", help="Input image path")
    parser.add_argument("-o", "--output", default="output_chromanoise.jpg", help="Output image path")
    parser.add_argument("-p", "--preset", choices=PRESETS.keys(), default="chromanoise")
    parser.add_argument("-m", "--matrix", type=parse_matrix, help="Custom 3x3 matrix")
    parser.add_argument("--contrast", type=float, help="Override S-curve contrast")
    parser.add_argument("--rolloff", type=float, help="Override highlight shoulder")
    parser.add_argument("--density", type=float, help="Override subtractive saturation")
    parser.add_argument("--grain", type=float, help="Override Chromanoise grain intensity")
    args = parser.parse_args()
    cfg = PRESETS[args.preset]

    with Image.open(args.input) as image:
        srgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.float32) / 255.0
    srgb = apply_portra_tone_and_color(
        srgb,
        matrix=args.matrix if args.matrix is not None else np.asarray(cfg["matrix"], dtype=np.float32),
        contrast=args.contrast if args.contrast is not None else cfg["contrast"],
        black_lift=cfg["black_lift"],
        highlight_rolloff=args.rolloff if args.rolloff is not None else cfg["highlight_rolloff"],
        subtractive_sat=args.density if args.density is not None else cfg["subtractive_sat"],
        sat_boost=cfg["sat_boost"],
        shadow_tint=np.asarray(cfg["shadow_tint"], dtype=np.float32),
        highlight_tint=np.asarray(cfg["highlight_tint"], dtype=np.float32),
        exposure_ev=cfg["exposure_ev"],
    )
    srgb = apply_chromanoise_grain(
        srgb, args.grain if args.grain is not None else cfg["grain"], cfg["grain_blur"],
        cfg["layer_size"], cfg["layer_clumping"], cfg["layer_density"], cfg["dye_coupling"],
    )
    save_image(srgb, args.output)
    print(f"Saved Chromanoise emulation to {args.output}")


if __name__ == "__main__":
    main()
