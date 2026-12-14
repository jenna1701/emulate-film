import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter

PRESETS = {
    "night": {
        "matrix": [
            [0.99,  0.02, -0.01],
            [-0.01, 0.99,  0.02],
            [-0.01, 0.03,  1.00],
        ],
        "contrast": 1.14,
        "black_lift": 0.018,
        "highlight_rolloff": 0.75,
        "halation_threshold": 0.78,
        "halation_strength": 0.70,
        "shadow_tint": [-0.012, 0.018, 0.028],
        "highlight_tint": [0.015, 0.008, -0.005],
        "grain": 0.035,
        "grain_blur": 0.60,
    },
    "daylight": {
        "matrix": [
            [0.88,  0.02, -0.02],
            [-0.01, 0.98,  0.04],
            [-0.02, 0.06,  1.16],
        ],
        "contrast": 1.12,
        "black_lift": 0.018,
        "highlight_rolloff": 0.85,
        "halation_threshold": 0.90,
        "halation_strength": 0.45,
        "shadow_tint": [-0.018, 0.014, 0.038],
        "highlight_tint": [-0.012, 0.002, 0.020],
        "grain": 0.025,
        "grain_blur": 0.55,
    },
    "warm-filter": {
        "matrix": [
            [1.04,  0.02, -0.02],
            [0.00,  0.99,  0.01],
            [-0.02, 0.02,  0.94],
        ],
        "contrast": 1.12,
        "black_lift": 0.018,
        "highlight_rolloff": 0.85,
        "halation_threshold": 0.85,
        "halation_strength": 0.55,
        "shadow_tint": [-0.004, 0.004, 0.006],
        "highlight_tint": [0.016, 0.008, -0.006],
        "grain": 0.030,
        "grain_blur": 0.58,
    },
    "fluorescent": {
        "matrix": [
            [0.98,  0.03, -0.01],
            [0.01,  0.94,  0.03],
            [-0.01, 0.04,  1.02],
        ],
        "contrast": 1.15,
        "black_lift": 0.020,
        "highlight_rolloff": 0.75,
        "halation_threshold": 0.78,
        "halation_strength": 0.75,
        "shadow_tint": [-0.010, 0.010, 0.022],
        "highlight_tint": [0.010, 0.005, -0.004],
        "grain": 0.040,
        "grain_blur": 0.62,
    },
    "pushed": {
        "matrix": [
            [1.00,  0.03, -0.03],
            [-0.02, 1.01,  0.02],
            [-0.02, 0.05,  1.03],
        ],
        "contrast": 1.28,
        "black_lift": 0.012,
        "highlight_rolloff": 0.65,
        "halation_threshold": 0.74,
        "halation_strength": 0.85,
        "shadow_tint": [-0.015, 0.020, 0.032],
        "highlight_tint": [0.018, 0.008, -0.006],
        "grain": 0.055,
        "grain_blur": 0.78,
    },
}


def parse_matrix(matrix_str: str) -> np.ndarray:
    """Parse 9 comma-, semicolon-, or space-separated floats into a 3x3 float32 matrix."""
    cleaned = matrix_str.replace(",", " ").replace(";", " ")
    values = [float(x) for x in cleaned.split()]
    if len(values) != 9:
        raise argparse.ArgumentTypeError(
            f"Matrix must contain exactly 9 numbers (got {len(values)})."
        )
    return np.array(values, dtype=np.float32).reshape(3, 3)


def srgb_to_linear(img: np.ndarray) -> np.ndarray:
    img = np.clip(img, 0.0, 1.0)
    return np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(img: np.ndarray) -> np.ndarray:
    img = np.clip(img, 0.0, 1.0)
    return np.where(img <= 0.0031308, img * 12.92, 1.055 * (img ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def soft_highlight_shoulder(linear_img: np.ndarray, rolloff: float) -> np.ndarray:
    """C2-continuous hyperbolic-tangent shoulder in linear light that rolls off values > 1.0."""
    if rolloff <= 0.0:
        return np.clip(linear_img, 0.0, 1.0)
    knee = 1.0 / (1.0 + rolloff)
    headroom = 1.0 - knee
    above = np.maximum(linear_img - knee, 0.0)
    compressed = knee + headroom * np.tanh(above / headroom)
    return np.where(linear_img > knee, compressed, np.maximum(linear_img, 0.0)).astype(np.float32)


def apply_halation(linear_img: np.ndarray, threshold: float, strength: float) -> np.ndarray:
    if strength <= 0.0 or threshold >= 1.0:
        return linear_img
    threshold = float(np.clip(threshold, 0.0, 0.999))
    h, w, _ = linear_img.shape
    scale = max(h, w) / 1000.0

    # Use max channel so bright red/blue neon signs trigger halation, not just green-heavy white
    intensity = np.max(linear_img, axis=-1)
    highlights = np.maximum(intensity - threshold, 0.0) / (1.0 - threshold)

    glow_tight = gaussian_filter(highlights, sigma=4.0 * scale)
    glow_wide = gaussian_filter(highlights, sigma=18.0 * scale)
    glow = (0.6 * glow_tight + 0.4 * glow_wide).astype(np.float32)

    halation_layer = np.zeros_like(linear_img)
    halation_layer[..., 0] = glow * 1.00 * strength
    halation_layer[..., 1] = glow * 0.18 * strength
    halation_layer[..., 2] = glow * 0.02 * strength

    return linear_img + halation_layer


def apply_color_and_tone(
    linear_img: np.ndarray,
    matrix: np.ndarray,
    contrast: float,
    black_lift: float,
    highlight_rolloff: float,
    shadow_tint: np.ndarray,
    highlight_tint: np.ndarray,
) -> np.ndarray:
    # 1. Spectral cross-talk matrix in linear light (no premature upper clipping)
    linear = np.einsum("ij,hwj->hwi", matrix, linear_img)
    linear = np.maximum(linear, 0.0)

    # 2. Smooth color-negative highlight shoulder in linear light (handles halation/gain > 1.0)
    linear = soft_highlight_shoulder(linear, rolloff=highlight_rolloff)
    img = linear_to_srgb(linear)

    # 3. Characteristic H&D tone curve
    if contrast > 1e-4:
        img = 1.0 / (1.0 + np.exp(-contrast * 6.0 * (img - 0.5)))
        low = 1.0 / (1.0 + np.exp(contrast * 3.0))
        high = 1.0 / (1.0 + np.exp(-contrast * 3.0))
        img = (img - low) / (high - low)

    black_lift = float(np.clip(black_lift, 0.0, 0.5))
    img = black_lift + img * (1.0 - black_lift)

    # 4. Preset-specific shadow / highlight split-toning
    lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    shadow_mask = ((1.0 - lum) ** 2.2)[..., None]
    highlight_mask = (lum ** 2.2)[..., None]

    img = img + shadow_mask * shadow_tint + highlight_mask * highlight_tint
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def apply_film_grain(
    srgb_img: np.ndarray, amount: float, grain_blur: float = 0.60, seed: int = 42
) -> np.ndarray:
    if amount <= 0.0:
        return srgb_img

    rng = np.random.default_rng(seed)
    h, w, _ = srgb_img.shape
    res_scale = float(np.clip(max(h, w) / 1500.0, 0.5, 2.5))
    sigma = grain_blur * res_scale

    mono_noise = rng.normal(0.0, 1.0, (h, w, 1)).astype(np.float32)
    color_noise = rng.normal(0.0, 0.25, (h, w, 3)).astype(np.float32)
    grain = gaussian_filter(mono_noise + color_noise, sigma=(sigma, sigma, 0.0))

    lum = (0.2126 * srgb_img[..., 0] + 0.7152 * srgb_img[..., 1] + 0.0722 * srgb_img[..., 2])[..., None]
    midtone_weight = 4.0 * lum * (1.0 - lum)

    return np.clip(srgb_img + grain * amount * midtone_weight, 0.0, 1.0).astype(np.float32)


def save_image(srgb: np.ndarray, output_path: str) -> None:
    out_uint8 = (np.clip(srgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    out_img = Image.fromarray(out_uint8)
    ext = Path(output_path).suffix.lower()
    if ext in {".jpg", ".jpeg", ".webp"}:
        out_img.save(output_path, quality=95)
    else:
        out_img.save(output_path)


def emulate_cinestill_800t(
    input_path: str,
    output_path: str,
    matrix: np.ndarray,
    halation_threshold: float,
    halation_strength: float,
    grain_amount: float,
    contrast: float = 1.14,
    black_lift: float = 0.018,
    highlight_rolloff: float = 0.75,
    shadow_tint: np.ndarray | None = None,
    highlight_tint: np.ndarray | None = None,
    grain_blur: float = 0.60,
) -> None:
    if shadow_tint is None:
        shadow_tint = np.array([-0.012, 0.018, 0.028], dtype=np.float32)
    if highlight_tint is None:
        highlight_tint = np.array([0.015, 0.008, -0.005], dtype=np.float32)

    with Image.open(input_path) as raw_img:
        pil_img = ImageOps.exif_transpose(raw_img).convert("RGB")
    srgb = np.asarray(pil_img, dtype=np.float32) / 255.0

    linear = srgb_to_linear(srgb)
    linear = apply_halation(linear, threshold=halation_threshold, strength=halation_strength)

    srgb = apply_color_and_tone(
        linear,
        matrix=matrix,
        contrast=contrast,
        black_lift=black_lift,
        highlight_rolloff=highlight_rolloff,
        shadow_tint=shadow_tint,
        highlight_tint=highlight_tint,
    )
    srgb = apply_film_grain(srgb, amount=grain_amount, grain_blur=grain_blur)

    save_image(srgb, output_path)
    print(f"Saved Cinestill 800T emulation to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Emulate Cinestill 800T film stock.")
    parser.add_argument("input", nargs="?", default="input.jpg", help="Input image path")
    parser.add_argument("-o", "--output", default="output_cinestill_800t.jpg", help="Output image path")
    parser.add_argument(
        "-p",
        "--preset",
        choices=PRESETS.keys(),
        default="night",
        help="Lighting preset (default: night)",
    )
    parser.add_argument(
        "-m",
        "--matrix",
        type=parse_matrix,
        default=None,
        help="Custom 3x3 matrix (overrides preset matrix)",
    )
    parser.add_argument("--contrast", type=float, default=None, help="Override S-curve contrast")
    parser.add_argument("--halation-threshold", type=float, default=None, help="Override halation threshold [0-1]")
    parser.add_argument("--halation-strength", type=float, default=None, help="Override halation strength")
    parser.add_argument("--grain", type=float, default=None, help="Override film grain intensity")

    args = parser.parse_args()
    cfg = PRESETS[args.preset]

    matrix = args.matrix if args.matrix is not None else np.array(cfg["matrix"], dtype=np.float32)
    contrast = args.contrast if args.contrast is not None else cfg["contrast"]
    threshold = args.halation_threshold if args.halation_threshold is not None else cfg["halation_threshold"]
    strength = args.halation_strength if args.halation_strength is not None else cfg["halation_strength"]
    grain = args.grain if args.grain is not None else cfg["grain"]

    emulate_cinestill_800t(
        input_path=args.input,
        output_path=args.output,
        matrix=matrix,
        halation_threshold=threshold,
        halation_strength=strength,
        grain_amount=grain,
        contrast=contrast,
        black_lift=cfg["black_lift"],
        highlight_rolloff=cfg["highlight_rolloff"],
        shadow_tint=np.array(cfg["shadow_tint"], dtype=np.float32),
        highlight_tint=np.array(cfg["highlight_tint"], dtype=np.float32),
        grain_blur=cfg["grain_blur"],
    )


if __name__ == "__main__":
    main()