import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter

PRESETS = {
    "ektar100": {
        "matrix": [
            [1.07,  0.01, -0.06],
            [-0.02, 1.01,  0.01],
            [-0.03, 0.03,  1.02],
        ],
        "exposure_ev": 0.0,
        "contrast": 1.22,
        "black_lift": 0.008,
        "highlight_rolloff": 0.80,
        "subtractive_sat": 0.22,
        "sat_boost": 1.18,
        "shadow_tint": [-0.012, 0.004, 0.020],
        "highlight_tint": [0.004, 0.002, -0.002],
        "grain": 0.009,
        "grain_blur": 0.35,
    },
    "golden-hour": {
        "matrix": [
            [1.09,  0.02, -0.06],
            [-0.01, 0.99,  0.01],
            [-0.03, 0.02,  0.98],
        ],
        "exposure_ev": 0.0,
        "contrast": 1.24,
        "black_lift": 0.006,
        "highlight_rolloff": 0.85,
        "subtractive_sat": 0.24,
        "sat_boost": 1.20,
        "shadow_tint": [-0.014, 0.005, 0.022],
        "highlight_tint": [0.024, 0.011, -0.014],
        "grain": 0.009,
        "grain_blur": 0.35,
    },
    "coastal": {
        "matrix": [
            [1.04,  0.01, -0.04],
            [-0.02, 1.01,  0.02],
            [-0.02, 0.04,  1.03],
        ],
        "exposure_ev": 0.0,
        "contrast": 1.20,
        "black_lift": 0.010,
        "highlight_rolloff": 0.95,
        "subtractive_sat": 0.20,
        "sat_boost": 1.16,
        "shadow_tint": [-0.012, 0.007, 0.020],
        "highlight_tint": [0.000, 0.002, 0.004],
        "grain": 0.009,
        "grain_blur": 0.35,
    },
    "portrait-safe": {
        "matrix": [
            [1.01,  0.02, -0.02],
            [0.00,  1.00,  0.00],
            [-0.02, 0.02,  1.00],
        ],
        "exposure_ev": 0.0,
        "contrast": 1.12,
        "black_lift": 0.012,
        "highlight_rolloff": 0.85,
        "subtractive_sat": 0.12,
        "sat_boost": 1.06,
        "shadow_tint": [-0.003, 0.003, 0.005],
        "highlight_tint": [0.008, 0.005, -0.003],
        "grain": 0.010,
        "grain_blur": 0.35,
    },
    "overexposed": {
        "matrix": [
            [1.05,  0.02, -0.05],
            [-0.01, 1.00,  0.01],
            [-0.02, 0.03,  1.01],
        ],
        "exposure_ev": 0.35,
        "contrast": 1.08,
        "black_lift": 0.016,
        "highlight_rolloff": 1.05,
        "subtractive_sat": 0.14,
        "sat_boost": 1.08,
        "shadow_tint": [-0.006, 0.005, 0.010],
        "highlight_tint": [0.006, 0.004, -0.002],
        "grain": 0.006,
        "grain_blur": 0.32,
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
    """
    C2-continuous hyperbolic-tangent shoulder in linear light so bright clouds,
    sand, and reflections compress smoothly without discontinuities or clipping.
    """
    if rolloff <= 0.0:
        return np.clip(linear_img, 0.0, 1.0)
    knee = 1.0 / (1.0 + rolloff)
    headroom = 1.0 - knee
    above = np.maximum(linear_img - knee, 0.0)
    compressed = knee + headroom * np.tanh(above / headroom)
    return np.where(linear_img > knee, compressed, np.maximum(linear_img, 0.0)).astype(np.float32)


def apply_subtractive_saturation(
    srgb_img: np.ndarray, sat_boost: float, density: float
) -> np.ndarray:
    """
    Deliver Ektar's signature deep, velvety reds and blues: as color chroma
    increases, subtractive dye density absorbs light without crushing shadows.
    """
    if sat_boost == 1.0 and density <= 0.0:
        return srgb_img

    lum = (
        0.2126 * srgb_img[..., 0]
        + 0.7152 * srgb_img[..., 1]
        + 0.0722 * srgb_img[..., 2]
    )[..., None]
    img = np.clip(lum + (srgb_img - lum) * sat_boost, 0.0, 1.0)

    chroma = np.max(img, axis=-1, keepdims=True) - np.min(img, axis=-1, keepdims=True)
    darken_factor = 1.0 - (density * (chroma ** 1.4))
    return np.clip(img * darken_factor, 0.0, 1.0).astype(np.float32)


def apply_ektar_tone_and_color(
    srgb_img: np.ndarray,
    matrix: np.ndarray,
    contrast: float,
    black_lift: float,
    highlight_rolloff: float,
    subtractive_sat: float,
    sat_boost: float,
    shadow_tint: np.ndarray,
    highlight_tint: np.ndarray,
    exposure_ev: float = 0.0,
) -> np.ndarray:
    """Apply Ektar 100 linear exposure/matrix/shoulder, subtractive dye density, S-curve, and split-toning."""
    # 1. Exposure lift + 3x3 spectral matrix + smooth negative shoulder in linear light
    linear = srgb_to_linear(srgb_img)
    if exposure_ev != 0.0:
        linear = linear * (2.0 ** exposure_ev)
    linear = np.einsum("ij,hwj->hwi", matrix, linear)
    linear = soft_highlight_shoulder(linear, rolloff=highlight_rolloff)
    img = linear_to_srgb(linear)

    # 2. High subtractive saturation
    img = apply_subtractive_saturation(img, sat_boost=sat_boost, density=subtractive_sat)

    # 3. Crisp S-curve with anchored blacks
    if contrast > 1e-4:
        img = 1.0 / (1.0 + np.exp(-contrast * 6.0 * (img - 0.5)))
        low = 1.0 / (1.0 + np.exp(contrast * 3.0))
        high = 1.0 / (1.0 + np.exp(-contrast * 3.0))
        img = (img - low) / (high - low)

    black_lift = float(np.clip(black_lift, 0.0, 0.5))
    img = black_lift + img * (1.0 - black_lift)

    # 4. Subtle cool-shadow / neutral-highlight separation
    lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    shadow_mask = ((1.0 - lum) ** 2.2)[..., None]
    highlight_mask = (lum ** 2.2)[..., None]

    img = img + shadow_mask * shadow_tint + highlight_mask * highlight_tint
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def apply_ultra_fine_grain(
    srgb_img: np.ndarray, amount: float, grain_blur: float = 0.35, seed: int = 42
) -> np.ndarray:
    """
    Simulate Ektar 100's near-microscopic tabular T-Grain structure: tight, smooth,
    scaled to image resolution, and barely visible outside uniform midtones.
    """
    if amount <= 0.0:
        return srgb_img

    rng = np.random.default_rng(seed)
    h, w, _ = srgb_img.shape
    res_scale = float(np.clip(max(h, w) / 1500.0, 0.5, 2.5))
    sigma = grain_blur * res_scale

    mono_noise = rng.normal(0.0, 1.0, (h, w, 1)).astype(np.float32)
    color_noise = rng.normal(0.0, 0.15, (h, w, 3)).astype(np.float32)
    grain = gaussian_filter(mono_noise + color_noise, sigma=(sigma, sigma, 0.0))

    lum = (
        0.2126 * srgb_img[..., 0]
        + 0.7152 * srgb_img[..., 1]
        + 0.0722 * srgb_img[..., 2]
    )[..., None]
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


def emulate_ektar_100(
    input_path: str,
    output_path: str,
    matrix: np.ndarray,
    contrast: float,
    black_lift: float,
    highlight_rolloff: float,
    subtractive_sat: float,
    sat_boost: float,
    shadow_tint: np.ndarray,
    highlight_tint: np.ndarray,
    grain_amount: float,
    exposure_ev: float = 0.0,
    grain_blur: float = 0.35,
) -> None:
    with Image.open(input_path) as raw_img:
        pil_img = ImageOps.exif_transpose(raw_img).convert("RGB")
    srgb = np.asarray(pil_img, dtype=np.float32) / 255.0

    srgb = apply_ektar_tone_and_color(
        srgb,
        matrix=matrix,
        contrast=contrast,
        black_lift=black_lift,
        highlight_rolloff=highlight_rolloff,
        subtractive_sat=subtractive_sat,
        sat_boost=sat_boost,
        shadow_tint=shadow_tint,
        highlight_tint=highlight_tint,
        exposure_ev=exposure_ev,
    )
    srgb = apply_ultra_fine_grain(srgb, amount=grain_amount, grain_blur=grain_blur)

    save_image(srgb, output_path)
    print(f"Saved Kodak Ektar 100 emulation to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Emulate Kodak Ektar 100 color negative film.")
    parser.add_argument("input", nargs="?", default="input.jpg", help="Input image path")
    parser.add_argument("-o", "--output", default="output_ektar_100.jpg", help="Output image path")
    parser.add_argument(
        "-p",
        "--preset",
        choices=PRESETS.keys(),
        default="ektar100",
        help="Ektar 100 scene/exposure preset (default: ektar100)",
    )
    parser.add_argument(
        "-m",
        "--matrix",
        type=parse_matrix,
        default=None,
        help="Custom 3x3 matrix (overrides preset matrix)",
    )
    parser.add_argument("--contrast", type=float, default=None, help="Override S-curve contrast")
    parser.add_argument("--density", type=float, default=None, help="Override subtractive dye darkening [0-0.5]")
    parser.add_argument("--rolloff", type=float, default=None, help="Override highlight shoulder roll-off")
    parser.add_argument("--grain", type=float, default=None, help="Override ultra-fine grain intensity")

    args = parser.parse_args()
    cfg = PRESETS[args.preset]

    matrix = args.matrix if args.matrix is not None else np.array(cfg["matrix"], dtype=np.float32)
    contrast = args.contrast if args.contrast is not None else cfg["contrast"]
    density = args.density if args.density is not None else cfg["subtractive_sat"]
    rolloff = args.rolloff if args.rolloff is not None else cfg["highlight_rolloff"]
    grain = args.grain if args.grain is not None else cfg["grain"]

    emulate_ektar_100(
        input_path=args.input,
        output_path=args.output,
        matrix=matrix,
        contrast=contrast,
        black_lift=cfg["black_lift"],
        highlight_rolloff=rolloff,
        subtractive_sat=density,
        sat_boost=cfg["sat_boost"],
        shadow_tint=np.array(cfg["shadow_tint"], dtype=np.float32),
        highlight_tint=np.array(cfg["highlight_tint"], dtype=np.float32),
        grain_amount=grain,
        exposure_ev=cfg["exposure_ev"],
        grain_blur=cfg["grain_blur"],
    )


if __name__ == "__main__":
    main()