import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter

PRESETS = {
    "k64": {
        "matrix": [
            [1.03,  0.02, -0.04],
            [-0.01, 0.99,  0.02],
            [-0.02, 0.03,  0.99],
        ],
        "exposure_ev": 0.10,
        "contrast": 1.24,
        "black_lift": 0.004,
        "highlight_rolloff": 0.35,
        "subtractive_sat": 0.16,
        "sat_boost": 0.96,
        "hsl": {
            "hue": [10.0, -5.0, -15.0, 0.0, -10.0, 0.0],
            "sat": [20.0, 0.0, 0.0, 15.0, 17.5, 0.0],
            "lum": [-10.0, 0.0, 0.0, 0.0, -15.0, 0.0],
        },
        "shadow_tint": [-0.010, -0.002, 0.014],
        "highlight_tint": [0.010, 0.006, -0.010],
        "grain": 0.011,
        "grain_blur": 0.38,
    },
    "k25": {
        "matrix": [
            [1.02,  0.01, -0.03],
            [-0.01, 1.00,  0.01],
            [-0.01, 0.03,  1.00],
        ],
        "exposure_ev": 0.0,
        "contrast": 1.30,
        "black_lift": 0.002,
        "highlight_rolloff": 0.25,
        "subtractive_sat": 0.18,
        "sat_boost": 1.00,
        "hsl": {
            "hue": [5.0, -5.0, -15.0, 0.0, -15.0, 0.0],
            "sat": [10.0, 0.0, 0.0, 15.0, 20.0, 0.0],
            "lum": [-5.0, 0.0, 0.0, 0.0, -15.0, 0.0],
        },
        "shadow_tint": [-0.008, -0.003, 0.011],
        "highlight_tint": [0.006, 0.003, -0.006],
        "grain": 0.007,
        "grain_blur": 0.32,
    },
    "k200": {
        "matrix": [
            [1.05,  0.02, -0.05],
            [0.00,  0.98,  0.02],
            [-0.02, 0.03,  0.97],
        ],
        "exposure_ev": 0.0,
        "contrast": 1.22,
        "black_lift": 0.006,
        "highlight_rolloff": 0.45,
        "subtractive_sat": 0.15,
        "sat_boost": 1.05,
        "hsl": {
            "hue": [10.0, -5.0, -10.0, 0.0, -5.0, 0.0],
            "sat": [15.0, 0.0, 0.0, 10.0, 12.5, 0.0],
            "lum": [-5.0, 0.0, 0.0, 0.0, -10.0, 0.0],
        },
        "shadow_tint": [-0.007, -0.002, 0.010],
        "highlight_tint": [0.011, 0.006, -0.010],
        "grain": 0.028,
        "grain_blur": 0.65,
    },
    "golden-hour": {
        "matrix": [
            [1.06,  0.03, -0.05],
            [0.00,  0.98,  0.01],
            [-0.03, 0.03,  0.95],
        ],
        "exposure_ev": 0.05,
        "contrast": 1.24,
        "black_lift": 0.004,
        "highlight_rolloff": 0.40,
        "subtractive_sat": 0.16,
        "sat_boost": 1.02,
        "hsl": {
            "hue": [12.0, -8.0, -15.0, 0.0, -10.0, 0.0],
            "sat": [22.0, 6.0, -4.0, 12.0, 17.5, 0.0],
            "lum": [-10.0, 0.0, 0.0, 0.0, -16.0, 0.0],
        },
        "shadow_tint": [-0.011, -0.002, 0.016],
        "highlight_tint": [0.022, 0.012, -0.016],
        "grain": 0.011,
        "grain_blur": 0.38,
    },
    "faded-slide": {
        "matrix": [
            [1.04,  0.03, -0.02],
            [0.00,  0.97,  0.02],
            [-0.01, 0.03,  0.93],
        ],
        "exposure_ev": 0.0,
        "contrast": 1.10,
        "black_lift": 0.022,
        "highlight_rolloff": 0.30,
        "subtractive_sat": 0.07,
        "sat_boost": 0.90,
        "hsl": {
            "hue": [8.0, -6.0, -12.0, 0.0, -6.0, 0.0],
            "sat": [8.0, -4.0, -8.0, 6.0, 6.0, 0.0],
            "lum": [-4.0, 0.0, 0.0, 0.0, -6.0, 0.0],
        },
        "shadow_tint": [0.012, 0.006, -0.004],
        "highlight_tint": [0.018, 0.012, -0.010],
        "grain": 0.016,
        "grain_blur": 0.45,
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
    """C2-continuous tanh highlight shoulder in linear light."""
    if rolloff <= 0.0:
        return linear_img
    knee = 1.0 / (1.0 + rolloff)
    headroom = 1.0 - knee
    x = np.maximum(linear_img, 0.0)
    return np.where(
        x <= knee,
        x,
        knee + headroom * np.tanh((x - knee) / headroom),
    ).astype(np.float32)


def apply_subtractive_saturation(
    srgb_img: np.ndarray, sat_boost: float, density: float
) -> np.ndarray:
    """
    Mimic subtractive film dyes: as chroma increases, dye density absorbs light
    and deepens luminance without crushing noisy near-black shadows.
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


def apply_hsl_adjustments(srgb_img: np.ndarray, hsl: dict | None) -> np.ndarray:
    """
    Apply smooth 6-band HSL targeting [Red, Yellow, Green, Aqua, Blue, Magenta]
    using Lightroom-style slider units (-100..+100).
    """
    if not hsl:
        return srgb_img

    hue_adj = np.asarray(hsl["hue"], dtype=np.float32)
    sat_adj = np.asarray(hsl["sat"], dtype=np.float32)
    lum_adj = np.asarray(hsl["lum"], dtype=np.float32)
    if not (np.any(hue_adj) or np.any(sat_adj) or np.any(lum_adj)):
        return srgb_img

    r = srgb_img[..., 0]
    g = srgb_img[..., 1]
    b = srgb_img[..., 2]

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    active = delta > 1e-6

    l = 0.5 * (cmax + cmin)
    denom = np.maximum(1.0 - np.abs(2.0 * l - 1.0), 1e-6)
    s = np.where(active, np.clip(delta / denom, 0.0, 1.0), 0.0)

    safe_delta = np.where(active, delta, 1.0)
    h = np.zeros_like(cmax)
    is_r = active & (cmax == r)
    is_g = active & (~is_r) & (cmax == g)
    is_b = active & (~is_r) & (~is_g)
    h = np.where(is_r, ((g - b) / safe_delta) % 6.0, h)
    h = np.where(is_g, (b - r) / safe_delta + 2.0, h)
    h = np.where(is_b, (r - g) / safe_delta + 4.0, h)

    idx0 = np.floor(h).astype(np.int32) % 6
    idx1 = (idx0 + 1) % 6
    frac = h - np.floor(h)
    w1 = 0.5 * (1.0 - np.cos(np.pi * frac))
    w0 = 1.0 - w1

    d_hue = w0 * hue_adj[idx0] + w1 * hue_adj[idx1]
    d_sat = w0 * sat_adj[idx0] + w1 * sat_adj[idx1]
    d_lum = w0 * lum_adj[idx0] + w1 * lum_adj[idx1]

    h_new = (h + (d_hue / 100.0) * 0.5) % 6.0
    s_new = np.clip(s * (1.0 + d_sat / 100.0), 0.0, 1.0)
    chroma_weight = s * (1.0 - np.abs(2.0 * l - 1.0))
    l_new = np.clip(l + (d_lum / 100.0) * 0.25 * chroma_weight, 0.0, 1.0)

    c = (1.0 - np.abs(2.0 * l_new - 1.0)) * s_new
    x = c * (1.0 - np.abs((h_new % 2.0) - 1.0))
    m = l_new - 0.5 * c

    sec = np.floor(h_new).astype(np.int32) % 6
    r1 = np.select([sec == 0, sec == 1, sec == 2, sec == 3, sec == 4, sec == 5], [c, x, 0.0, 0.0, x, c])
    g1 = np.select([sec == 0, sec == 1, sec == 2, sec == 3, sec == 4, sec == 5], [x, c, c, x, 0.0, 0.0])
    b1 = np.select([sec == 0, sec == 1, sec == 2, sec == 3, sec == 4, sec == 5], [0.0, 0.0, x, c, c, x])

    out_r = np.where(active, np.clip(r1 + m, 0.0, 1.0), r)
    out_g = np.where(active, np.clip(g1 + m, 0.0, 1.0), g)
    out_b = np.where(active, np.clip(b1 + m, 0.0, 1.0), b)
    return np.stack([out_r, out_g, out_b], axis=-1).astype(np.float32)


def apply_kodachrome_tone_and_color(
    srgb_img: np.ndarray,
    matrix: np.ndarray,
    contrast: float,
    black_lift: float,
    subtractive_sat: float,
    sat_boost: float,
    shadow_tint: np.ndarray,
    highlight_tint: np.ndarray,
    exposure_ev: float = 0.0,
    highlight_rolloff: float = 0.0,
    hsl: dict | None = None,
) -> np.ndarray:
    """Apply K-14 color matrix in linear light, highlight shoulder, subtractive dye density, HSL targeting, slide S-curve, and split-toning."""
    # 1. Linear light + optional exposure lift
    linear = srgb_to_linear(srgb_img)
    if exposure_ev != 0.0:
        linear = linear * np.float32(2.0 ** exposure_ev)

    # 2. 3x3 spectral cross-talk matrix in linear light + gentle highlight shoulder
    linear = np.maximum(np.einsum("ij,hwj->hwi", matrix, linear), 0.0)
    linear = soft_highlight_shoulder(linear, rolloff=highlight_rolloff)
    img = linear_to_srgb(linear)

    # 3. Subtractive saturation + 6-band Kodachrome HSL targeting
    img = apply_subtractive_saturation(img, sat_boost=sat_boost, density=subtractive_sat)
    img = apply_hsl_adjustments(img, hsl=hsl)

    # 4. Slide-film S-curve (deep blacks, crisp midtone separation)
    if contrast > 1e-4:
        img = 1.0 / (1.0 + np.exp(-contrast * 6.0 * (img - 0.5)))
        low = 1.0 / (1.0 + np.exp(contrast * 3.0))
        high = 1.0 / (1.0 + np.exp(-contrast * 3.0))
        img = (img - low) / (high - low)

    black_lift = float(np.clip(black_lift, 0.0, 0.5))
    img = black_lift + img * (1.0 - black_lift)

    # 5. Cool-shadow / warm-highlight split-toning
    lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    shadow_mask = ((1.0 - lum) ** 2.2)[..., None]
    highlight_mask = (lum ** 2.2)[..., None]

    img = img + shadow_mask * shadow_tint + highlight_mask * highlight_tint
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def apply_film_grain(
    srgb_img: np.ndarray, amount: float, grain_blur: float = 0.45, seed: int = 42
) -> np.ndarray:
    """Add resolution-scaled silver-dye cloud texture weighted toward midtones."""
    if amount <= 0.0:
        return srgb_img

    rng = np.random.default_rng(seed)
    h, w, _ = srgb_img.shape
    res_scale = float(np.clip(max(h, w) / 1500.0, 0.5, 2.5))
    sigma = grain_blur * res_scale

    mono_noise = rng.normal(0.0, 1.0, (h, w, 1)).astype(np.float32)
    color_noise = rng.normal(0.0, 0.18, (h, w, 3)).astype(np.float32)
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


def emulate_kodachrome(
    input_path: str,
    output_path: str,
    matrix: np.ndarray,
    contrast: float,
    black_lift: float,
    subtractive_sat: float,
    sat_boost: float,
    shadow_tint: np.ndarray,
    highlight_tint: np.ndarray,
    grain_amount: float,
    grain_blur: float = 0.38,
    exposure_ev: float = 0.0,
    highlight_rolloff: float = 0.0,
    hsl: dict | None = None,
) -> None:
    with Image.open(input_path) as raw_img:
        pil_img = ImageOps.exif_transpose(raw_img).convert("RGB")
    srgb = np.asarray(pil_img, dtype=np.float32) / 255.0

    srgb = apply_kodachrome_tone_and_color(
        srgb,
        matrix=matrix,
        contrast=contrast,
        black_lift=black_lift,
        subtractive_sat=subtractive_sat,
        sat_boost=sat_boost,
        shadow_tint=shadow_tint,
        highlight_tint=highlight_tint,
        exposure_ev=exposure_ev,
        highlight_rolloff=highlight_rolloff,
        hsl=hsl,
    )
    srgb = apply_film_grain(srgb, amount=grain_amount, grain_blur=grain_blur)

    save_image(srgb, output_path)
    print(f"Saved Kodachrome emulation to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Emulate Kodachrome slide film stock.")
    parser.add_argument("input", nargs="?", default="input.jpg", help="Input image path")
    parser.add_argument("-o", "--output", default="output_kodachrome.jpg", help="Output image path")
    parser.add_argument(
        "-p",
        "--preset",
        choices=PRESETS.keys(),
        default="k64",
        help="Kodachrome stock/era preset (default: k64)",
    )
    parser.add_argument(
        "-m",
        "--matrix",
        type=parse_matrix,
        default=None,
        help="Custom 3x3 matrix (overrides preset matrix)",
    )
    parser.add_argument("--contrast", type=float, default=None, help="Override S-curve contrast")
    parser.add_argument("--rolloff", type=float, default=None, help="Override highlight shoulder roll-off")
    parser.add_argument("--density", type=float, default=None, help="Override subtractive dye darkening [0-0.5]")
    parser.add_argument("--grain", type=float, default=None, help="Override film grain intensity")

    args = parser.parse_args()
    cfg = PRESETS[args.preset]

    matrix = args.matrix if args.matrix is not None else np.array(cfg["matrix"], dtype=np.float32)
    contrast = args.contrast if args.contrast is not None else cfg["contrast"]
    rolloff = args.rolloff if args.rolloff is not None else cfg["highlight_rolloff"]
    density = args.density if args.density is not None else cfg["subtractive_sat"]
    grain = args.grain if args.grain is not None else cfg["grain"]

    emulate_kodachrome(
        input_path=args.input,
        output_path=args.output,
        matrix=matrix,
        contrast=contrast,
        black_lift=cfg["black_lift"],
        subtractive_sat=density,
        sat_boost=cfg["sat_boost"],
        shadow_tint=np.array(cfg["shadow_tint"], dtype=np.float32),
        highlight_tint=np.array(cfg["highlight_tint"], dtype=np.float32),
        grain_amount=grain,
        grain_blur=cfg["grain_blur"],
        exposure_ev=cfg["exposure_ev"],
        highlight_rolloff=rolloff,
        hsl=cfg.get("hsl"),
    )


if __name__ == "__main__":
    main()