# Film Emulator

Go to [https://jenna1701.github.io/emulate-film/](https://jenna1701.github.io/emulate-film/) to access the web app.

On phones and tablets, the web app downscales large photos to about 12 MP (6 MP on low-memory devices) before processing, to fit within mobile canvas and memory limits. Use the Python scripts for full-resolution output.

## Using the Web App

The web app models the choices and characteristics of shooting and processing film, rather than applying a conventional photo filter.

- **Upload Image** — Choose the photo to process. The original is kept available for the comparison view.
- **Film Stock** — Select an emulation of a particular film or, for `Chromanoise`, an artistic three-dye model. The stock sets the starting color, contrast, grain, and tone behavior associated with that emulsion.
- **Preset** — Choose a lighting or processing example for the selected stock, such as daylight, tungsten, studio, or pushed. Presets fill the remaining controls with a coherent starting point; you can then change individual values.
- **RGB Color Cross-Talk Matrix** — A 3 x 3 mixing matrix shown in output-row order. Each row describes how red, green, and blue source information contributes to one output channel, in the same way that overlapping dye sensitivities and spectral responses do not separate perfectly in real color film. Small adjustments can correct or exaggerate a stock's channel response.
- **Exposure (EV)** — Moves the image into or out of exposure relative to the original. Each +1 EV approximates giving the film one additional stop of light; -1 EV approximates a one-stop underexposure. It can also mimic rating a stock more or less sensitively than its nominal ISO.
- **Contrast (S-Curve)** — Controls the characteristic curve of the stock. Higher values deepen midtone separation and blacks, similar to punchier film contrast or push processing; lower values produce a softer, flatter look.
- **Black Lift (Toe)** — Raises or restores shadow values according to the film's toe. Higher values make blacks less dense and more open, roughly like lighter shadow exposure or a gentler print.
- **Subtractive Density** — Controls how strongly the emulated cyan, magenta, and yellow dye response reduces and separates color. Higher values generally make the image more saturated and pigment-like; lower values are cleaner and more translucent.
- **Saturation Boost** — Multiplies the resulting color separation. This is the same general tradeoff as chroma: it can mimic a vivid landscape stock or be reduced for natural skin tones and faded-styled color.
- **Highlight Roll-off** — Softens bright highlights instead of cutting them off abruptly. This resembles the shoulder of film, where density continues to build and highlights retain detail when overexposed.
- **Grain Amount** — Sets the strength of the emulated silver-halide or dye grain. More grain suggests a faster, higher-ISO stock or push processing; less grain suggests fine-grain, low-ISO film. Grain size and chroma behavior may be preset-specific.
- **Halation Threshold** — Determines how bright a highlight must be before halation begins. Lower values allow highlights and reflections to bloom at lower brightness, while `1.0` disables halation.
- **Halation Strength** — Controls the size and intensity of light spread around highlights. It represents light scattering backward from the film base and reflecting in Cinestill-style unmasked emulsion, though other stocks may leave it at zero.
- **Shadow Split-Tone** — Adds a small red, green, and blue tint specifically to shadow luminance. It can imitate a cool blue night cast or the warm bias of open, unprinted shadows.
- **Highlight Split-Tone** — Adds a tint specifically to highlight luminance. This is analogous to warm color print filtration or a studio/processing treatment that changes highlights differently from shadows.

Changes stay in the controls until you press **Apply Film Stock**. The preview can be held for an instant before/after comparison. **Download PNG (Lossless)** preserves the processed image without recompression; **Download JPG (98%)** saves a smaller 98%-quality JPEG.

## Film Stock

### Cinestill 800T

```bash
# Use a built-in lighting preset
python stock/cinestill_800t.py street.jpg --preset night
python stock/cinestill_800t.py beach.jpg --preset daylight -o beach_cool.jpg
python stock/cinestill_800t.py beach.jpg --preset warm-filter -o beach_warm.jpg
python stock/cinestill_800t.py diner.jpg --preset fluorescent

# Start from a preset, then tweak a single parameter or override the matrix
python stock/cinestill_800t.py concert.jpg --preset pushed --grain 0.045
python stock/cinestill_800t.py photo.jpg --preset daylight --matrix "0.88 0.02 -0.02; -0.01 0.98 0.04; -0.02 0.06 1.16"
```

#### Lighting Presets

|   Preset Name   |                   Intended Lighting / Look                   |              Color Matrix (R, G, B rows)              |                           Halation & Grain Tuning                           |
|:---------------:|:------------------------------------------------------------:|:-----------------------------------------------------:|:---------------------------------------------------------------------------:|
| `night` (default) | Streetlights, neon, indoor tungsten (3200K)                  | 0.99, 0.02, -0.01 / -0.01, 0.99, 0.02 / -0.01, 0.03, 1.00 | Strong halation (0.70, 0.78 threshold) on bright lights/neon; medium grain (0.035). |
| `daylight`        | Unfiltered sun/overcast (5500K — strong blue cast)           | 0.88, 0.02, -0.02 / -0.01, 0.98, 0.04 / -0.02, 0.06, 1.16 | High threshold (0.90) with cool highlights/shadows; light grain (0.025).            |
| `warm-filter`     | Daylight shot with an 85B warming filter                     | 1.04, 0.02, -0.02 / 0.00, 0.99, 0.01 / -0.02, 0.02, 0.94  | Balanced highlights (0.85 threshold, 0.55 strength); neutral shadows & natural skin.|
| `fluorescent`     | Overhead office/convenience store tubes (green spike)        | 0.98, 0.03, -0.01 / 0.01, 0.94, 0.03 / -0.01, 0.04, 1.02  | Tames harsh green spike while keeping heavy halation (0.75) and grain (0.040).      |
| `pushed`          | Pushed +1 or +2 stops in development (gritty, high contrast) | 1.00, 0.03, -0.03 / -0.02, 1.01, 0.02 / -0.02, 0.05, 1.03 | Higher contrast (1.28), aggressive halation (0.85, 0.74 threshold), coarse grain (0.055). |


### Kodachrome

```bash
# Default Kodachrome 64 look
python stock/kodachrome.py portrait.jpg -o portrait_k64.jpg

# Ultra-fine Kodachrome 25 for landscapes and travel shots
python stock/kodachrome.py canyon.jpg --preset k25 -o canyon_k25.jpg

# Vintage projected slide look
python stock/kodachrome.py family.jpg --preset faded-slide -o vintage_slide.jpg

# Override the matrix, highlight roll-off, or subtractive dye density from the CLI
python stock/kodachrome.py car.jpg --preset k64 --density 0.20 --rolloff 0.40 --matrix "1.03, 0.02, -0.04; -0.01, 0.99, 0.02; -0.02, 0.03, 0.99"
```


#### Lighting Presets

|  Preset Name  |                             Era / Stock Emulated                            |              Color Matrix (R, G, B rows)             |                                    Tone, HSL & Grain Tuning                                    |
|:-------------:|:---------------------------------------------------------------------------:|:----------------------------------------------------:|:----------------------------------------------------------------------------------------------:|
| `k64` (default) | Kodachrome 64 (1970s–80s) — Cyan-leaning skies, dense warm reds, olive greens | 1.03, 0.02, -0.04 / -0.01, 0.99, 0.02 / -0.02, 0.03, 0.99 | +0.10 EV, contrast (1.24), roll-off (0.35), targeted 6-band HSL, cool shadows / warm-gold highlights, ultra-fine grain (0.011). |
| `k25`           | Kodachrome 25 — Finest-grain slide (RMS 8–9), slightly cooler & sharper look | 1.02, 0.01, -0.03 / -0.01, 1.00, 0.01 / -0.01, 0.03, 1.00 | Higher contrast (1.30), deep blacks (0.002), deeper cyan-blue HSL, razor-fine grain (0.007, blur 0.32).                         |
| `k200`          | Kodachrome 200 — Warmer high-speed action/photojournalism stock (RMS 16)    | 1.05, 0.02, -0.05 / 0.00, 0.98, 0.02 / -0.02, 0.03, 0.97  | Softer roll-off (0.45), warmer palette with subtle cool shadows, structured grain (0.028, blur 0.65).                           |
| `golden-hour`   | Warm late-afternoon sunlight with amber highlights and deep cyan-blue skies | 1.06, 0.03, -0.05 / 0.00, 0.98, 0.01 / -0.03, 0.03, 0.95  | +0.05 EV, warm highlight tint, cool shadow contrast, olive-green & deep-blue HSL, fine grain (0.011).                           |
| `faded-slide`   | Light-projected vintage slide (subtle dye fade and lifted blacks)           | 1.04, 0.03, -0.02 / 0.00, 0.97, 0.02 / -0.01, 0.03, 0.93  | Lifted shadows (0.022), gentler contrast (1.10), muted HSL and lower saturation (0.90), grain (0.016).                          |


### Kodak Ektachrome

```bash
# Default modern Ektachrome E100 look
python stock/ektachrome.py architecture.jpg -o architecture_e100.jpg

# Punchy Ektachrome 100VS for landscapes and nature
python stock/ektachrome.py mountains.jpg --preset 100vs -o mountains_100vs.jpg

# Vintage 1970s–80s cool-blue Ektachrome 64 slide look
python stock/ektachrome.py street.jpg --preset e64 -o street_e64.jpg

# High-speed Ektachrome 400X with overrideable contrast and highlight roll-off
python stock/ektachrome.py action.jpg --preset 400x --rolloff 0.50 --grain 0.028
```


#### Lighting Presets

|  Preset Name  |                             Era / Stock Emulated                             |              Color Matrix (R, G, B rows)              |                                    Tone, HSL & Grain Tuning                                    |
|:-------------:|:----------------------------------------------------------------------------:|:-----------------------------------------------------:|:----------------------------------------------------------------------------------------------:|
| `e100` (default) | Ektachrome E100 (2018+) — Clean, crisp modern E-6 slide with cool-cyan skies | 1.00, 0.01, -0.01 / -0.01, 1.00, 0.01 / -0.01, 0.02, 1.01 | High slide contrast (1.34), deep blacks (0.002), roll-off (0.55), cool-neutral HSL & shadows, fine grain (0.012). |
| `100vs`          | Ektachrome 100VS — Vivid Saturation landscape slide (Kodak's Velvia rival)   | 1.04, 0.02, -0.04 / -0.01, 1.00, 0.01 / -0.02, 0.02, 1.01 | Steep contrast (1.38), boosted primary HSL saturation & density (0.22), warm highlights, fine grain (0.012).      |
| `100g`           | Ektachrome 100G — Classic neutral-warm predecessor with ultra-fine grain     | 1.02, 0.01, -0.02 / 0.00, 0.99, 0.01 / -0.01, 0.02, 0.99  | Moderate slide contrast (1.22), balanced neutral HSL, ultra-fine grain (0.008, blur 0.34).                        |
| `e64`            | Ektachrome 64 (1970s–80s) — Vintage cool-blue slide with cyan-tinted shadows | 0.98, 0.01, 0.00 / -0.01, 1.00, 0.02 / -0.01, 0.03, 1.02  | Cool cyan-blue skies (Blue hue -20), cooler greens (+10), restrained reds (-10 sat), grain (0.016, blur 0.48).    |
| `400x`           | Ektachrome 400X — High-speed action/sports slide with punchy warmth & grain  | 1.04, 0.02, -0.04 / 0.00, 0.99, 0.01 / -0.02, 0.02, 0.99  | Aggressive contrast (1.38), warmer golden highlights, higher saturation (1.08), coarse grain (0.030, blur 0.72).  |


### Kodak Portra 400

```bash
# Default daylight Portra 400 look (Noritsu scanner profile)
python stock/portra_400.py portrait.jpg -o portrait_portra.jpg

# Airy pastel wedding/portrait look (+1 stop overexposed)
python stock/portra_400.py bride.jpg --preset overexposed -o bride_pastel.jpg

# Fuji Frontier scanner look with cooler mint shadows
python stock/portra_400.py park.jpg --preset frontier -o park_frontier.jpg

# Custom matrix or highlight roll-off override
python stock/portra_400.py sunset.jpg --preset golden-hour --rolloff 1.2 --matrix "1.06, 0.03, -0.04; 0.01, 0.99, -0.01; -0.02, 0.02, 0.94"
```

#### Lighting Presets

| Preset Name         | Lab Scanner / Look Emulated                                                                   | Color Matrix (R, G, B rows)                          | Tone & Grain Tuning                                                                                       |
|---------------------|-----------------------------------------------------------------------------------------------|------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|
| `portra400` (default) | Standard Daylight (Noritsu style) — Balanced warm skin, neutral shadows, creamy highlights    | 1.02, 0.02, -0.03 / 0.00, 0.99, 0.01 / -0.02, 0.03, 0.97  | Gentle contrast (1.06), smooth highlight shoulder (0.85), fine T-Grain (0.020).                           |
| `frontier`            | Fuji Frontier Scanner Look — Airy pastel greens, slightly cooler/minty shadows, luminous skin | 1.02, 0.03, -0.04 / -0.01, 1.01, 0.01 / -0.02, 0.04, 0.97 | Slight exposure lift (+0.10 EV), mint-cool shadows, contrast (1.10), fine grain (0.020).                  |
| `overexposed`         | Rated at ISO 200 (+1 stop overexposed) — Signature airy, pastel wedding/portrait look         | 1.02, 0.02, -0.03 / 0.01, 0.99, 0.00 / -0.01, 0.02, 0.98  | +0.40 EV lift into smooth shoulder (1.15), pastel saturation (0.94), lower contrast (0.96), fine grain (0.014). |
| `golden-hour`         | Warm Backlit Sunset — Glowing amber highlights with warm, open shadows                        | 1.06, 0.03, -0.04 / 0.01, 0.99, -0.01 / -0.02, 0.02, 0.94 | Warm highlight and shadow tints, smooth highlight shoulder (0.95), fine grain (0.020).                    |
| `pushed`              | Pushed +1 Stop (ISO 800) — Punchier contrast and deeper colors for indoor/low light           | 1.04, 0.02, -0.04 / -0.01, 0.99, 0.02 / -0.02, 0.03, 0.97 | Higher contrast (1.18), deeper blacks (0.010), coarser pushed grain (0.032, blur 0.68).                   |


### Kodak Portra 160

```bash
# Default daylight portrait Portra 160 look (Noritsu style)
python stock/portra_160.py portrait.jpg -o portrait_portra160.jpg

# Clean, color-accurate studio strobe / fashion look
python stock/portra_160.py fashion.jpg --preset studio -o fashion_studio.jpg

# Airy pastel wedding/editorial look (+1 stop overexposed, rated at ISO 80)
python stock/portra_160.py bride.jpg --preset overexposed -o bride_pastel.jpg

# Bright midday sun / beach with strong highlight roll-off
python stock/portra_160.py beach.jpg --preset bright-sun -o beach_portra160.jpg

# Custom matrix or highlight roll-off override
python stock/portra_160.py sunset.jpg --preset golden-hour --rolloff 1.2 --matrix "1.05, 0.03, -0.04; 0.01, 0.99, -0.01; -0.02, 0.02, 0.95"
```

#### Lighting Presets

| Preset Name           | Scene / Look Emulated                                                                        | Color Matrix (R, G, B rows)                              | Tone & Grain Tuning                                                                                                    |
|-----------------------|----------------------------------------------------------------------------------------------|----------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------|
| `portra160` (default) | Standard Daylight Portrait (Noritsu) — Natural neutral-warm skin, soft contrast, clean tones | 1.01, 0.02, -0.02 / 0.00, 0.99, 0.01 / -0.01, 0.02, 0.98 | Soft contrast (1.02), creamy highlight shoulder (0.95), restrained saturation (0.98), ultra-fine T-Grain (0.012).      |
| `studio`              | Studio Strobe / Fashion — Color-accurate neutral whites and faithful skin under controlled light | 1.01, 0.01, -0.01 / 0.00, 1.00, 0.00 / -0.01, 0.01, 1.00 | Tighter contrast (1.08), clean blacks (0.012), neutral split-tone, silky grain (0.010, blur 0.35).                     |
| `overexposed`         | Rated at ISO 80 (+1 stop) — Airy, luminous pastel wedding and editorial portrait look        | 1.01, 0.02, -0.02 / 0.01, 0.99, 0.00 / -0.01, 0.02, 0.99 | +0.45 EV lift into generous shoulder (1.25), delicate pastel saturation (0.90), gentle contrast (0.94), fine grain (0.009). |
| `bright-sun`          | Harsh Midday Sun / Beach — Tames bright sky, sand, and highlights with open cool shadows     | 1.00, 0.02, -0.02 / -0.01, 1.00, 0.01 / -0.01, 0.03, 0.99 | Strong highlight roll-off (1.15), cool-clean shadows, moderate contrast (1.05), ultra-fine T-Grain (0.012).            |
| `golden-hour`         | Warm Backlit Portrait — Glowing amber highlights with soft, open warm shadows                | 1.05, 0.03, -0.04 / 0.01, 0.99, -0.01 / -0.02, 0.02, 0.95 | Warm highlight and shadow tints, smooth highlight shoulder (1.05), soft contrast (1.04), ultra-fine T-Grain (0.012).   |


### Kodak Ektar 100

```bash
# Default daylight landscape Ektar 100 look
python stock/ektar_100.py mountains.jpg -o mountains_ektar.jpg

# Rich sunset / red-rock desert tones
python stock/ektar_100.py desert.jpg --preset golden-hour -o desert_ektar.jpg

# Tamed red/magenta channel for outdoor portraits
python stock/ektar_100.py portrait.jpg --preset portrait-safe -o portrait_ektar.jpg

# Override matrix and subtractive dye density directly from the CLI
python stock/ektar_100.py car.jpg --preset ektar100 --density 0.28 --matrix "1.07, 0.01, -0.06; -0.02, 1.01, 0.01; -0.03, 0.03, 1.02"
```


#### Lighting Presets

|     Preset Name    |                                Scene / Look Emulated                                |              Color Matrix (R, G, B rows)              |                                   Tone & Grain Tuning                                   |
|:------------------:|:-----------------------------------------------------------------------------------:|:-----------------------------------------------------:|:---------------------------------------------------------------------------------------:|
| `ektar100` (default) | Classic Daylight Landscape — Deep cyan-blues, velvety reds, crisp cool-neutral whites | 1.07, 0.01, -0.06 / -0.02, 1.01, 0.01 / -0.03, 0.03, 1.02 | Punchy S-curve (1.22), strong subtractive dye density (0.22), cool shade, ultra-fine grain (0.009). |
| `golden-hour`        | Sunset / Red Rock / Desert — Rich crimson-amber highlights with cool cobalt shadows | 1.09, 0.02, -0.06 / -0.01, 0.99, 0.01 / -0.03, 0.02, 0.98 | Deep warm highlight tint, cool blue shadow contrast, ultra-fine grain (0.009).                      |
| `coastal`            | Ocean & Sky (High-Key Daylight) — Deep cyan-blues, clean crisp whites, vibrant hues | 1.04, 0.01, -0.04 / -0.02, 1.01, 0.02 / -0.02, 0.04, 1.03 | Higher highlight roll-off (0.95) to hold cloud and sea-foam detail, clean cool whites.              |
| `portrait-safe`      | Skin-Tone Tamed — Pulls back red/magenta cross-talk for outdoor portraits           | 1.01, 0.02, -0.02 / 0.00, 1.00, 0.00 / -0.02, 0.02, 1.00  | Gentler contrast (1.12) and lower subtractive density (0.12) so skin stays natural.                 |
| `overexposed`        | Rated at ISO 50 (+1 stop) — Open shadows and smooth highlights with vibrant color   | 1.05, 0.02, -0.05 / -0.01, 1.00, 0.01 / -0.02, 0.03, 1.01 | +0.35 EV lift into smooth shoulder (1.05), open shadows (0.016), near-zero grain (0.006).           |

### Chromanoise (Fictional)

This is a theoretical film stock that mimics each color layer having its own silver halide crystals, so the grain differs for each color layer. Independent red-, green-, and blue-sensitive noise fields represent cyan, magenta, and yellow dye variation;
the blue layer is coarsest. Each layer has separate blur, clumping and relative grain strength,
and a coupling matrix mixes their fluctuations after per-channel midtone weighting.

```bash
python stock/chromanoise.py photo.jpg -o chromanoise.jpg
python stock/chromanoise.py sunset.jpg --preset golden-hour
python stock/chromanoise.py concert.jpg --preset pushed --grain 0.08
python stock/chromanoise.py photo.jpg --preset tungsten --density 0.1
```

| Preset | Intended look | Matrix (R, G, B rows) | Tone and grain |
|---|---|---|---|
| `chromanoise` (default) | Balanced daylight | 1.02, 0.01, -0.02 / 0, 1, 0 / -0.01, 0.02, 0.98 | Contrast 1.06, grain 0.1 |
| `overexposed` | Airy, softer exposure | Same as default | +0.4 EV, contrast 0.96, grain 0.03 |
| `golden-hour` | Warm late sunlight | 1.05, 0.02, -0.02 / 0.01, 1, -0.01 / -0.02, 0.02, 0.96 | Warm highlights, grain 0.045 |
| `tungsten` | Cool indoor light | 0.96, 0.02, 0.02 / 0, 1, 0 / -0.01, 0.02, 1.04 | Cool shadows, grain 0.05 |
| `pushed` | Higher contrast, coarser grain | Same as default | Contrast 1.18, grain 0.065 |
| `desaturated` | Nearly monochrome image with visible color grain | Same as default | Saturation boost 0.01, grain 0.3 |

