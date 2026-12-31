#!/usr/bin/env python3
"""Generate the concise s4000-ops benchmark summary figure (assets/benchmarks.png).

Uses Pillow with 2x supersampling for crisp typography and zero heavyweight plotting dependencies.
"""

from __future__ import annotations

import os
from PIL import Image, ImageDraw, ImageFont

OUT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "benchmarks.png")

FONT_BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]
FONT_REG_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


def _pick_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _rounded_rect(draw: ImageDraw.ImageDraw, box, radius: int, fill=None, outline=None, width: int = 1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def build_chart(out_path: str = OUT_PATH) -> None:
    # 2x supersampled canvas -> downsampled with LANCZOS to 1440x740
    S = 2
    W, H = 1440 * S, 740 * S
    img = Image.new("RGB", (W, H), "#FFFFFF")
    d = ImageDraw.Draw(img)

    # Palette (clean slate / cobalt / teal / amber)
    C_BG = "#F8FAFC"
    C_CARD = "#FFFFFF"
    C_BORDER = "#E2E8F0"
    C_TEXT = "#0F172A"
    C_MUTED = "#475569"
    C_GRID = "#E2E8F0"
    C_BASE = "#94A3B8"
    C_BLUE = "#2563EB"
    C_INDIGO = "#4F46E5"
    C_TEAL = "#0D9488"
    C_EMERALD = "#059669"
    C_AMBER = "#D97706"
    C_RED_SOFT = "#CBD5E1"

    f_title = _pick_font(FONT_BOLD_CANDIDATES, 28 * S)
    f_sub = _pick_font(FONT_REG_CANDIDATES, 14 * S)
    f_kpi_val = _pick_font(FONT_BOLD_CANDIDATES, 26 * S)
    f_kpi_lbl = _pick_font(FONT_BOLD_CANDIDATES, 13 * S)
    f_kpi_sub = _pick_font(FONT_REG_CANDIDATES, 12 * S)
    f_sec = _pick_font(FONT_BOLD_CANDIDATES, 16 * S)
    f_sec_sub = _pick_font(FONT_REG_CANDIDATES, 12 * S)
    f_lbl = _pick_font(FONT_REG_CANDIDATES, 13 * S)
    f_val = _pick_font(FONT_BOLD_CANDIDATES, 13 * S)
    f_small = _pick_font(FONT_REG_CANDIDATES, 11 * S)

    # Outer soft background card
    _rounded_rect(d, (0, 0, W - 1, H - 1), radius=18 * S, fill=C_BG, outline=C_BORDER, width=2 * S)

    # Header
    pad = 28 * S
    d.text((pad, 20 * S), "s4000-ops v0.3.0  —  MTT S4000 (mp_22) Benchmarks", font=f_title, fill=C_TEXT)
    d.text(
        (pad, 56 * S),
        "Single-GPU MTT S4000 (48 GB, 56 MPs)  |  PyTorch 2.11 + torch_musa  |  BF16 unless noted  |  111/111 tests passed",
        font=f_sub,
        fill=C_MUTED,
    )

    # Top row: 3 hero KPI cards
    kpi_y0, kpi_y1 = 88 * S, 174 * S
    gap = 18 * S
    kpi_w = (W - 2 * pad - 2 * gap) // 3
    kpis = [
        ("142.0×", "INT8 IMMA GEMM (2048×4096²)", "0.56 -> 79.5 TOPS  |  W8A8 linear 1.18× vs BF16", C_BLUE, "#EFF6FF"),
        ("2.08× / 2.25×", "Llama-3-8B Decode (Sk=4096)", "B=1 W4A16: 0.75 ms  |  B=8 BF16: 1.68 ms", C_TEAL, "#F0FDFA"),
        ("-63% VRAM", "128K Fused Linear + CE", "7.08 GB -> 2.63 GB (-4.44 GB saved, 1.02× time)", C_INDIGO, "#EEF2FF"),
    ]
    for i, (val, title, sub, accent, tint) in enumerate(kpis):
        x0 = pad + i * (kpi_w + gap)
        x1 = x0 + kpi_w
        _rounded_rect(d, (x0, kpi_y0, x1, kpi_y1), radius=12 * S, fill=C_CARD, outline=C_BORDER, width=S)
        _rounded_rect(d, (x0 + 10 * S, kpi_y0 + 12 * S, x0 + 16 * S, kpi_y1 - 12 * S), radius=3 * S, fill=accent)
        vb = d.textbbox((0, 0), val, font=f_kpi_val)
        pill_w = (vb[2] - vb[0]) + 24 * S
        px0 = x0 + 26 * S
        px1 = px0 + pill_w
        _rounded_rect(d, (px0, kpi_y0 + 11 * S, px1, kpi_y0 + 47 * S), radius=8 * S, fill=tint)
        d.text((px0 + 12 * S, kpi_y0 + 29 * S), val, font=f_kpi_val, fill=accent, anchor="lm")
        d.text((px1 + 12 * S, kpi_y0 + 29 * S), title, font=f_kpi_lbl, fill=C_TEXT, anchor="lm")
        d.text((x0 + 26 * S, kpi_y0 + 66 * S), sub, font=f_kpi_sub, fill=C_MUTED, anchor="lm")

    # Bottom two panels
    py0, py1 = 192 * S, H - 24 * S
    left_w = int((W - 2 * pad - gap) * 0.54)
    lx0, lx1 = pad, pad + left_w
    rx0, rx1 = lx1 + gap, W - pad

    # --- LEFT PANEL: Key Kernel Speedups ---
    _rounded_rect(d, (lx0, py0, lx1, py1), radius=12 * S, fill=C_CARD, outline=C_BORDER, width=S)
    d.text((lx0 + 20 * S, py0 + 16 * S), "Kernel Speedups vs PyTorch / torch_musa", font=f_sec, fill=C_TEXT)
    d.text((lx0 + 20 * S, py0 + 38 * S), "Higher is better (dashed line = 1.0× baseline; IMMA 142× shown above)", font=f_sec_sub, fill=C_MUTED)

    kernels = [
        ("RoPE 1D (bhsd, D=128)", 9.69, "9.69×  (504 GB/s)", C_BLUE),
        ("MoE grouped_mm (E=64)", 9.18, "9.18×  (15.6 TF)", C_BLUE),
        ("QK-Norm + RoPE", 7.88, "7.88×  (0.27 ms)", C_BLUE),
        ("FlashDecode GQA (B=8)", 5.67, "5.67×  (309 GB/s)", C_TEAL),
        ("MLA Attn (576/512 vs tiled)", 4.63, "4.63×  (0.38 ms)", C_TEAL),
        ("MoE grouped_mm (Skewed)", 4.39, "4.39×  (w/ bwd)", C_TEAL),
        ("FlashDecode GQA (B=1)", 3.62, "3.62×  (119 GB/s)", C_TEAL),
        ("CrossEntropy (152K vocab)", 3.14, "3.14×  (593 GB/s)", C_INDIGO),
        ("DiT AdaLN Modulate", 2.44, "2.44×  (430 GB/s)", C_INDIGO),
        ("Multi-Tensor AdamW (vs Fused)", 2.24, "2.24×  (614 GB/s)", C_INDIGO),
        ("W4A16 INT4 Decode (vs BF16)", 1.79, "1.79×  (996 eqGB/s)", C_EMERALD),
        ("GeGLU / SwiGLU", 1.70, "1.70×  (696 GB/s)", C_EMERALD),
        ("W8A8 Linear (vs BF16 linear)", 1.18, "1.18×  (74.8 TF)", C_EMERALD),
    ]

    chart_l = lx0 + 218 * S
    chart_r = lx1 - 154 * S
    chart_top = py0 + 68 * S
    chart_bot = py1 - 36 * S
    max_x = 10.5

    # Grid lines
    for tick in [0, 1, 2, 4, 6, 8, 10]:
        gx = int(chart_l + (chart_r - chart_l) * (tick / max_x))
        col = C_AMBER if tick == 1 else C_GRID
        if tick == 1:
            for yy in range(chart_top, chart_bot, 10 * S):
                d.line([(gx, yy), (gx, min(yy + 5 * S, chart_bot))], fill=col, width=2 * S)
        else:
            d.line([(gx, chart_top), (gx, chart_bot)], fill=col, width=S)
        lbl = f"{tick}×"
        d.text((gx, chart_bot + 14 * S), lbl, font=f_small, fill=C_AMBER if tick == 1 else C_MUTED, anchor="mm")

    row_h = (chart_bot - chart_top) / len(kernels)
    bar_h = int(row_h * 0.58)
    for idx, (name, sp, note, col) in enumerate(kernels):
        cy = int(chart_top + (idx + 0.5) * row_h)
        by0 = cy - bar_h // 2
        by1 = cy + bar_h // 2
        d.text((chart_l - 12 * S, cy), name, font=f_lbl, fill=C_TEXT, anchor="rm")
        bx1 = int(chart_l + (chart_r - chart_l) * (sp / max_x))
        _rounded_rect(d, (chart_l, by0, max(chart_l + 6 * S, bx1), by1), radius=4 * S, fill=col)
        d.text((bx1 + 9 * S, cy), note, font=f_val, fill=C_TEXT, anchor="lm")

    # --- RIGHT PANEL: End-to-End Speedups + VRAM ---
    _rounded_rect(d, (rx0, py0, rx1, py1), radius=12 * S, fill=C_CARD, outline=C_BORDER, width=S)
    d.text((rx0 + 20 * S, py0 + 16 * S), "End-to-End Workloads (LLM, MoE, DiT)", font=f_sec, fill=C_TEXT)
    d.text((rx0 + 20 * S, py0 + 38 * S), "Measured wall-clock step speedup vs eager + torch_musa", font=f_sec_sub, fill=C_MUTED)

    e2e = [
        ("Skewed MoE Layer (E=64)", 2.42, "2.42×  (10.8 -> 4.5 ms)", C_BLUE),
        ("Llama-3-8B Decode (B=8 BF16)", 2.25, "2.25×  (3.77 -> 1.68 ms)", C_TEAL),
        ("Llama-3-8B Decode (B=1 W4A16)", 2.08, "2.08×  (1.57 -> 0.75 ms)", C_EMERALD),
        ("Mini DiT Inference (d_head=72)", 2.05, "2.05×  (44.1 -> 21.5 ms)", C_INDIGO),
        ("Llama-3-8B Decode (B=8 W8A16)", 1.63, "1.63×  (2× smaller W)", C_EMERALD),
        ("Mini DiT Training (fwd+bwd)", 1.35, "1.35×  (94.1 -> 69.5 ms)", C_INDIGO),
        ("Mini LLM Training (+AdamW)", 1.30, "1.30×  (-302 MB)", C_BLUE),
    ]

    rc_l = rx0 + 215 * S
    rc_r = rx1 - 168 * S
    rc_top = py0 + 68 * S
    rc_bot = py0 + 345 * S
    r_max = 2.75

    for tick in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        gx = int(rc_l + (rc_r - rc_l) * (tick / r_max))
        if abs(tick - 1.0) < 1e-6:
            for yy in range(rc_top, rc_bot, 10 * S):
                d.line([(gx, yy), (gx, min(yy + 5 * S, rc_bot))], fill=C_AMBER, width=2 * S)
        else:
            d.line([(gx, rc_top), (gx, rc_bot)], fill=C_GRID, width=S)
        lbl = f"{tick:.1f}×" if tick % 1 else f"{int(tick)}×"
        d.text((gx, rc_bot + 14 * S), lbl, font=f_small, fill=C_AMBER if abs(tick - 1.0) < 1e-6 else C_MUTED, anchor="mm")

    e_row_h = (rc_bot - rc_top) / len(e2e)
    e_bar_h = int(e_row_h * 0.56)
    for idx, (name, sp, note, col) in enumerate(e2e):
        cy = int(rc_top + (idx + 0.5) * e_row_h)
        by0 = cy - e_bar_h // 2
        by1 = cy + e_bar_h // 2
        d.text((rc_l - 12 * S, cy), name, font=f_lbl, fill=C_TEXT, anchor="rm")
        bx1 = int(rc_l + (rc_r - rc_l) * (sp / r_max))
        _rounded_rect(d, (rc_l, by0, max(rc_l + 6 * S, bx1), by1), radius=4 * S, fill=col)
        d.text((bx1 + 9 * S, cy), note, font=f_val, fill=C_TEXT, anchor="lm")

    # Divider inside right panel for VRAM comparison
    div_y = rc_bot + 32 * S
    d.line([(rx0 + 20 * S, div_y), (rx1 - 20 * S, div_y)], fill=C_BORDER, width=S)
    d.text((rx0 + 20 * S, div_y + 14 * S), "128K-Vocab LM Head + CE Peak VRAM (M=8192, H=4096)", font=f_kpi_lbl, fill=C_TEXT)

    v_l = rx0 + 165 * S
    v_r = rx1 - 135 * S
    v_max = 8.0
    v_bars = [
        ("Eager Linear + CE", 7.078, "7.08 GB", C_RED_SOFT, C_MUTED),
        ("s4000 Fused LCE", 2.634, "2.63 GB  (-63%)", C_INDIGO, C_INDIGO),
    ]
    for i, (name, gb, txt, bar_col, txt_col) in enumerate(v_bars):
        by0 = div_y + 44 * S + i * 38 * S
        by1 = by0 + 24 * S
        cy = (by0 + by1) // 2
        d.text((v_l - 12 * S, cy), name, font=f_lbl, fill=C_TEXT, anchor="rm")
        bx1 = int(v_l + (v_r - v_l) * (gb / v_max))
        _rounded_rect(d, (v_l, by0, bx1, by1), radius=5 * S, fill=bar_col)
        d.text((bx1 + 10 * S, cy), txt, font=f_val, fill=txt_col, anchor="lm")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img_out = img.resize((W // S, H // S), Image.Resampling.LANCZOS)
    img_out.save(out_path, optimize=True)
    print(f"Saved {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    build_chart()
