"""Build the project overview slide show shown in the README (animated GIF).

Usage: python scripts/make_slides.py
The numbers are typed in from the README; update both together.
"""

from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "docs" / "img" / "overview.gif"
SIZE = (1280, 720)
MARGIN = 90
BACKGROUND, TEXT, MUTED, ACCENT, LINE = "#111920", "#e4ebf1", "#aeb9c4", "#e3a1b3", "#27333e"

# (title, bullets, footnote, seconds on screen)
SLIDES = [
    (
        "PV Forecast Arena",
        [
            "How well can a solar plant's output be forecast?",
            "Tomorrow (day-ahead) and 1-6 hours ahead",
            "Which method is worth using?",
        ],
        "",
        5,
    ),
    (
        "Data",
        [
            "One real plant: 893 kW DC, California (NREL PVDAQ)",
            "23 months: 2024 for development, 2025 held out",
            "Archived GFS weather forecasts, not the weather that happened",
        ],
        "",
        7,
    ),
    (
        "Honest testing",
        [
            "Only data available when the forecast was issued",
            "Train on the past, test on the future",
            "Leakage tests: change the future, the forecast must not move",
            "Every model is compared with smart persistence",
        ],
        "",
        8,
    ),
    (
        "Methods compared",
        [
            "Persistence and smart persistence",
            "Physics model of the plant (pvlib)",
            "LightGBM and XGBoost",
            "Hybrid: physics + LightGBM on its error",
            "LSTM and Temporal Fusion Transformer",
        ],
        "",
        8,
    ),
    (
        "Day-ahead: the hybrid wins",
        [
            "Error 14.8% of capacity on the held-out year 2025",
            "28% better than smart persistence",
            "11% better than physics alone",
            "About 80% of the squared error is in the irradiance input",
        ],
        "Error = nRMSE on daytime hours; improvements are in nRMSE.",
        9,
    ),
    (
        "1-6 hours ahead",
        [
            "A fresher weather forecast matters most",
            "Error down 28% at 1 h and 10% at 6 h",
            "Recent plant measurements help for about 3 hours",
        ],
        "Against the day-ahead hybrid, held-out year 2025.",
        7,
    ),
    (
        "Uncertainty and money",
        [
            "Forecast a range, not only one number",
            "Imbalance cost down 9% when a shortfall costs twice a surplus",
            "Limit: the 80% band covers only 63% of hours",
        ],
        "2024 development period, scenario prices, not market data.",
        9,
    ),
    (
        "Limits",
        [
            "One plant, 23 months",
            "The plant drifted at the end of 2025: all models over-forecast",
            "Deep learning lost on this small dataset",
        ],
        "",
        7,
    ),
    (
        "See the results",
        [
            "Live viewer: pv-forecast-arena-ddg9bmsxem37hkcw29ye3w",
            ".streamlit.app",
            "Code and method: github.com/owl-solar/pv-forecast-arena",
        ],
        "Marharyta Cherkashyna",
        7,
    ),
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """DejaVu Sans ships with matplotlib, so the slides look the same on every machine."""
    weight = "bold" if bold else "normal"
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight=weight))
    return ImageFont.truetype(path, size)


def wrap(draw: ImageDraw.ImageDraw, text: str, face: ImageFont.FreeTypeFont) -> list[str]:
    lines = [""]
    for word in text.split():
        candidate = f"{lines[-1]} {word}".strip()
        if lines[-1] and draw.textlength(candidate, font=face) > SIZE[0] - 2 * MARGIN - 40:
            lines.append(word)
        else:
            lines[-1] = candidate
    return lines


def render(number: int, title: str, bullets: list[str], footnote: str) -> Image.Image:
    image = Image.new("RGB", SIZE, BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((MARGIN, 80), title, font=font(54, bold=True), fill=TEXT)
    draw.rectangle([MARGIN, 168, MARGIN + 120, 174], fill=ACCENT)
    face, y = font(34), 220
    for bullet in bullets:
        # A line starting with a dot continues the previous one (a long address).
        if bullet.startswith("."):
            y -= 24
        else:
            draw.ellipse([MARGIN, y + 15, MARGIN + 12, y + 27], fill=ACCENT)
        for line in wrap(draw, bullet, face):
            draw.text((MARGIN + 40, y), line, font=face, fill=TEXT)
            y += 48
        y += 24
    draw.text((MARGIN, 640), footnote, font=font(22), fill=MUTED)
    draw.text(
        (SIZE[0] - MARGIN, 640), f"{number} / {len(SLIDES)}", font=font(22), fill=MUTED, anchor="ra"
    )
    draw.rectangle([0, SIZE[1] - 8, SIZE[0], SIZE[1]], fill=LINE)
    draw.rectangle([0, SIZE[1] - 8, SIZE[0] * number // len(SLIDES), SIZE[1]], fill=ACCENT)
    return image


def main() -> None:
    frames = [render(i, *slide[:3]) for i, slide in enumerate(SLIDES, start=1)]
    frames[0].save(
        OUT,
        save_all=True,
        append_images=frames[1:],
        duration=[slide[3] * 1000 for slide in SLIDES],
        loop=0,
        optimize=True,
    )
    print(f"{OUT.name}: {len(frames)} slides, {sum(s[3] for s in SLIDES)} s")


if __name__ == "__main__":
    main()
