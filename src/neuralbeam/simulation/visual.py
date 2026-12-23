
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import textwrap

ROOT = Path.cwd()
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "premium"
OUTPUT.mkdir(parents=True, exist_ok=True)

BG = "#0B1220"
PANEL = "#111C2E"
WHITE = "#F1F5F9"
MUTED = "#94A3B8"
GREEN = "#A3E635"
CYAN = "#38BDF8"
BORDER = "#26364B"

W, H = 1800, 1150

def get_font(size, bold=False):
    paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold else
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/Library/Fonts/Arial Bold.ttf" if bold else
        "/Library/Fonts/Arial.ttf"
    ]

    for path in paths:
        if Path(path).exists():
            return ImageFont.truetype(path, size)

    return ImageFont.load_default()

def create_visual(filename, title, subtitle, caption, accent):
    source = RESULTS / filename

    if not source.exists():
        raise FileNotFoundError(f"Missing source image: {source}")

    chart = Image.open(source).convert("RGB")

    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    # Header
    draw.text(
        (105, 75),
        "NEURALBEAM-6G",
        font=get_font(27, True),
        fill=GREEN
    )

    draw.text(
        (105, 135),
        title,
        font=get_font(53, True),
        fill=WHITE
    )

    draw.text(
        (105, 215),
        subtitle,
        font=get_font(23),
        fill=MUTED
    )

    # Accent line
    draw.rounded_rectangle(
        (105, 275, 1695, 282),
        radius=3,
        fill=accent
    )

    # Chart panel
    panel_box = (85, 320, 1715, 930)

    draw.rounded_rectangle(
        panel_box,
        radius=24,
        fill=PANEL,
        outline=BORDER,
        width=2
    )

    # Fit original chart inside panel without distortion
    chart.thumbnail((1540, 555), Image.Resampling.LANCZOS)

    x = (W - chart.width) // 2
    y = 345 + (555 - chart.height) // 2

    # White chart background maintains original plot readability
    canvas.paste(chart, (x, y))

    # Footer
    draw.text(
        (105, 980),
        caption,
        font=get_font(22, True),
        fill=CYAN
    )

    draw.text(
        (105, 1030),
        "Simulation-based research  |  NeuralBeam-6G",
        font=get_font(19),
        fill=MUTED
    )

    draw.text(
        (1695, 1030),
        "WIRELESS AI RESEARCH",
        font=get_font(17, True),
        fill=GREEN,
        anchor="ra"
    )

    output_path = OUTPUT / filename.replace(
        ".png", "_premium.png"
    )

    canvas.save(output_path, quality=95)

    print(f"Generated: {output_path}")

# Visual 1: Rayleigh channel
create_visual(
    filename="rayleigh_fading.png",
    title="Rayleigh Channel Fading",
    subtitle="Wireless channel modelling | Stochastic fading simulation",
    caption="EXPERIMENT 002  /  WIRELESS CHANNEL MODELLING",
    accent=CYAN
)

# Visual 2: Conventional beam selection
create_visual(
    filename="beam_selection.png",
    title="Conventional Beam Selection",
    subtitle="Beamforming simulation | Selected beam versus actual user angle",
    caption="EXPERIMENT 001  /  SPATIAL BEAMFORMING",
    accent=GREEN
)

print("\nBoth premium visuals generated successfully.")