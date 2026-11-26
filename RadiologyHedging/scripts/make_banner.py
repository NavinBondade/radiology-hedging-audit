"""Generate the README header banner: certainty fading into doubt."""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "banner.png"

W, H, DPI = 1600, 400, 100
BG = "#f6f8fb"
DARK = np.array(to_rgb("#1f2933"))
BLUE = np.array(to_rgb("#4a6fa5"))
RED = np.array(to_rgb("#c0504d"))
BGC = np.array(to_rgb(BG))

rng = np.random.default_rng(7)

# (phrase, x in 0..1600, row y in 0..400, colour key)
ROWS = [
    [("no", 70, 300, "d"), ("shows", 330, 300, "d"), ("likely", 640, 300, "b"),
     ("possible", 960, 300, "g"), ("questionable", 1260, 300, "g")],
    [("there is", 140, 200, "d"), ("consistent with", 470, 200, "d"),
     ("suggestive of", 850, 200, "b"), ("may represent", 1145, 200, "g"),
     ("cannot exclude", 1385, 200, "r")],
    [("without", 90, 100, "d"), ("probable", 400, 100, "b"),
     ("suspected", 690, 100, "b"), ("versus", 1000, 100, "g"),
     ("cannot be excluded", 1270, 100, "g")],
]


def mix(c, t):
    """Blend colour c towards background by fraction t."""
    return tuple(c * (1 - t) + BGC * t)


def main():
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.set_facecolor(BG)

    # extremely faint dot grid
    gx, gy = np.meshgrid(np.arange(40, W, 40), np.arange(40, H, 40))
    ax.scatter(gx, gy, s=1.2, color=mix(DARK, 0.93), lw=0, zorder=0)

    # thin red guide line, gently undulating, fading to the right
    xs = np.linspace(40, W - 40, 400)
    ys = 152 + 6 * np.sin(xs / 260.0)
    for i in range(len(xs) - 1):
        t = xs[i] / W
        ax.plot(xs[i:i + 2], ys[i:i + 2], color=mix(RED, 0.55 + 0.35 * t),
                lw=0.9, solid_capstyle="butt", zorder=1)

    for row in ROWS:
        for text, x, y, key in row:
            t = x / W  # 0 = certain, 1 = doubtful
            size = 30 - 16 * t
            fade = 0.0 + 0.88 * t ** 1.2
            base = {"d": DARK, "b": BLUE, "g": DARK, "r": RED}[key]
            if key == "r":
                fade = 0.62
            col = mix(base, fade)
            yy = y + rng.uniform(-6, 6)
            weight = "bold" if t < 0.3 else "normal"
            # soft blur: offset ghost copies that grow with doubt
            nghost = int(round(6 * t))
            for k in range(nghost):
                dx, dy = rng.normal(0, 0.9 * t, 2)
                ax.text(x + dx, yy + dy, text, fontsize=size, family="DejaVu Sans",
                        weight=weight, color=col, alpha=0.10, va="center",
                        ha="left", zorder=2)
            ax.text(x, yy, text, fontsize=size, family="DejaVu Sans",
                    weight=weight, color=col, alpha=1.0 - 0.35 * t,
                    va="center", ha="left", zorder=3)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=DPI, facecolor=BG)
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
