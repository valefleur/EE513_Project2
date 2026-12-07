import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

W, H = 6.5, 1.92
fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

TEAL = ("#E1F5EE", "#0F6E56", "#085041")
PURP = ("#EEEDFE", "#534AB7", "#3C3489")
GRAY = ("#F1EFE8", "#888780", "#444441")
bw, bh, gap, x0 = 0.92, 0.46, 0.148, 0.07

def box(x, y, title, sub, c):
    ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=c[0], ec=c[1], lw=0.6))
    if sub:
        ax.text(x + bw/2, y + bh*0.66, title, ha="center", va="center", fontsize=6.6, color=c[2], weight="bold")
        ax.text(x + bw/2, y + bh*0.30, sub, ha="center", va="center", fontsize=5.2, color=c[1], linespacing=1.1)
    else:
        ax.text(x + bw/2, y + bh/2, title, ha="center", va="center", fontsize=6.6, color=c[2], weight="bold")

def arrow(p, q, path=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, lw=0.6, color="#5F5E5A",
                                 shrinkA=0, shrinkB=0, connectionstyle=path or "arc3"))

def frame(x, y, w, h, label, right=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc="none", ec="#B4B2A9", lw=0.5, ls=(0, (3, 2))))
    ax.text(x + w - 0.06 if right else x + 0.06, y + h - 0.075, label, ha="right" if right else "left", va="center", fontsize=5.4, color="#5F5E5A", style="italic")

xs = [x0 + i*(bw + gap) for i in range(6)]
y1, y2 = 1.21, 0.17
row1 = [("Raw DNG", "RGGB mosaic", GRAY),
        ("Black Level", "per channel,\ndark frames", TEAL),
        ("Defects", "hot pixels,\nper ISO", TEAL),
        ("Lens Shading", "per-channel\ngain map", TEAL),
        ("White Balance", "Project 1 gains,\nsaturation cap", TEAL),
        ("Denoising", "NLM or DnCNN,\nVST domain", TEAL)]
row2 = [("Demosaicing", "Malvar-He-Cutler", PURP),
        ("Color Matrix", "CCM, Bradford\nD50 to D65", PURP),
        ("Tone Curve", "exposure,\nsRGB curve", PURP),
        ("Sharpening", "unsharp mask,\nσ 1 px, 0.6", PURP),
        ("sRGB Image", "display output", GRAY)]

frame(xs[1] - 0.05, y1 - 0.06, xs[5] + bw - xs[1] + 0.10, bh + 0.27, "Bayer planes (R, G1, G2, B), half resolution")
frame(xs[0] - 0.05, y2 - 0.06, xs[3] + bw - xs[0] + 0.10, bh + 0.27, "RGB, full resolution", right=True)
for x, (t, s, c) in zip(xs, row1): box(x, y1, t, s, c)
for x, (t, s, c) in zip(xs, row2): box(x, y2, t, s, c)
for i in range(5):
    arrow((xs[i] + bw, y1 + bh/2), (xs[i+1], y1 + bh/2))
for i in range(4):
    arrow((xs[i] + bw, y2 + bh/2), (xs[i+1], y2 + bh/2))
# Denoising -> Demosaicing: down the right edge, back along the gutter, down into row 2
xr, yg = xs[5] + bw/2, (y1 - 0.06 + y2 + bh + 0.21) / 2
xl = xs[0] + bw/2
ax.plot([xr, xr, xl], [y1, yg, yg], color="#5F5E5A", lw=0.6, solid_capstyle="butt")
arrow((xl, yg), (xl, y2 + bh))
fig.savefig("Figures/isp_stage_flow.png", dpi=300, facecolor="white")
