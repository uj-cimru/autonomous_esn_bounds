"""figstyle: figure style and figure output (library module, imported by exp1-3).

Contents:
  apply                          matplotlib style: serif (STIX) text of 8 pt, figures designed at their final size
  W1, W2                         single-column (3.37 in) and double-column (6.69 in) figure widths
  save                           writes a figure: watermarked PNG at PREVIEW_DPI (default), or vector PDF and PNG at
                                 HIGH_QUALITY_DPI without watermark (with --high-quality)
  watermark                      diagonal lines, tiled text and a footer note (settings: WM_*)
  FIG_DIR                        output folder: out/fig/, or out/fig_high_quality/ (with --high-quality)
  panel_label, sys_label, short_name, free_label       panel titles, system labels and reference-line labels
Run:  none (imported); add  --high-quality  (or set HIGH_QUALITY=1) to an experiment script, e.g.
      python src/exp1.py --high-quality
"""
import os, sys
import matplotlib as mpl
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")   # <repo>/out
PREVIEW_DPI = 150
HIGH_QUALITY_DPI = 600
WM_TEXT = "PREPRINT  \u00b7  LOW-RES PREVIEW"                              # tiled diagonal watermark text
WM_FOOTER = "Low-resolution preview. Full-resolution figures: see the arXiv preprint."
WM_COLOR, WM_ALPHA = "0.30", 0.25                                       # watermark colour (grey level) and opacity
WM_SPACING_IN = 0.55                                                    # distance between watermark lines (inches)


def _high_quality():
    """True if --high-quality is on the command line, or HIGH_QUALITY is set to 1/true/yes/on in the environment."""
    if "--high-quality" in sys.argv:
        return True
    v = os.environ.get("HIGH_QUALITY", "0").strip().lower()
    if v not in ("0", "1", "true", "false", "yes", "no", "on", "off"):
        raise SystemExit(f"HIGH_QUALITY={v!r}: use 1 or 0")
    return v in ("1", "true", "yes", "on")


HIGH_QUALITY = _high_quality()
FIG_DIR = os.path.join(OUT_DIR, "fig_high_quality" if HIGH_QUALITY else "fig")      # where the experiment scripts write their figures
print("[figstyle] " + ("high-quality figures (PDF + PNG) -> out/fig_high_quality/" if HIGH_QUALITY
                       else f"preview figures (watermarked PNG, {PREVIEW_DPI} dpi) -> out/fig/; add --high-quality for full quality"))

W1, W2 = 3.37, 6.69            # inches
LS = 0.45                      # scale for marker sizes / line widths that were tuned for large figures


def apply():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "legend.frameon": False, "legend.handlelength": 2.0, "legend.columnspacing": 1.2, "legend.handletextpad": 0.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": HIGH_QUALITY_DPI if HIGH_QUALITY else PREVIEW_DPI,
    })


def panel_label(ax, text):
    """Bold-letter label at the top left of an axes, e.g. '(a) Logistic'."""
    ax.set_title(text, loc="left", fontsize=8, pad=3)


def watermark(fig):
    """Preview watermark: 45-degree lines across the whole figure, tiled diagonal text on the lines, and a footer note, added as
    figure-level artists above the axes so that the layout is unchanged."""
    from matplotlib.lines import Line2D
    W, H = fig.get_size_inches()
    t = fig.dpi_scale_trans                                              # inch coordinates: 45-degree lines stay 45 degrees
    step = WM_SPACING_IN * np.sqrt(2)                                    # spacing along an axis for a perpendicular spacing WM_SPACING_IN
    for k, x0 in enumerate(np.arange(-H, W, step)):
        fig.add_artist(Line2D([x0, x0 + H], [0, H], transform=t, color=WM_COLOR, alpha=WM_ALPHA, lw=0.5, zorder=1000))
    for k, x0 in enumerate(np.arange(-H, W, 4 * step)):                  # text on every fourth line, staggered along the line
        for y0 in np.arange(0.35 * (k % 2), H, 1.9):
            fig.text(x0 + y0, y0, WM_TEXT, transform=t, rotation=45, rotation_mode="anchor", ha="left", va="bottom",
                     fontsize=7, color=WM_COLOR, alpha=WM_ALPHA + 0.2, zorder=1001, clip_on=True)
    fig.text(0.995, 0.004, WM_FOOTER, ha="right", va="bottom", fontsize=5, color=WM_COLOR, alpha=0.9, zorder=1002)


def save(fig, path):
    """Write the figure named by `path` (extension ignored). Default: <name>.png at PREVIEW_DPI with the watermark.
    With --high-quality: <name>.pdf (vector) and <name>.png at HIGH_QUALITY_DPI, no watermark. No cropping."""
    base = path.rsplit(".", 1)[0]
    os.makedirs(os.path.dirname(base), exist_ok=True)
    if HIGH_QUALITY:
        fig.savefig(base + ".pdf"); fig.savefig(base + ".png", dpi=HIGH_QUALITY_DPI)
    else:
        watermark(fig)
        fig.savefig(base + ".png", dpi=PREVIEW_DPI, metadata={"Comment": WM_FOOTER})


def sys_label(S):
    """Short system label for panel titles: the Lorenz title lists all parameters, keep only the step size."""
    if S.title.startswith("Lorenz") and "h{=}" in S.title:
        return "Lorenz ($h{=}" + S.title.split("h{=}")[1].rstrip(")").rstrip("$") + "$)"
    return S.title


def short_name(S):
    """System name without parameters, e.g. 'Logistic', 'Hénon', 'Lorenz' (parameters are given in the caption/text)."""
    return S.title.split(" (")[0]


def free_label(ax, pos, text, orient="h", color="0.4", pad_px=2.0):
    """Label a reference line (orient="h": horizontal line at height pos; orient="v": vertical line at x = pos, text rotated 90 deg) at a
    position where the text overlaps no plotted line, other reference line or filled band. Candidate positions along the line are tried on
    both sides; the first free one is used. Call after the layout is final (after the legend was added)."""
    from matplotlib.path import Path
    fig = ax.figure; fig.canvas.draw(); rend = fig.canvas.get_renderer()
    ref = ax.transData.transform((pos, pos))[0 if orient == "v" else 1]
    pts = []
    for ln in ax.get_lines():
        xy = ln.get_xydata()
        if len(xy) < 2 or ln.get_linestyle() in ("None", "none"):
            continue
        px = ln.get_transform().transform(xy)
        if np.allclose(px[:, 0 if orient == "v" else 1], ref, atol=0.6):
            continue
        for a, b in zip(px[:-1], px[1:]):                                
            n = max(2, int(np.hypot(*(b - a)) / 2))
            pts.append(a + (b - a) * np.linspace(0, 1, n)[:, None])
    pts = np.vstack(pts) if pts else np.zeros((0, 2))
    polys = [ax.transData.transform(p.vertices) for c in ax.collections for p in c.get_paths() if len(p.vertices) > 2]
    ax_bb = ax.get_window_extent(rend)

    def hit(bb):
        e = bb.padded(pad_px)
        if len(pts) and ((pts[:, 0] > e.x0) & (pts[:, 0] < e.x1) & (pts[:, 1] > e.y0) & (pts[:, 1] < e.y1)).any():
            return True
        xs, ys = np.meshgrid(np.linspace(e.x0, e.x1, 5), np.linspace(e.y0, e.y1, 5))
        corners = np.c_[xs.ravel(), ys.ravel()]
        return any(Path(pg).contains_points(corners).any() for pg in polys)

    def try_at(xy, xytext, ha, va, rot, coords):
        ann = ax.annotate(text, xy, xycoords=coords, xytext=xytext, textcoords="offset points", ha=ha, va=va, rotation=rot,
                          color=color, fontsize=8, annotation_clip=False)
        bb = ann.get_window_extent(rend)
        if ax_bb.x0 <= bb.x0 and bb.x1 <= ax_bb.x1 and ax_bb.y0 <= bb.y0 and bb.y1 <= ax_bb.y1 and not hit(bb):
            return ann
        ann.remove()
        return None

    fr = np.linspace(0.03, 0.97, 49)
    if orient == "h":
        x0, x1 = ax.get_xlim()
        for va, off in (("bottom", 3), ("top", -3)):
            for f in fr:
                a = try_at((x0 + f * (x1 - x0), pos), (0, off), "left", va, 0, ax.transData)
                if a is not None:
                    return a
        return ax.annotate(text, (x0 + 0.02 * (x1 - x0), pos), xytext=(0, 3), textcoords="offset points", ha="left", va="bottom", color=color, fontsize=8)
    for ha, off in (("right", -3), ("left", 3)):
        for f in fr:
            a = try_at((pos, f), (off, 0), ha, "center", 90, ax.get_xaxis_transform())
            if a is not None:
                return a
    return ax.annotate(text, (pos, 0.5), xycoords=ax.get_xaxis_transform(), xytext=(-3, 0), textcoords="offset points", ha="right", va="center", rotation=90, color=color, fontsize=8)
