"""Journal figure style (AIP / Chaos): final-size figures, >= 8 pt text, vector PDF + 600 dpi PNG.
Widths: single column 3.37 in, double column 6.69 in. Design every figure at its final size so nothing is rescaled in LaTeX."""
import matplotlib as mpl
import numpy as np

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
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
    })


def panel_label(ax, text):
    """Bold-letter label at the top left of an axes, e.g. '(a) Logistic'."""
    ax.set_title(text, loc="left", fontsize=8, pad=3)


def save(fig, path):
    """Write <path without extension>.pdf (vector, for submission) and .png (600 dpi). No cropping: the size is the design size."""
    base = path.rsplit(".", 1)[0]
    fig.savefig(base + ".pdf"); fig.savefig(base + ".png", dpi=600)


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
