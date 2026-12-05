#!/usr/bin/env python3
"""Draw the explanatory diagrams used in Physics.md and Discretisation.md.

Usage:  python3 MakeFigures.py [--preview DIR]   (needs numpy + matplotlib)
Writes SVG files to ./Images/ (about 40 s; the conditioning figure solves a small EFIE sweep).
The Validation sweep plots read cached solver results from ./Data/*.csv (see ComputeValidationData.py). The mesh and RWG figures are computed from the solver's own
Mesh / RwgBasis classes, so they show exactly what the code builds.
--preview DIR additionally writes PNG copies to DIR for quick viewing.
"""
import sys
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle, Arc, FancyBboxPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

DOCS_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS_DIR.parent / "Python"))
from Bem.Mesh import Mesh, rectGrid, icoSphere, mergeMeshes  # noqa: E402
from Bem.Rwg import RwgBasis  # noqa: E402
from Bem.Quadrature import TRI_BARY, TRI_WEIGHTS  # noqa: E402
from Bem.Efie import analyticPotentials  # noqa: E402

OUT_DIR = DOCS_DIR / "Images"
PREVIEW_DIR = pathlib.Path(sys.argv[sys.argv.index("--preview") + 1]) if "--preview" in sys.argv else None

# Same categorical order as Python/Validation/PlotAirPatchLensMesh.py: patch/PEC, ground, probe, lens.
PEC_BLUE, GROUND_ORANGE, PROBE_GREEN, LENS_YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT_INK, MUTED_INK, EDGE_INK, GAP_RED = "#1f1f1f", "#6b6b6b", "#3b3b3b", "#d62728"
PLUS_FILL, MINUS_FILL = "#dbe9fb", "#fde3d6"  # light tints of blue / orange for T+ and T-
MEDIUM0_FILL, MEDIUM1_FILL, NULL_FILL = "#f4f8fd", "#fdf0cc", "#eeeeee"

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT_INK, "axes.edgecolor": MUTED_INK,
    "mathtext.fontset": "cm", "svg.hashsalt": "EMSolverDocs", "svg.fonttype": "path",
})


def save(fig, name):
    path = OUT_DIR / f"{name}.svg"
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.08, metadata={"Date": None})
    if PREVIEW_DIR is not None:
        fig.savefig(PREVIEW_DIR / f"{name}.png", facecolor="white", bbox_inches="tight", pad_inches=0.08, dpi=110)
    plt.close(fig)
    print("wrote", path.relative_to(DOCS_DIR))


def blankAxes(ax, xlim, ylim):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_aspect("equal"); ax.axis("off")


def arrow(ax, start, end, color=TEXT_INK, lw=1.6, style="-|>", scale=12, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=scale, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, **kw))


def lensOutline(center, radius, n=200):
    t = np.linspace(0, 2 * np.pi, n)
    return center[0] + radius * np.cos(t), center[1] + radius * np.sin(t)


# ---------------------------------------------------------------- Physics figures

def problemSetup():
    """Side view of the coupled problem: PEC antenna + dielectric lens in an unbounded medium 0."""
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    blankAxes(ax, (-3.4, 4.6), (-0.9, 5.0))
    ax.add_patch(Rectangle((-3.4, -0.9), 8.0, 5.9, facecolor=MEDIUM0_FILL, edgecolor="none", zorder=0))
    ax.text(-3.2, 4.65, r"medium 0: $(\varepsilon_0,\mu_0)$, unbounded", color=MUTED_INK, fontsize=10)

    # ground, patch, probe, gap
    ax.plot([-2.4, 2.4], [0, 0], color=GROUND_ORANGE, lw=5, solid_capstyle="butt")
    ax.plot([-1.6, 1.6], [0.6, 0.6], color=PEC_BLUE, lw=5, solid_capstyle="butt")
    ax.plot([-0.8, -0.8], [0, 0.6], color=PROBE_GREEN, lw=4)
    ax.plot([-0.93, -0.67], [0.3, 0.3], color=GAP_RED, lw=3)
    ax.annotate("delta-gap feed $V$", (-0.93, 0.3), (-3.3, 0.25), color=GAP_RED, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=GAP_RED, lw=0.8))
    ax.text(2.5, -0.08, "ground plate (PEC)", color=TEXT_INK, fontsize=9, va="center")
    ax.text(1.7, 0.62, "patch (PEC)", color=TEXT_INK, fontsize=9, va="center")
    ax.annotate("probe (PEC)", (-0.8, 0.12), (-2.9, -0.55), color=TEXT_INK, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=MUTED_INK, lw=0.8))
    ax.text(0.0, -0.55, r"PEC surface $S_P$: unknown $\mathbf{J}_P$ only", ha="left", fontsize=9, color=PEC_BLUE)

    # lens
    c, r = (0.0, 2.55), 1.35
    ax.add_patch(Circle(c, r, facecolor=MEDIUM1_FILL, edgecolor=LENS_YELLOW, lw=3))
    ax.text(0, 2.75, r"medium 1", ha="center", fontsize=10)
    ax.text(0, 2.35, r"$(\varepsilon_0\varepsilon_r,\ \mu_0\mu_r)$", ha="center", fontsize=10)
    for ang in (25, 155, 90 + 45):
        p = np.array(c) + r * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        d = 0.55 * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        arrow(ax, p, p + d, color=TEXT_INK, lw=1.2)
    ax.text(1.75, 3.55, r"$\hat n$ (outward)", fontsize=10)
    ax.text(1.45, 1.35, r"lens surface $S_L$:", fontsize=9, color="#8a5d00")
    ax.text(1.45, 1.05, r"unknowns $\mathbf{J}_L,\ \mathbf{M}_L$", fontsize=9, color="#8a5d00")
    ax.annotate("", (0, 1.2), (0, 0.65), arrowprops=dict(arrowstyle="<->", color=MUTED_INK, lw=0.8))
    ax.text(0.08, 0.86, "air gap: surfaces must not touch", fontsize=8, color=MUTED_INK)

    # incident plane wave
    for k in range(3):
        x0 = 3.0 + 0.35 * k
        ax.plot([x0 - 0.5, x0 + 0.5], [4.2 - 0.35 * k + 0.5, 4.2 - 0.35 * k - 0.5], color=MUTED_INK, lw=1, ls="--")
    arrow(ax, (4.3, 4.3), (3.2, 3.2), color=TEXT_INK)
    ax.text(3.85, 3.55, r"$\hat k$", fontsize=11)
    ax.text(3.2, 4.65, r"$\mathbf{E}^{\rm inc},\mathbf{H}^{\rm inc}$ (scattering)", fontsize=9, color=MUTED_INK)
    # far-field observer
    arrow(ax, (-1.45, 3.45), (-2.6, 4.05), color=MUTED_INK, lw=1.2, linestyle="--")
    ax.text(-3.3, 3.1, r"far field $\mathbf{E}_{\rm far}(\hat r)$", fontsize=9, color=MUTED_INK)
    save(fig, "PhysicsProblemSetup")


def equivalence():
    """Original problem -> exterior equivalent -> interior equivalent."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    titles = ["(a) original problem", "(b) exterior equivalent", "(c) interior equivalent"]
    for ax, title in zip(axes, titles):
        blankAxes(ax, (-2, 2), (-2.0, 2.1))
        ax.set_title(title, fontsize=11, pad=4)

    # (a)
    ax = axes[0]
    ax.add_patch(Rectangle((-2, -2), 4, 4.1, facecolor=MEDIUM0_FILL, edgecolor="none"))
    ax.add_patch(Circle((0, 0), 1.0, facecolor=MEDIUM1_FILL, edgecolor=LENS_YELLOW, lw=2.5))
    ax.text(0, 0.1, r"$\mathbf{E}_1,\mathbf{H}_1$", ha="center", fontsize=12)
    ax.text(0, -0.35, r"$(\varepsilon_1,\mu_1)$", ha="center", fontsize=10)
    ax.text(-1.85, 1.65, r"$\mathbf{E}_0,\mathbf{H}_0$  $(\varepsilon_0,\mu_0)$", fontsize=11)
    ax.text(0, -1.75, r"tangential $\mathbf{E},\mathbf{H}$ continuous on $S$", ha="center", fontsize=9,
            color=MUTED_INK)
    arrow(ax, (0.707, 0.707), (1.2, 1.2)); ax.text(1.2, 0.85, r"$\hat n$", fontsize=12)

    # (b) exterior: medium 0 everywhere, zero field inside, currents J, M on S
    ax = axes[1]
    ax.add_patch(Rectangle((-2, -2), 4, 4.1, facecolor=MEDIUM0_FILL, edgecolor="none"))
    ax.add_patch(Circle((0, 0), 1.0, facecolor=NULL_FILL, edgecolor=PEC_BLUE, lw=2.5, ls=(0, (4, 2))))
    ax.text(0, 0.1, r"$\mathbf{0}$", ha="center", fontsize=14)
    ax.text(0, -0.35, r"$(\varepsilon_0,\mu_0)$", ha="center", fontsize=10)
    ax.text(-1.85, 1.65, r"$\mathbf{E}_0,\mathbf{H}_0$  $(\varepsilon_0,\mu_0)$", fontsize=11)
    for ang in np.radians([200, 250, 300]):
        p = np.array([np.cos(ang), np.sin(ang)])
        t = np.array([-np.sin(ang), np.cos(ang)])
        arrow(ax, p - 0.25 * t, p + 0.25 * t, color=PEC_BLUE, lw=1.4)
    ax.text(0.85, -1.05, r"$\mathbf{J}=\hat n\times\mathbf{H}_0$", fontsize=10, color=PEC_BLUE)
    ax.text(0.85, -1.4, r"$\mathbf{M}=-\hat n\times\mathbf{E}_0$", fontsize=10, color=PEC_BLUE)
    ax.text(0, -1.75, r"$(\mathbf{J},\mathbf{M})$ radiate in medium 0", ha="center", fontsize=9, color=MUTED_INK)

    # (c) interior: medium 1 everywhere, zero field outside, currents -J, -M
    ax = axes[2]
    ax.add_patch(Rectangle((-2, -2), 4, 4.1, facecolor=NULL_FILL, edgecolor="none"))
    ax.add_patch(Circle((0, 0), 1.0, facecolor=MEDIUM1_FILL, edgecolor=GROUND_ORANGE, lw=2.5, ls=(0, (4, 2))))
    ax.text(0, 0.1, r"$\mathbf{E}_1,\mathbf{H}_1$", ha="center", fontsize=12)
    ax.text(0, -0.35, r"$(\varepsilon_1,\mu_1)$", ha="center", fontsize=10)
    ax.text(-1.85, 1.65, r"$\mathbf{0}$  $(\varepsilon_1,\mu_1)$ everywhere", fontsize=11)
    for ang in np.radians([200, 250, 300]):
        p = np.array([np.cos(ang), np.sin(ang)])
        t = np.array([-np.sin(ang), np.cos(ang)])
        arrow(ax, p + 0.25 * t, p - 0.25 * t, color=GROUND_ORANGE, lw=1.4)
    ax.text(1.05, -0.35, r"$-\mathbf{J}$", fontsize=11, color=GROUND_ORANGE)
    ax.text(1.05, -0.7, r"$-\mathbf{M}$", fontsize=11, color=GROUND_ORANGE)
    ax.text(0, -1.75, r"$(-\mathbf{J},-\mathbf{M})$ radiate in medium 1", ha="center", fontsize=9, color=MUTED_INK)
    fig.subplots_adjust(wspace=0.05)
    save(fig, "PhysicsEquivalence")


def jumpTerm():
    """Observation point approaching S from outside and inside; the small disc gives +-1/2."""
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    blankAxes(ax, (-4, 4.4), (-2.2, 1.9))
    x = np.linspace(-3.6, 3.6, 200)
    y = 0.08 * np.sin(x * 0.9)
    ax.fill_between(x, y, 1.8, color=MEDIUM0_FILL)
    ax.fill_between(x, -1.8, y, color=MEDIUM1_FILL)
    ax.plot(x, y, color=LENS_YELLOW, lw=3)
    ax.text(-3.5, 1.45, "outside (medium 0)", fontsize=10)
    ax.text(-3.5, -1.45, "inside (medium 1)", fontsize=10)
    ax.text(3.65, 0.2, r"$S$", fontsize=13)
    arrow(ax, (2.8, 0.06), (2.8, 0.9)); ax.text(2.9, 0.65, r"$\hat n$", fontsize=12)

    # small disc of radius delta around the projection point
    ax.add_patch(Rectangle((-0.45, -0.05), 0.9, 0.1, facecolor=PEC_BLUE, edgecolor="none", alpha=0.85))
    ax.text(0.55, -0.4, r"disc $|\mathbf{r}'-\mathbf{r}_0|<\delta$", ha="left", fontsize=9, color=PEC_BLUE)
    for yy, lbl, sign in ((1.1, r"$\mathbf{r}\to S^+$", "+"), (-1.1, r"$\mathbf{r}\to S^-$", "-")):
        ax.plot([0], [yy], "o", color=TEXT_INK, ms=6)
        arrow(ax, (0, yy), (0, 0.18 if yy > 0 else -0.18), color=MUTED_INK, lw=1.0, linestyle="--")
        ax.text(0.15, yy, lbl, fontsize=11, va="center")
    ax.text(-3.6, 0.55, r"PV integral: everything except the disc", fontsize=9, color=MUTED_INK)
    ax.text(0.9, 1.15, r"disc adds $+\frac{1}{2}\,\mathbf{J}\times\hat n$", fontsize=11, color=TEXT_INK)
    ax.text(0.9, -1.15, r"disc adds $-\frac{1}{2}\,\mathbf{J}\times\hat n$", fontsize=11, color=TEXT_INK)
    ax.fill_between(x, -2.2, -1.8, color="white")
    ax.text(0.2, -2.05, "PMCHWT sums the two sides: the ½ terms cancel, only PV integrals remain",
            ha="center", fontsize=9, color=MUTED_INK)
    save(fig, "PhysicsJumpTerm")


def coupledBlocks():
    """Block structure of the coupled EFIE + PMCHWT matrix, with medium-0 / medium-0+1 shading."""
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    blankAxes(ax, (-1.6, 9.6), (-0.9, 4.9))
    widths = [2.0, 1.6, 1.6]  # N_P, N_L, N_L (schematic)
    xs = np.cumsum([0] + widths)
    ys = 4.2 - np.cumsum([0] + [1.5, 1.2, 1.2])
    labels = [[r"$Z^0_{PP}$", r"$Z^0_{PL}$", r"$K^0_{PL}$"],
              [r"$Z^0_{LP}$", r"$Z^0_{LL}+Z^1_{LL}$", r"$K^0_{LL}+K^1_{LL}$"],
              [r"$-K^0_{LP}$", r"$-(K^0_{LL}+K^1_{LL})$", r"$Y^0_{LL}+Y^1_{LL}$"]]
    for i in range(3):
        for j in range(3):
            both = i > 0 and j > 0
            ax.add_patch(Rectangle((xs[j] + 0.03, ys[i + 1] + 0.03), widths[j] - 0.06, ys[i] - ys[i + 1] - 0.06,
                                   facecolor=MEDIUM1_FILL if both else MEDIUM0_FILL,
                                   edgecolor=LENS_YELLOW if both else PEC_BLUE, lw=1.2))
            ax.text(xs[j] + widths[j] / 2, (ys[i] + ys[i + 1]) / 2, labels[i][j], ha="center", va="center",
                    fontsize=8.5 if both else 11)
    rowNames = [r"PEC rows, $\mathbf{E}$ test", r"lens rows, $\mathbf{E}$ test", r"lens rows, $\mathbf{H}$ test"]
    for i, name in enumerate(rowNames):
        ax.text(-0.1, (ys[i] + ys[i + 1]) / 2, name, ha="right", va="center", fontsize=9, color=MUTED_INK)
    for j, name in enumerate([r"$\mathbf{J}_P$ ($N_P$)", r"$\mathbf{J}_L$ ($N_L$)", r"$\mathbf{M}_L$ ($N_L$)"]):
        ax.text(xs[j] + widths[j] / 2, 4.4, name, ha="center", fontsize=10)
    # unknown and rhs vectors
    xv = xs[-1] + 0.5
    for i, (u, rhs) in enumerate(zip([r"$\mathbf{J}_P$", r"$\mathbf{J}_L$", r"$\mathbf{M}_L$"],
                                     [r"$\mathbf{V}^E_P$", r"$\mathbf{V}^E_L$", r"$\mathbf{V}^H_L$"])):
        ax.add_patch(Rectangle((xv, ys[i + 1] + 0.03), 0.55, ys[i] - ys[i + 1] - 0.06, facecolor="white", edgecolor=EDGE_INK))
        ax.text(xv + 0.275, (ys[i] + ys[i + 1]) / 2, u, ha="center", va="center", fontsize=10)
        ax.add_patch(Rectangle((xv + 1.25, ys[i + 1] + 0.03), 0.55, ys[i] - ys[i + 1] - 0.06, facecolor="white",
                               edgecolor=EDGE_INK))
        ax.text(xv + 1.525, (ys[i] + ys[i + 1]) / 2, rhs, ha="center", va="center", fontsize=10)
    ax.text(xv + 0.9, 2.1, "=", fontsize=16, ha="center", va="center")
    ax.add_patch(Rectangle((-1.5, -0.8), 0.3, 0.25, facecolor=MEDIUM0_FILL, edgecolor=PEC_BLUE))
    ax.text(-1.1, -0.68, "medium 0 only (interaction through free space)", va="center", fontsize=9)
    ax.add_patch(Rectangle((4.6, -0.8), 0.3, 0.25, facecolor=MEDIUM1_FILL, edgecolor=LENS_YELLOW))
    ax.text(5.0, -0.68, "medium 0 + medium 1 (lens ↔ lens)", va="center", fontsize=9)
    save(fig, "PhysicsCoupledBlocks")


def farFieldGeometry():
    """Path difference r_hat . r' that gives the far-field phase factor."""
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    blankAxes(ax, (-1.2, 6.2), (-0.8, 4.0))
    o = np.array([0.0, 0.0])
    rHat = np.array([np.cos(np.radians(28)), np.sin(np.radians(28))])
    rp = np.array([0.9, 1.5])
    ax.add_patch(Polygon([[-0.6, 0.6], [0.6, 2.1], [1.7, 1.6], [0.9, -0.1]], closed=True,
                         facecolor=PLUS_FILL, edgecolor=PEC_BLUE, lw=1.5))
    ax.text(-0.9, 2.1, r"source surface $S$", fontsize=9, color=PEC_BLUE)
    ax.plot(*o, "o", color=TEXT_INK, ms=5); ax.text(-0.35, -0.35, "origin", fontsize=9)
    ax.plot(*rp, "o", color=GROUND_ORANGE, ms=6)
    arrow(ax, o, rp, color=GROUND_ORANGE); ax.text(0.15, 1.0, r"$\mathbf{r}'$", fontsize=13, color=GROUND_ORANGE)
    far = 5.6
    arrow(ax, o, far * rHat, color=TEXT_INK, lw=1.2)
    arrow(ax, rp, rp + (far - rp @ rHat) * rHat, color=MUTED_INK, lw=1.0, linestyle="--")
    ax.text(*(far * rHat + [0.05, -0.3]), r"$\hat r$ to observer", fontsize=10)
    foot = (rp @ rHat) * rHat
    ax.plot([rp[0], foot[0]], [rp[1], foot[1]], color=MUTED_INK, lw=0.8, ls=":")
    ax.plot([0, foot[0]], [0, foot[1]], color=GAP_RED, lw=3)
    ax.text(foot[0] * 0.45 + 0.1, foot[1] * 0.45 - 0.42, r"$\hat r\cdot\mathbf{r}'$", fontsize=12, color=GAP_RED)
    ax.text(2.6, 0.75, r"$|\mathbf{r}-\mathbf{r}'|\approx r-\hat r\cdot\mathbf{r}'$", fontsize=12)
    ax.text(2.6, 0.2, r"$\Rightarrow\ G\approx\frac{e^{-jkr}}{4\pi r}\,e^{+jk\hat r\cdot\mathbf{r}'}$", fontsize=12)
    save(fig, "PhysicsFarFieldGeometry")


def deltaGap():
    """Gap edge on a strip: T+, T-, impressed voltage and terminal current."""
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    blankAxes(ax, (-3.3, 3.6), (-1.5, 1.7))
    xs = np.arange(-3, 4)
    for i in range(len(xs) - 1):
        a, b = xs[i], xs[i + 1]
        fill = PLUS_FILL if a == -1 else MINUS_FILL if a == 0 else "white"
        ax.add_patch(Polygon([[a, -1], [b, -1], [b, 1]], facecolor=fill, edgecolor=EDGE_INK, lw=0.8))
        ax.add_patch(Polygon([[a, -1], [b, 1], [a, 1]], facecolor=fill if a != -1 else "white",
                             edgecolor=EDGE_INK, lw=0.8))
    ax.add_patch(Polygon([[-1, -1], [0, -1], [0, 1]], facecolor=PLUS_FILL, edgecolor=EDGE_INK, lw=0.8))
    ax.add_patch(Polygon([[0, -1], [1, 1], [0, 1]], facecolor=MINUS_FILL, edgecolor=EDGE_INK, lw=0.8))
    ax.plot([0, 0], [-1, 1], color=GAP_RED, lw=4)
    ax.text(-0.45, -0.55, r"$T^+$", fontsize=12); ax.text(0.2, 0.45, r"$T^-$", fontsize=12)
    ax.text(0.08, -1.35, r"gap edge, length $l_m$", fontsize=9, color=GAP_RED)
    arrow(ax, (-0.35, 1.25), (0.35, 1.25), color=GAP_RED, lw=1.6)
    ax.text(0.45, 1.2, r"$\mathbf{E}^{\rm imp}$ across the gap, $\int\mathbf{E}^{\rm imp}\cdot d\mathbf{l}=V$",
            fontsize=10, color=GAP_RED)
    arrow(ax, (-0.6, 0.15), (0.6, 0.15), color=PEC_BLUE, lw=2.2, scale=16)
    ax.text(-0.75, 0.35, r"$I=s_m\,c_m\,l_m$", fontsize=11, color=PEC_BLUE, ha="right")
    ax.text(3.15, 0.0, r"$Z_{\rm in}=V/I$", fontsize=13, va="center")
    ax.text(-3.0, -1.35, r"$\mathbf{E}^{\rm imp}=V\,\delta(x)\,\hat x$  $\Rightarrow$  $V_m=V\,l_m$",
            fontsize=10)
    save(fig, "PhysicsDeltaGap")


# ---------------------------------------------------------------- Discretisation figures

def triangleAnatomy():
    """Vertices, local-vertex/edge convention, normal, centroid, area."""
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    blankAxes(ax, (-0.6, 4.6), (-0.7, 3.4))
    v = np.array([[0.0, 0.0], [4.0, 0.3], [1.4, 3.0]])
    ax.add_patch(Polygon(v, facecolor=PLUS_FILL, edgecolor=PEC_BLUE, lw=2))
    offs = [(-0.45, -0.3), (0.12, -0.3), (-0.1, 0.15)]
    for k in range(3):
        ax.plot(*v[k], "o", color=PEC_BLUE, ms=6)
        ax.text(*(v[k] + offs[k]), rf"$\mathbf{{v}}_{k}$", fontsize=13)
        a, b = v[(k + 1) % 3], v[(k + 2) % 3]
        m = 0.5 * (a + b)
        nOut = m - v.mean(0); nOut /= np.linalg.norm(nOut)
        ax.text(*(m + 0.32 * nOut), f"edge {k}", ha="center", va="center", fontsize=9, color=GROUND_ORANGE)
    c = v.mean(0)
    ax.plot(*c, "x", color=TEXT_INK, ms=8, mew=2)
    ax.text(c[0] + 0.12, c[1] - 0.3, r"$\bar{\mathbf{r}}$ (centroid)", fontsize=10)
    ax.add_patch(Circle(c + [-0.7, 0.75], 0.14, facecolor="white", edgecolor=TEXT_INK, lw=1.2))
    ax.plot(*(c + [-0.7, 0.75]), "o", color=TEXT_INK, ms=3)
    ax.text(c[0] - 0.48, c[1] + 0.68, r"$\hat n$ out of page", fontsize=10)
    arc = Arc(c, 1.0, 1.0, theta1=200, theta2=340, color=MUTED_INK, lw=1)
    ax.add_patch(arc)
    arrow(ax, c + 0.5 * np.array([np.cos(np.radians(335)), np.sin(np.radians(335))]),
          c + 0.5 * np.array([np.cos(np.radians(345)), np.sin(np.radians(345))]), color=MUTED_INK, lw=1)
    ax.text(c[0] - 0.4, c[1] - 0.95, "CCW order", fontsize=8, color=MUTED_INK)
    ax.text(-0.5, -0.65, r"edge $k$ = (v$_{k+1}$, v$_{k+2}$) is opposite local vertex $k$;"
            r"   $\hat n\propto(\mathbf{v}_1-\mathbf{v}_0)\times(\mathbf{v}_2-\mathbf{v}_0)$",
            fontsize=9, color=MUTED_INK)
    save(fig, "DiscretisationTriangle")


def drawMesh2d(ax, mesh, faceColor="white", lw=0.8):
    for t in mesh.tris:
        ax.add_patch(Polygon(mesh.nodes[t][:, :2], facecolor=faceColor, edgecolor=EDGE_INK, lw=lw))


def meshGenerators():
    """rectGrid cell split + node numbering, and icoSphere subdivision levels."""
    fig = plt.figure(figsize=(12, 3.8))
    ax = fig.add_subplot(1, 4, 1)
    grid = rectGrid([0, 0, 0], [3, 0, 0], [0, 2, 0], 3, 2)
    drawMesh2d(ax, grid, PLUS_FILL)
    for i, p in enumerate(grid.nodes):
        ax.text(p[0] - 0.08, p[1] + 0.08, str(i), fontsize=8, color=MUTED_INK, ha="right")
    for t, tri in enumerate(grid.tris):
        c = grid.centroids[t]
        ax.text(c[0], c[1], f"{t}", fontsize=8, ha="center", va="center", color=PEC_BLUE)
    arrow(ax, (0, -0.35), (3, -0.35), color=GROUND_ORANGE, lw=1.2); ax.text(1.4, -0.65, "U, nu = 3", fontsize=9)
    arrow(ax, (-0.45, 0), (-0.45, 2), color=GROUND_ORANGE, lw=1.2)
    ax.text(-0.6, 1.0, "V, nv = 2", fontsize=9, rotation=90, ha="right", va="center")
    blankAxes(ax, (-0.9, 3.2), (-0.8, 2.3))
    ax.set_title("rectGrid(origin, U, V, 3, 2)", fontsize=9)
    for s in range(3):
        ax3 = fig.add_subplot(1, 4, s + 2, projection="3d")
        sph = icoSphere(1.0, s)
        light = np.clip(sph.normals @ np.array([0.4, -0.5, 0.75]), 0, 1)
        colors = [matplotlib.colors.to_rgba(LENS_YELLOW, 0.35 + 0.65 * l) for l in light]
        ax3.add_collection3d(Poly3DCollection(sph.nodes[sph.tris], facecolors=colors, edgecolor=EDGE_INK, lw=0.4))
        ax3.set_xlim(-1, 1); ax3.set_ylim(-1, 1); ax3.set_zlim(-1, 1)
        ax3.set_box_aspect((1, 1, 1)); ax3.axis("off"); ax3.view_init(20, -60)
        ax3.set_title(f"icoSphere(r, {s}): T = {len(sph.tris)}", fontsize=9, y=0.95)
    fig.subplots_adjust(wspace=0.0)
    save(fig, "DiscretisationMeshGenerators")


def sharedEdge(mesh, basis, n):
    return np.intersect1d(mesh.tris[basis.triPlus[n]], mesh.tris[basis.triMinus[n]])


def rwgField(ax, mesh, basis, n, color=PEC_BLUE, density=6):
    """Quiver of f_n sampled on a barycentric lattice in T+ and T-, using the code's formula."""
    for tri, vert, sign in ((basis.triPlus[n], basis.vertPlus[n], 1.0), (basis.triMinus[n], basis.vertMinus[n], -1.0)):
        v = mesh.nodes[mesh.tris[tri]]
        pts = [(i / density, j / density) for i in range(1, density) for j in range(1, density) if i + j < density]
        pts = np.array([v[0] + a * (v[1] - v[0]) + b * (v[2] - v[0]) for a, b in pts])
        f = sign * basis.length[n] / (2 * mesh.areas[tri]) * (pts - v[vert])
        ax.quiver(pts[:, 0], pts[:, 1], f[:, 0], f[:, 1], color=color, angles="xy", scale_units="xy",
                  scale=3.0, width=0.006, headwidth=3.5)


def rwgBasisFigure():
    """(a) the RWG vector field on T+/T-; (b) its surface divergence (charge)."""
    nodes = np.array([[0.0, 0.0, 0], [2.0, -0.2, 0], [1.1, 1.8, 0], [-1.6, 1.3, 0]])
    mesh = Mesh(nodes, np.array([[0, 1, 2], [0, 2, 3]]))
    basis = RwgBasis(mesh)
    n = 0
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, title in zip(axes, [r"(a) $\mathbf{f}_n(\mathbf{r})$: current flows $T^+\to T^-$ across the edge",
                                r"(b) $\nabla_s\cdot\mathbf{f}_n$: constant charge on each triangle"]):
        blankAxes(ax, (-2.2, 2.6), (-0.8, 2.3))
        ax.set_title(title, fontsize=10)
    tp, tm = basis.triPlus[n], basis.triMinus[n]
    vp = mesh.nodes[mesh.tris[tp][basis.vertPlus[n]]]
    vm = mesh.nodes[mesh.tris[tm][basis.vertMinus[n]]]
    e = mesh.nodes[sharedEdge(mesh, basis, n)]

    ax = axes[0]
    ax.add_patch(Polygon(mesh.nodes[mesh.tris[tp]][:, :2], facecolor=PLUS_FILL, edgecolor=EDGE_INK, lw=1))
    ax.add_patch(Polygon(mesh.nodes[mesh.tris[tm]][:, :2], facecolor=MINUS_FILL, edgecolor=EDGE_INK, lw=1))
    ax.plot(e[:, 0], e[:, 1], color=GAP_RED, lw=3)
    rwgField(ax, mesh, basis, n)
    ax.plot(*vp[:2], "o", color=PEC_BLUE, ms=7); ax.text(vp[0] + 0.08, vp[1] - 0.25, r"$\mathbf{v}^+$", fontsize=13)
    ax.plot(*vm[:2], "o", color=GROUND_ORANGE, ms=7); ax.text(vm[0] - 0.45, vm[1] + 0.05, r"$\mathbf{v}^-$", fontsize=13)
    cP, cM = mesh.centroids[tp], mesh.centroids[tm]
    ax.text(cP[0] + 0.35, cP[1] - 0.5, r"$T^+,\ A^+$", fontsize=12)
    ax.text(cM[0] - 0.55, cM[1] + 0.35, r"$T^-,\ A^-$", fontsize=12)
    mid = e.mean(0)
    ax.text(mid[0] - 0.75, mid[1] - 0.55, r"edge $l$", fontsize=11, color=GAP_RED)
    ax.text(-2.1, -0.65, r"$\mathbf{f}=\frac{l}{2A^+}(\mathbf{r}-\mathbf{v}^+)$ in $T^+$,"
            r"   $\mathbf{f}=\frac{l}{2A^-}(\mathbf{v}^--\mathbf{r})$ in $T^-$", fontsize=10)

    ax = axes[1]
    ax.add_patch(Polygon(mesh.nodes[mesh.tris[tp]][:, :2], facecolor=PEC_BLUE, alpha=0.55, edgecolor=EDGE_INK))
    ax.add_patch(Polygon(mesh.nodes[mesh.tris[tm]][:, :2], facecolor=GROUND_ORANGE, alpha=0.55, edgecolor=EDGE_INK))
    ax.plot(e[:, 0], e[:, 1], color=GAP_RED, lw=3)
    ax.text(cP[0], cP[1], r"$+\frac{l}{A^+}$", fontsize=15, ha="center", va="center")
    ax.text(cM[0], cM[1], r"$-\frac{l}{A^-}$", fontsize=15, ha="center", va="center")
    ax.text(-2.1, -0.65, r"$\rho_s=-\nabla_s\cdot\mathbf{J}/j\omega$;  net charge $l-l=0$;"
            r"  normal component 0 on the 4 outer edges", fontsize=10)
    fig.subplots_adjust(wspace=0.05)
    save(fig, "DiscretisationRwg")


def basisOnMesh():
    """Which edges carry a basis function: interior edges yes, boundary edges no."""
    grid = rectGrid([0, 0, 0], [3, 0, 0], [0, 2, 0], 3, 2)
    basis = RwgBasis(grid)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    drawMesh2d(ax, grid, "white", lw=0.6)
    boundary = []
    edgeCount = {}
    for tri in grid.tris:
        for k in range(3):
            a, b = tri[(k + 1) % 3], tri[(k + 2) % 3]
            edgeCount[(min(a, b), max(a, b))] = edgeCount.get((min(a, b), max(a, b)), 0) + 1
    for (a, b), cnt in edgeCount.items():
        if cnt == 1:
            p = grid.nodes[[a, b]]
            ax.plot(p[:, 0], p[:, 1], color=MUTED_INK, lw=3, solid_capstyle="round")
    for n in range(basis.count):
        p = grid.nodes[sharedEdge(grid, basis, n)]
        ax.plot(p[:, 0], p[:, 1], color=PEC_BLUE, lw=2.2)
        m = p.mean(0)
        ax.text(m[0], m[1], str(n), fontsize=8, ha="center", va="center", color="white",
                bbox=dict(boxstyle="circle,pad=0.18", facecolor=PEC_BLUE, edgecolor="none"))
    blankAxes(ax, (-0.2, 3.2), (-0.55, 2.2))
    ax.set_title(f"{basis.count} interior edges → {basis.count} RWG functions; boundary edges (grey) → none",
                 fontsize=9)
    ax.text(0, -0.4, "zero normal current at a free edge of an open PEC sheet", fontsize=8, color=MUTED_INK)

    # right: one basis function overlaid on the grid, plus perTri listing for one triangle
    ax = axes[1]
    drawMesh2d(ax, grid, "white", lw=0.6)
    n = 5
    ax.add_patch(Polygon(grid.nodes[grid.tris[basis.triPlus[n]]][:, :2], facecolor=PLUS_FILL, edgecolor=EDGE_INK))
    ax.add_patch(Polygon(grid.nodes[grid.tris[basis.triMinus[n]]][:, :2], facecolor=MINUS_FILL, edgecolor=EDGE_INK))
    rwgField(ax, grid, basis, n, density=5)
    p = grid.nodes[sharedEdge(grid, basis, n)]
    ax.plot(p[:, 0], p[:, 1], color=GAP_RED, lw=3)
    t = basis.triPlus[n]
    entries = ", ".join(f"({m}, {a}, {'+' if s > 0 else '−'})" for m, a, s in basis.perTri[t])
    blankAxes(ax, (-0.2, 3.2), (-0.55, 2.2))
    ax.set_title(f"support of f$_{{{n}}}$: T$^+$ = {basis.triPlus[n]}, T$^-$ = {basis.triMinus[n]}", fontsize=9)
    ax.text(0, -0.4, f"perTri[{t}] = [{entries}]   (basis, local vertex, sign)", fontsize=8, color=MUTED_INK)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "DiscretisationBasisOnMesh")


def junctionFigure():
    """Probe strip meeting a plate: an edge with three owners gets two basis functions."""
    plate = rectGrid([-1, -0.5, 0], [2, 0, 0], [0, 1, 0], 2, 1)
    probe = rectGrid([0, -0.5, 0], [0, 0, 1], [0, 1, 0], 1, 1)
    mesh, owner = mergeMeshes([plate, probe])
    basis = RwgBasis(mesh)
    junction = [n for n in range(basis.count)
                if np.allclose(mesh.nodes[sharedEdge(mesh, basis, n)][:, [0, 2]], 0)]
    fig = plt.figure(figsize=(10, 4.2))
    for idx, n in enumerate(junction[:2]):
        ax = fig.add_subplot(1, 2, idx + 1, projection="3d")
        for t in range(len(mesh.tris)):
            col = PROBE_GREEN if owner[t] == 1 else GROUND_ORANGE
            alpha = 0.18
            if t == basis.triPlus[n]:
                col, alpha = PEC_BLUE, 0.55
            elif t == basis.triMinus[n]:
                col, alpha = GROUND_ORANGE if owner[t] == 0 else PROBE_GREEN, 0.75
            ax.add_collection3d(Poly3DCollection([mesh.nodes[mesh.tris[t]]], facecolor=col, alpha=alpha,
                                                 edgecolor=EDGE_INK, lw=0.6))
        e = mesh.nodes[sharedEdge(mesh, basis, n)]
        ax.plot(e[:, 0], e[:, 1], e[:, 2], color=GAP_RED, lw=3.5)
        cP, cM = mesh.centroids[basis.triPlus[n]], mesh.centroids[basis.triMinus[n]]
        mid = e.mean(0)
        for a, b in ((cP, mid), (mid, cM)):
            ax.quiver(*a, *(b - a), color=TEXT_INK, lw=1.8, arrow_length_ratio=0.25)
        ax.text(*(cP + [0, 0, 0.12]), r"$T_0=T^+$", fontsize=10)
        ax.text(*(cM + [0, 0, 0.12]), r"$T^-$", fontsize=10)
        ax.set_xlim(-1, 1); ax.set_ylim(-0.6, 0.6); ax.set_zlim(0, 1)
        ax.set_box_aspect((2, 1.2, 1)); ax.view_init(22, -62); ax.axis("off")
        ax.set_title(f"basis {n}: $T_0\\to T_{idx + 1}$", fontsize=10)
    fig.text(0.5, 0.02, "junction edge (red) has 3 owners: plate left, plate right (orange), probe (green). "
             "Two functions share $T_0$, so current entering from $T_0$ can split.",
             ha="center", fontsize=9, color=MUTED_INK)
    save(fig, "DiscretisationJunction")


def assemblyFigure():
    """Triangle-pair integrals scattered into the basis-function matrix."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    blankAxes(ax, (-0.3, 10.2), (-0.6, 4.2))
    # two triangles p, q with their 3 local vertices / basis functions each
    tp = np.array([[0.2, 1.0], [1.8, 0.8], [1.0, 2.6]])
    tq = np.array([[3.0, 1.4], [4.4, 1.0], [3.9, 3.0]])
    ax.add_patch(Polygon(tp, facecolor=PLUS_FILL, edgecolor=PEC_BLUE, lw=1.5))
    ax.add_patch(Polygon(tq, facecolor=MINUS_FILL, edgecolor=GROUND_ORANGE, lw=1.5))
    ax.text(*tp.mean(0), r"$T_p$", ha="center", va="center", fontsize=13)
    ax.text(*tq.mean(0), r"$T_q$", ha="center", va="center", fontsize=13)
    for k, v in enumerate(tp):
        ax.text(v[0] - 0.1, v[1] - 0.25, f"a={k}", fontsize=8, color=PEC_BLUE, ha="center")
    for k, v in enumerate(tq):
        ax.text(v[0] + 0.1, v[1] - 0.25, f"b={k}", fontsize=8, color=GROUND_ORANGE, ha="center")
    ax.annotate("", tq.mean(0) - [0.5, 0], tp.mean(0) + [0.4, 0],
                arrowprops=dict(arrowstyle="<->", color=MUTED_INK, lw=1, ls="--"))
    ax.text(0.2, 3.5, r"one double integral per pair $(p,q)$:", fontsize=10)
    ax.text(0.2, 3.05, r"$V^{\rm loc}_{pq,ab}$ (3×3),  $S^{\rm loc}_{pq}$,  $K^{\rm loc}_{pq,ab}$ (3×3)", fontsize=10)
    ax.text(0.2, 0.1, "perTri[p] = up to 3 (m, a, σ)\nperTri[q] = up to 3 (n, b, σ)", fontsize=9, color=MUTED_INK)
    arrow(ax, (4.9, 2.0), (6.0, 2.0), color=TEXT_INK, lw=2, scale=18)
    ax.text(5.45, 2.2, "scatter", ha="center", fontsize=9)
    # matrix
    x0, y0, size, nCells = 6.4, 0.2, 3.6, 9
    cell = size / nCells
    ax.add_patch(Rectangle((x0, y0), size, size, facecolor="white", edgecolor=EDGE_INK))
    rows, cols = [1, 4, 7], [2, 5, 6]
    for r in rows:
        for c in cols:
            ax.add_patch(Rectangle((x0 + c * cell, y0 + size - (r + 1) * cell), cell, cell,
                                   facecolor=PEC_BLUE, alpha=0.7, edgecolor="none"))
    for r in rows:
        ax.text(x0 - 0.1, y0 + size - (r + 0.5) * cell, f"m{rows.index(r)}", fontsize=8, ha="right",
                va="center", color=PEC_BLUE)
    for c in cols:
        ax.text(x0 + (c + 0.5) * cell, y0 + size + 0.1, f"n{cols.index(c)}", fontsize=8, ha="center",
                color=GROUND_ORANGE)
    ax.text(x0 + size / 2, -0.4, r"$Z_{mn}\ {+}{=}\ \frac{\sigma_m\sigma_n l_m l_n}{A_pA_q}"
            r"\left[\frac{j\omega\mu}{4}V^{\rm loc}_{pq,ab}-\frac{j}{\omega\varepsilon}S^{\rm loc}_{pq}\right]$",
            ha="center", fontsize=10)
    save(fig, "DiscretisationAssembly")


# ---------------------------------------------------------------- Numerics figures

def quadratureFigure():
    """Radon 7-point rule on the reference triangle and its image on a physical triangle."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ref = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    phys = np.array([[0.3, 0.1], [2.2, 0.5], [0.9, 1.9]])
    for ax, verts, title in ((axes[0], ref, "reference triangle, barycentric $(\\lambda_0,\\lambda_1,\\lambda_2)$"),
                             (axes[1], phys, "physical triangle: $\\mathbf{r}_q=\\sum_i\\lambda_i\\mathbf{v}_i$, weight $w_qA$")):
        ax.add_patch(Polygon(verts, facecolor=PLUS_FILL, edgecolor=PEC_BLUE, lw=1.5))
        pts = TRI_BARY @ verts
        groups = [(slice(0, 1), TEXT_INK, "centroid, $w=0.225$"),
                  (slice(1, 4), PEC_BLUE, "$(a_2,a_2,b_2)$, $w\\approx0.1259$"),
                  (slice(4, 7), GROUND_ORANGE, "$(a_3,a_3,b_3)$, $w\\approx0.1324$")]
        for sl, col, lbl in groups:
            ax.scatter(pts[sl, 0], pts[sl, 1], s=TRI_WEIGHTS[sl] * 900, color=col, edgecolor="white",
                       linewidth=1.5, zorder=3, label=lbl)
        for k, v in enumerate(verts):
            ax.text(v[0] + (-0.06 if k != 1 else 0.04), v[1] - 0.09, f"$\\mathbf{{v}}_{k}$", fontsize=11,
                    ha="right" if k != 1 else "left")
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=10)
        pad = 0.15 * np.ptp(verts, axis=0).max()
        ax.set_xlim(verts[:, 0].min() - pad, verts[:, 0].max() + pad)
        ax.set_ylim(verts[:, 1].min() - pad, verts[:, 1].max() + pad)
    axes[0].legend(loc="upper right", frameon=False, fontsize=9, bbox_to_anchor=(1.25, 1.0))
    fig.text(0.5, 0.0, "marker area ∝ weight; exact for polynomials of degree ≤ 5", ha="center", fontsize=9,
             color=MUTED_INK)
    save(fig, "NumericsQuadrature")


def kernelSplitFigure():
    """G = 1/(4 pi R) + smooth remainder, plotted against kR."""
    kr = np.linspace(1e-3, 3 * np.pi, 600)
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    smooth = (np.exp(-1j * kr) - 1) / kr      # 4 pi R G / R scaled: values in units of k/(4 pi)
    ax.plot(kr, 1 / kr, color=GAP_RED, lw=2, label="singular part $1/(4\\pi R)$  (analytic)")
    ax.plot(kr, smooth.real, color=PEC_BLUE, lw=2, label="smooth part, real")
    ax.plot(kr, smooth.imag, color=GROUND_ORANGE, lw=2, ls="--", label="smooth part, imaginary")
    ax.plot([0], [-1], "o", color=GROUND_ORANGE, ms=7, zorder=4)
    ax.annotate("finite at $R=0$: $-jk/4\\pi$", (0, -1), (1.2, -1.45), fontsize=9,
                arrowprops=dict(arrowstyle="-", color=MUTED_INK, lw=0.8))
    ax.axhline(0, color="#cccccc", lw=0.8, zorder=0)
    ax.set_ylim(-1.7, 3.2); ax.set_xlim(0, 3 * np.pi)
    ax.set_xlabel("$kR$", color=MUTED_INK); ax.set_ylabel("value × $4\\pi/k$", color=MUTED_INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED_INK)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("$G=\\dfrac{e^{-jkR}}{4\\pi R}=\\dfrac{1}{4\\pi R}+\\dfrac{e^{-jkR}-1}{4\\pi R}$", fontsize=11)
    save(fig, "NumericsKernelSplit")


def edgeGeometryFigure():
    """Quantities used per edge in the analytic I1 / Ivec formulas."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    tri = np.array([[0.0, 0.0], [4.0, 0.0], [1.3, 3.0]])
    ax.add_patch(Polygon(tri, facecolor=PLUS_FILL, edgecolor=PEC_BLUE, lw=1.5))
    a, b = tri[0], tri[1]
    ax.plot(*zip(a, b), color=GAP_RED, lw=3)
    ax.plot([-1.4, 5.2], [0, 0], color=GAP_RED, lw=0.8, ls=":")
    rp = np.array([1.9, 1.1])
    ax.plot(*rp, "o", color=TEXT_INK, ms=6); ax.text(rp[0] + 0.1, rp[1] + 0.12, r"$\mathbf{r}_p$", fontsize=13)
    foot = np.array([rp[0], 0.0])
    ax.plot(*zip(rp, foot), color=PROBE_GREEN, lw=2)
    ax.text(rp[0] + 0.08, 0.5, r"$P_0$", fontsize=12, color="#00805f")
    ax.annotate("", (a[0], -0.35), (foot[0], -0.35), arrowprops=dict(arrowstyle="<->", color=MUTED_INK))
    ax.text((a[0] + foot[0]) / 2, -0.7, r"$-l^-$", ha="center", fontsize=11)
    ax.annotate("", (foot[0], -0.35), (b[0], -0.35), arrowprops=dict(arrowstyle="<->", color=MUTED_INK))
    ax.text((foot[0] + b[0]) / 2, -0.7, r"$l^+$", ha="center", fontsize=11)
    ax.plot(*zip(rp, a), color=MUTED_INK, lw=1, ls="--"); ax.plot(*zip(rp, b), color=MUTED_INK, lw=1, ls="--")
    ax.text(0.65, 0.75, r"$R^-$", fontsize=11, color=MUTED_INK); ax.text(3.0, 0.75, r"$R^+$", fontsize=11, color=MUTED_INK)
    ax.text(a[0] - 0.35, a[1] + 0.05, r"$\mathbf{a}$", fontsize=13); ax.text(b[0] + 0.1, b[1] + 0.05, r"$\mathbf{b}$", fontsize=13)
    arrow(ax, (3.0, 0.0), (3.7, 0.0), color=TEXT_INK, lw=1.4); ax.text(3.35, 0.12, r"$\hat t$", fontsize=12)
    arrow(ax, (3.3, 0.0), (3.3, -0.6), color=TEXT_INK, lw=1.4); ax.text(3.4, -0.55, r"$\hat u$", fontsize=12)
    ax.text(-1.3, 2.75, "top view (triangle plane)", fontsize=10)
    ax.text(-1.3, 2.4, "one edge shown; the sum runs over all three", fontsize=8, color=MUTED_INK)
    ax.text(-1.3, -1.25, r"trap: $\mathbf{r}_p$ on the dotted extension with $l^\pm<0$ makes $R+l\to0$;"
            r" use $R-l=R_0^2/(R+l)$", fontsize=9, color=MUTED_INK)
    blankAxes(ax, (-1.4, 5.3), (-1.4, 3.2))

    ax = axes[1]
    ax.plot([-0.2, 3.6], [0, 0], color=PEC_BLUE, lw=4, solid_capstyle="butt")
    ax.text(3.0, -0.35, "triangle (edge-on)", fontsize=9, color=PEC_BLUE, ha="center")
    r = np.array([1.4, 1.6])
    ax.plot(*r, "o", color=GROUND_ORANGE, ms=7); ax.text(r[0] + 0.12, r[1] + 0.05, r"$\mathbf{r}$", fontsize=13)
    ax.plot(r[0], 0, "o", color=TEXT_INK, ms=6); ax.text(r[0] + 0.1, -0.3, r"$\mathbf{r}_p$", fontsize=12)
    ax.annotate("", (r[0], 0.03), (r[0], r[1] - 0.08), arrowprops=dict(arrowstyle="<->", color=GROUND_ORANGE))
    ax.text(r[0] + 0.1, 0.75, r"$d$", fontsize=13, color=GROUND_ORANGE)
    arrow(ax, (2.6, 0), (2.6, 0.8)); ax.text(2.7, 0.6, r"$\hat n$", fontsize=12)
    ax.plot(0.0, 0.0, "s", color=GAP_RED, ms=7)
    ax.text(-0.1, 0.18, "edge line\n(end-on)", fontsize=8, color=GAP_RED, ha="center")
    ax.plot([r[0], 0.0], [r[1], 0], color=MUTED_INK, lw=1, ls="--")
    ax.text(0.45, 1.0, r"$R_0$", fontsize=12, color=MUTED_INK)
    ax.annotate("", (0.0, -0.55), (r[0], -0.55), arrowprops=dict(arrowstyle="<->", color="#00805f"))
    ax.text(r[0] / 2, -0.5, r"$P_0$", fontsize=11, color="#00805f", ha="center", va="bottom")
    ax.text(2.0, 1.6, r"$R_0^2=P_0^2+d^2$", fontsize=11)
    ax.text(-0.2, 2.25, "side view, looking along the edge", fontsize=10)
    ax.text(-0.2, -0.95, r"$|d|$ term = solid angle; dropped when $|d|<10^{-14}\,l_e$", fontsize=9, color=MUTED_INK)
    blankAxes(ax, (-0.5, 3.8), (-1.1, 2.5))
    save(fig, "NumericsEdgeGeometry")


def subdivideOneOverR(r, verts, maxDepth=7):
    """int 1/R dS' with the adaptive rule of Pmchwt.nearK; returns (value, leaves)."""
    total, leaves, stack = 0.0, [], [(verts[0], verts[1], verts[2], 0)]
    while stack:
        a0, a1, a2, depth = stack.pop()
        cen = (a0 + a1 + a2) / 3
        size = max(np.linalg.norm(a1 - a0), np.linalg.norm(a2 - a1), np.linalg.norm(a0 - a2))
        if size > 0.5 * np.linalg.norm(r - cen) and depth < maxDepth:
            m01, m12, m20 = (a0 + a1) / 2, (a1 + a2) / 2, (a2 + a0) / 2
            stack += [(a0, m01, m20, depth + 1), (m01, a1, m12, depth + 1),
                      (m20, m12, a2, depth + 1), (m01, m12, m20, depth + 1)]
            continue
        area = 0.5 * np.linalg.norm(np.cross(a1 - a0, a2 - a0))
        x = TRI_BARY @ np.array([a0, a1, a2])
        total += np.sum(TRI_WEIGHTS * area / np.linalg.norm(r - x, axis=1))
        leaves.append((np.array([a0, a1, a2]), depth))
    return total, leaves


def singularityAccuracyFigure():
    """Relative error of int 1/R dS' versus distance: 7-point, adaptive subdivision, vs the analytic value."""
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.35, 0.9, 0.0]])
    normal = np.array([0.0, 0.0, 1.0])
    h = np.sqrt(0.5 * 0.9)
    cen = verts.mean(0)
    dist = h * np.logspace(-3, 1, 40)
    cases = {"above centroid": cen[None, :] + dist[:, None] * normal,
             "in plane, beyond edge v0–v1": np.array([0.5, 0.0, 0.0]) - dist[:, None] * np.array([0, 1.0, 0])}
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    styles = {"above centroid": "-", "in plane, beyond edge v0–v1": "--"}
    for name, pts in cases.items():
        exact, _ = analyticPotentials(pts, verts, normal)
        plain = np.array([np.sum(TRI_WEIGHTS * 0.45 / np.linalg.norm(p - TRI_BARY @ verts, axis=1)) for p in pts])
        adaptive = np.array([subdivideOneOverR(p, verts)[0] for p in pts])
        ax.loglog(dist / h, np.abs(plain - exact) / exact, color=GAP_RED, ls=styles[name], lw=2,
                  label=f"7-point rule, {name}")
        ax.loglog(dist / h, np.maximum(np.abs(adaptive - exact) / exact, 1e-16), color=PEC_BLUE, ls=styles[name],
                  lw=2, label=f"adaptive subdivision, {name}")
    ax.axhline(1e-3, color="#bbbbbb", lw=0.8, zorder=0)
    ax.text(12, 1.3e-3, "0.1 %", fontsize=8, color=MUTED_INK, ha="right")
    ax.set_xlabel(r"distance / $h$   ($h=\sqrt{A}$)", color=MUTED_INK)
    ax.set_ylabel(r"relative error of $\int_T dS'/R$", color=MUTED_INK)
    ax.set_title("Error against the analytic integral (singularity extraction uses the analytic value)",
                 fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED_INK, which="both")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    save(fig, "NumericsSingularityAccuracy")


def adaptiveSubdivisionFigure():
    """Leaves produced by the near-K subdivision rule for two observation points."""
    src = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.45, 0.9, 0.0]])
    obsTri = np.array([[0.0, 0.0, 0.0], [0.45, -0.9, 0.0], [1.0, 0.0, 0.0]])
    obsPts = TRI_BARY @ obsTri
    picks = [(obsPts[0], "outer point = centroid of neighbour"), (obsPts[4], "outer point close to shared edge")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("depth", ["#eef4fc", PEC_BLUE])
    for ax, (r, title) in zip(axes, picks):
        _, leaves = subdivideOneOverR(r, src)
        maxD = max(d for _, d in leaves)
        for tri, d in leaves:
            ax.add_patch(Polygon(tri[:, :2], facecolor=cmap(d / 7), edgecolor=EDGE_INK, lw=0.3))
        ax.add_patch(Polygon(obsTri[:, :2], facecolor=MINUS_FILL, edgecolor=EDGE_INK, lw=0.8))
        ax.scatter(obsPts[:, 0], obsPts[:, 1], s=12, color=MUTED_INK, zorder=3)
        ax.plot(r[0], r[1], "o", color=GAP_RED, ms=7, zorder=4)
        ax.text(0.5, 0.55, "source $T_q$", ha="center", fontsize=10)
        ax.text(0.5, -0.6, "observation $T_p$", ha="center", fontsize=10)
        blankAxes(ax, (-0.1, 1.1), (-1.0, 1.0))
        ax.set_title(f"{title}: {len(leaves)} leaves, max depth {maxD}", fontsize=9)
    fig.text(0.5, 0.02, "split while size > 0.5 · distance(r, sub-triangle centroid), depth ≤ 7; "
             "darker = deeper; 7-point rule on every leaf", ha="center", fontsize=9, color=MUTED_INK)
    save(fig, "NumericsAdaptiveSubdivision")


def nearFarFigure():
    """Which source triangles count as 'near' for one observation triangle, EFIE vs PMCHWT rules."""
    plate = rectGrid([0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], 10, 10)
    h = np.sqrt(plate.areas)
    p = int(np.argmin(np.linalg.norm(plate.centroids - [0.47, 0.52, 0], axis=1)))
    dist = np.linalg.norm(plate.centroids - plate.centroids[p], axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.0))
    for ax, factor, title in ((axes[0], 3.0, "EFIE (fillZ): $d<3\\,(h_p+h_q)$"),
                              (axes[1], 1.5, "PMCHWT / coupled: $d<1.5\\,(h_p+h_q)$")):
        near = dist < factor * (h[p] + h)
        for t, tri in enumerate(plate.tris):
            col = GAP_RED if t == p else (PLUS_FILL if near[t] else "white")
            ax.add_patch(Polygon(plate.nodes[tri][:, :2], facecolor=col, edgecolor="#9a9a9a", lw=0.5))
        radius = factor * 2 * h[p]
        ax.add_patch(Circle(plate.centroids[p][:2], radius, fill=False, edgecolor=PEC_BLUE, lw=1.2, ls="--"))
        blankAxes(ax, (-0.02, 1.02), (-0.08, 1.02))
        ax.set_title(f"{title}: {int(near.sum())} of {len(near)} near", fontsize=10)
    fig.text(0.5, 0.04, "red = observation triangle $p$; blue = near (singularity extraction / subdivision); "
             "white = far (plain 7×7 quadrature)", ha="center", fontsize=9, color=MUTED_INK)
    save(fig, "NumericsNearFar")


def conditioningFigure():
    """Measured condition number of the EFIE matrix of a 0.5 x 0.5 lambda plate under refinement."""
    from Bem.Mesh import rectPlate
    from Bem.Efie import fillZ, C0
    ns = [2, 4, 6, 8, 10, 12]
    hs, conds, counts = [], [], []
    for n in ns:
        mesh = rectPlate(0.5, 0.5, n, n)
        basis = RwgBasis(mesh)
        conds.append(np.linalg.cond(fillZ(mesh, basis, C0)))  # lambda = 1 m
        hs.append(0.5 / n); counts.append(basis.count)
    hs, conds = np.array(hs), np.array(conds)
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.loglog(hs, conds, "o-", color=PEC_BLUE, lw=2, ms=8, label="measured cond(Z)")
    ref = conds[-1] * (hs / hs[-1]) ** -2
    ax.loglog(hs, ref, color=MUTED_INK, lw=1.2, ls="--", label="slope $h^{-2}$")
    for hh, c, nn in zip(hs, conds, counts):
        ax.text(hh * 1.06, c * 0.72, f"N={nn}", fontsize=8, color=MUTED_INK)
    ax.invert_xaxis()
    ax.set_xlabel(r"cell size $h$ ($\lambda$)", color=MUTED_INK); ax.set_ylabel("2-norm condition number", color=MUTED_INK)
    ax.set_title(r"EFIE, $0.5\lambda\times0.5\lambda$ PEC plate, refined", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED_INK, which="both")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "NumericsConditioning")


# ---------------------------------------------------------------- Validation figures

DATA_DIR = DOCS_DIR / "Data"
SERIES = [PEC_BLUE, GROUND_ORANGE, PROBE_GREEN]  # fixed categorical order for line charts


def readCsv(name):
    lines = (DATA_DIR / f"{name}.csv").read_text().strip().splitlines()
    header = lines[0].split(",")
    return [dict(zip(header, line.split(","))) for line in lines[1:]]


def styleChart(ax, xlabel, ylabel):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED_INK, which="both")
    ax.grid(color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=MUTED_INK)
    ax.set_ylabel(ylabel, color=MUTED_INK)


def box(ax, xy, w, h, text, face="white", edge=EDGE_INK, fontsize=9, weight="normal", color=TEXT_INK):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=face,
                                edgecolor=edge, lw=1.2))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fontsize, weight=weight,
            color=color)


def validationLadder():
    """Each test adds one ingredient and has a reference independent of the discretisation."""
    steps = [("PEC sphere RCS", "Mie series", "EFIE, RWG, singularity extraction,\nplane wave, far field"),
             ("Strip dipole", "thin-dipole theory", "delta-gap feed, Zin, gain"),
             ("Dielectric sphere RCS", "Mie series", "PMCHWT: K, Y, two media,\nmagnetic far field"),
             ("Patch + lens", "εr = 1 invisible, Prad/Pin = 1,\ncavity model", "coupled cross blocks,\nunknown ordering, junctions")]
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    blankAxes(ax, (-0.2, 10.4), (-0.6, 4.3))
    ax.text(0.0, 4.05, "test", fontsize=10, weight="bold"); ax.text(3.0, 4.05, "reference", fontsize=10, weight="bold")
    ax.text(6.3, 4.05, "new ingredient it checks", fontsize=10, weight="bold")
    for i, (test, ref, new) in enumerate(steps):
        y = 3.0 - i * 0.95
        box(ax, (0.0 + 0.25 * i, y), 2.5, 0.75, f"{i + 1}. {test}", face=PLUS_FILL, edge=PEC_BLUE)
        box(ax, (3.0 + 0.25 * i, y), 2.8, 0.75, ref, face=MEDIUM0_FILL, edge=MUTED_INK, fontsize=8.5)
        box(ax, (6.3 + 0.25 * i, y), 3.3, 0.75, new, face=MEDIUM1_FILL, edge=LENS_YELLOW, fontsize=8.5)
        if i:
            arrow(ax, (0.9 + 0.25 * (i - 1), y + 0.93), (0.9 + 0.25 * i, y + 0.77), color=MUTED_INK, lw=1)
    ax.text(0.0, -0.45, "Each step reuses everything verified above it, so a failure points at the newest ingredient.",
            fontsize=9, color=MUTED_INK)
    save(fig, "ValidationLadder")


# Numbers from the tables in Validation.md §3.1 and §3.3 (produced by PecSphereRcs / DielectricSphereRcs).
SPHERE_EDGES = np.array([120, 480, 1920])
SPHERE_PEC = np.array([3.2367, 3.5387, 3.6130]), 3.6376
SPHERE_DIEL = np.array([0.4596, 0.5168, 0.5311]), 0.5358


def sphereConvergence():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for (vals, mie), col, name in ((SPHERE_PEC, PEC_BLUE, "PEC"), (SPHERE_DIEL, GROUND_ORANGE, "dielectric εr=4")):
        ax.plot(SPHERE_EDGES, vals / mie, "o-", color=col, lw=2, ms=8, label=f"{name} sphere")
    ax.axhline(1.0, color=TEXT_INK, lw=1.2, ls="--")
    ax.text(130, 0.993, "Mie series (exact)", fontsize=9, va="top")
    ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(SPHERE_EDGES); ax.set_xticklabels(SPHERE_EDGES)
    ax.set_ylim(0.84, 1.015)
    styleChart(ax, "RWG edges (icosphere subdivision 1, 2, 3)", r"$\sigma_{\rm BEM}\,/\,\sigma_{\rm Mie}$")
    ax.set_title("Monostatic RCS at $ka=1$, normalised to Mie", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    ax = axes[1]
    h = 1.0 / np.sqrt(SPHERE_EDGES / SPHERE_EDGES[0])  # relative edge length
    for (vals, mie), col, name in ((SPHERE_PEC, PEC_BLUE, "PEC"), (SPHERE_DIEL, GROUND_ORANGE, "dielectric")):
        err = 100 * np.abs(vals - mie) / mie
        ax.loglog(h, err, "o-", color=col, lw=2, ms=8, label=name)
        for hh, e in zip(h, err):
            ax.text(hh * 1.05, e * (1.18 if col == GROUND_ORANGE else 0.72), f"{e:.1f} %", fontsize=8, color=MUTED_INK)
    ax.loglog(h, 11 * h ** 2, color=MUTED_INK, ls="--", lw=1.2, label=r"slope $h^2$")
    ax.invert_xaxis()
    ax.set_xticks(h); ax.set_xticklabels(["1", "1/2", "1/4"])
    ax.minorticks_off(); ax.set_ylim(0.35, 30)
    styleChart(ax, "relative edge length $h$", "error vs Mie (%)")
    ax.set_title("Error falls ≈ 4× per halving of $h$", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.subplots_adjust(wspace=0.28)
    save(fig, "ValidationSphereConvergence")


def mieCurves():
    """Mie backscatter efficiency over ka, with the solver results at ka = 1."""
    sys.path.insert(0, str(DOCS_DIR.parent / "Python" / "Validation"))
    from PecSphereRcs import mieMonostaticPec
    from DielectricSphereRcs import mieMonostatic
    ka = np.linspace(0.1, 3.0, 400)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, curve, (vals, mie), col, title in (
            (axes[0], [mieMonostaticPec(x) for x in ka], SPHERE_PEC, PEC_BLUE, "PEC sphere"),
            (axes[1], [mieMonostatic(x, 2.0) for x in ka], SPHERE_DIEL, GROUND_ORANGE, r"dielectric sphere, $\varepsilon_r=4$")):
        ax.plot(ka, curve, color=col, lw=2, label="Mie series")
        ax.plot([1.0] * 3, vals, "o", color=TEXT_INK, ms=6, mfc="white", mew=1.5, label="BEM, subdivision 1–3")
        ax.axvline(1.0, color="#cccccc", lw=0.8, zorder=0)
        styleChart(ax, "$ka$", r"$\sigma/\pi a^2$")
        ax.set_title(title, fontsize=10)
        ax.legend(frameon=False, fontsize=9)
    fig.subplots_adjust(wspace=0.22)
    save(fig, "ValidationMieCurves")


def dipoleFigure():
    rows = readCsv("DipoleSweep")
    L = np.array([float(r["lengthOverLambda"]) for r in rows])
    re = np.array([float(r["reZin"]) for r in rows]); im = np.array([float(r["imZin"]) for r in rows])
    g = np.array([float(r["gainMaxdBi"]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    ax.plot(L, re, "o-", color=PEC_BLUE, lw=2, ms=5, label=r"Re $Z_{\rm in}$")
    ax.plot(L, im, "s--", color=GROUND_ORANGE, lw=2, ms=5, label=r"Im $Z_{\rm in}$")
    ax.axhline(0, color=TEXT_INK, lw=0.8)
    zero = np.interp(0, im, L)
    ax.axvline(zero, color=MUTED_INK, lw=0.8, ls=":")
    ax.text(zero + 0.003, ax.get_ylim()[1] * 0.85, f"resonance ≈ {zero:.3f} λ\n(Re Z ≈ {np.interp(zero, L, re):.0f} Ω)",
            fontsize=8.5, color=MUTED_INK)
    styleChart(ax, r"strip length $L/\lambda$", r"$Z_{\rm in}$ (Ω)")
    ax.set_title("Strip dipole, 0.02λ wide, 20 segments, centre gap", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax = axes[1]
    ax.plot(L, g, "o-", color=PEC_BLUE, lw=2, ms=5)
    ax.axhline(2.15, color=MUTED_INK, lw=1, ls="--")
    ax.text(L[-1], 2.142, "thin half-wave dipole: 2.15 dBi", fontsize=8.5, color=MUTED_INK, va="top", ha="right")
    styleChart(ax, r"strip length $L/\lambda$", "peak gain (dBi)")
    ax.set_title("Peak gain in the xz-plane", fontsize=10)
    fig.subplots_adjust(wspace=0.25)
    save(fig, "ValidationDipole")


def patchSweepFigure():
    rows = readCsv("PatchSweep")
    f = np.array([float(r["freqMHz"]) for r in rows])
    re = np.array([float(r["reZin"]) for r in rows]); im = np.array([float(r["imZin"]) for r in rows])
    g = np.array([float(r["gainZdBi"]) for r in rows]); ratio = np.array([float(r["pradOverPin"]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    ax.plot(f, re, "o-", color=PEC_BLUE, lw=2, ms=5, label=r"Re $Z_{\rm in}$")
    ax.plot(f, im, "s--", color=GROUND_ORANGE, lw=2, ms=5, label=r"Im $Z_{\rm in}$")
    ax.axhline(0, color=TEXT_INK, lw=0.8)
    ax.axvline(321, color=MUTED_INK, lw=1, ls=":")
    ax.text(322, ax.get_ylim()[1] * 0.9, "cavity model\n321 MHz", fontsize=8.5, color=MUTED_INK)
    styleChart(ax, "frequency (MHz)", r"$Z_{\rm in}$ (Ω)")
    ax.set_title("Air patch, no lens: input impedance", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax = axes[1]
    ax.plot(f, g, "o-", color=PEC_BLUE, lw=2, ms=5)
    styleChart(ax, "frequency (MHz)", "gain toward +z (dBi)")
    ax.set_title(f"Broadside gain (Prad/Pin ≥ {ratio.min():.4f} at every frequency)", fontsize=10)
    fig.subplots_adjust(wspace=0.25)
    save(fig, "ValidationPatchSweep")


def patternFigure():
    rows = readCsv("PatchPatterns")
    cases = list(dict.fromkeys(r["case"] for r in rows))
    labels = {"patch alone": "patch alone", "lens epsR=1": "lens, εr = 1", "lens epsR=2.5": "lens, εr = 2.5"}
    styles = ["-", (0, (5, 3)), "-"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True)
    for ax, plane, title in ((axes[0], "E", "E-plane (xz)"), (axes[1], "H", "H-plane (yz)")):
        for col, ls, case in zip(SERIES, styles, cases):
            sel = [r for r in rows if r["case"] == case and r["plane"] == plane]
            th = np.array([float(r["thetaDeg"]) for r in sel]); gd = np.array([float(r["gaindBi"]) for r in sel])
            ax.plot(th, gd, color=col, ls=ls, lw=2, label=labels[case])
        ax.set_xlim(-180, 180); ax.set_ylim(-25, 13); ax.set_xticks(range(-180, 181, 60))
        styleChart(ax, r"$\theta$ from +z (deg)", "gain (dBi)" if plane == "E" else "")
        ax.set_title(f"{title}, 318 MHz", fontsize=10)
    axes[0].legend(frameon=False, fontsize=9, loc="lower center")
    fig.text(0.5, -0.07, "εr = 1 lens (dashed) lies on top of the patch-alone curve, as it must; "
             "the εr = 2.5 lens narrows the beam and raises broadside gain.", ha="center", fontsize=9, color=MUTED_INK)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "ValidationPatterns")


def bugStagesFigure():
    """Stage-by-stage comparison localises a bug."""
    fig, ax = plt.subplots(figsize=(10.5, 3.0))
    blankAxes(ax, (-0.2, 10.6), (-0.7, 2.4))
    stages = ["mesh + basis", "matrix A", "solution x", "far field", "RCS"]
    status = ["agree", "agree", "agree", "DIFFER", "4.2 vs 0.46"]
    for i, (st, ok) in enumerate(zip(stages, status)):
        x = i * 2.1
        bad = i >= 3
        box(ax, (x, 1.0), 1.7, 0.8, st, face=MINUS_FILL if bad else PLUS_FILL, edge=GAP_RED if bad else PEC_BLUE)
        ax.text(x + 0.85, 0.7, ("✗ " if bad else "✓ ") + ok, ha="center", fontsize=9,
                color=GAP_RED if bad else "#00805f")
        if i:
            arrow(ax, (x - 0.38, 1.4), (x - 0.02, 1.4), color=MUTED_INK, lw=1.2)
    ax.text(0, 2.1, "Rust vs Python, dielectric sphere (bug 3)", fontsize=10, weight="bold")
    ax.text(0, -0.45, r"First stage that differs: far field  →  magnetic term written $\mathbf{L}\times\hat r$ instead of "
            r"$\hat r\times\mathbf{L}$", fontsize=9.5, color=TEXT_INK)
    save(fig, "ValidationBugStages")


# ---------------------------------------------------------------- CodeMap and Exercises figures

def moduleGraph():
    """Python import graph with the Rust counterpart of each module."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    blankAxes(ax, (-0.3, 11.2), (-0.9, 4.4))
    pos = {"Quadrature": (0.0, 2.6), "Assembly": (2.3, 2.6), "Efie": (4.6, 2.6), "Pmchwt": (6.9, 2.6),
           "Coupled": (9.2, 2.6), "FarField": (4.6, 0.6), "Mesh": (0.0, 0.6), "Rwg": (2.3, 0.6), "Feed": (9.2, 0.6)}
    rust = {"Quadrature": "Quadrature.rs", "Assembly": "Efie.rs / Pmchwt.rs", "Efie": "Efie.rs", "Pmchwt": "Pmchwt.rs",
            "Coupled": "Coupled.rs", "FarField": "FarField.rs + Coupled.rs", "Mesh": "Mesh.rs", "Rwg": "Rwg.rs",
            "Feed": "Feed.rs"}
    role = {"Quadrature": "7-point rule", "Assembly": "far tables, scatter", "Efie": "Z, analytic 1/R",
            "Pmchwt": "K, Y, near-K", "Coupled": "PEC + lens", "FarField": "E_far, gain, P_rad",
            "Mesh": "triangles", "Rwg": "basis per edge", "Feed": "delta gap, Zin"}
    w, h = 1.9, 0.95
    for name, (x, y) in pos.items():
        geom = name in ("Mesh", "Rwg")
        box(ax, (x, y), w, h, "", face=MEDIUM1_FILL if geom else PLUS_FILL, edge=LENS_YELLOW if geom else PEC_BLUE)
        ax.text(x + w / 2, y + 0.65, f"{name}.py", ha="center", fontsize=10, weight="bold")
        ax.text(x + w / 2, y + 0.38, role[name], ha="center", fontsize=8, color=TEXT_INK)
        ax.text(x + w / 2, y + 0.12, rust[name], ha="center", fontsize=7.5, color=GROUND_ORANGE)
    for a, b in (("Quadrature", "Assembly"), ("Assembly", "Efie"), ("Efie", "Pmchwt"), ("Pmchwt", "Coupled")):
        arrow(ax, (pos[a][0] + w + 0.02, pos[a][1] + h / 2), (pos[b][0] - 0.02, pos[b][1] + h / 2), lw=1.4)
    arrow(ax, (pos["Efie"][0] + w / 2, pos["Efie"][1] - 0.02), (pos["FarField"][0] + w / 2, pos["FarField"][1] + h + 0.02),
          lw=1.4)
    ax.text(0.0, 3.95, "arrow = \"is imported by\";  no cycles", fontsize=9, color=MUTED_INK)
    ax.text(0.0, -0.45, "yellow: geometry objects passed to every solver function (not imported by the chain)",
            fontsize=8.5, color=MUTED_INK)
    ax.text(0.0, -0.8, "orange text: Rust module holding the same code", fontsize=8.5, color=GROUND_ORANGE)
    ax.text(9.2, 0.2, "standalone", fontsize=8, color=MUTED_INK)
    save(fig, "CodeMapModules")


def dataFlowFigure():
    """The solve pipeline with the function that performs each step."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    blankAxes(ax, (-0.2, 11.2), (-0.4, 4.9))
    steps = [((0.0, 3.7), "geometry", "rectGrid, icoSphere,\ntranslate"),
             ((2.3, 3.7), "Mesh", "mergeMeshes\n(weld nodes)"),
             ((4.6, 3.7), "RwgBasis", "edge → (T+, T−)"),
             ((6.9, 3.7), "local tables", "farLocals +\npairLocal / nearK"),
             ((9.2, 3.7), "matrix A", "assemble,\nfillZ / fillPmchwt /\nfillCoupled"),
             ((9.2, 1.9), "solve", "np.linalg.solve\n(dense LU)"),
             ((6.9, 1.9), "excitation", "planeWaveRhs /\ndelta gap"),
             ((0.0, 0.2), "Zin, P_in", "inputImpedance"),
             ((3.0, 0.2), "far field", "farFieldGrid → RCS, gain"),
             ((6.3, 0.2), "P_rad", "radiatedPower\ncheck P_rad / P_in ≈ 1")]
    w, h = 1.9, 1.05
    for (x, y), title, fn in steps:
        hw = 2.6 if title in ("far field", "P_rad") else w
        box(ax, (x, y), hw, h, "", face=PLUS_FILL if y > 3 else (MEDIUM1_FILL if y > 1 else MEDIUM0_FILL),
            edge=PEC_BLUE if y > 3 else (LENS_YELLOW if y > 1 else MUTED_INK))
        ax.text(x + hw / 2, y + h - 0.27, title, ha="center", fontsize=10, weight="bold")
        ax.text(x + hw / 2, y + 0.38, fn, ha="center", va="center", fontsize=7.8, color=MUTED_INK, family="monospace")
    for a, b in (((1.92, 4.22), (2.28, 4.22)), ((4.22, 4.22), (4.58, 4.22)), ((6.52, 4.22), (6.88, 4.22)),
                 ((8.82, 4.22), (9.18, 4.22)), ((10.15, 3.68), (10.15, 2.97)), ((8.82, 2.42), (9.18, 2.42))):
        arrow(ax, a, b, lw=1.4)
    for xEnd in (0.95, 4.3, 7.6):
        arrow(ax, (10.15, 1.88), (xEnd, 1.27), color=MUTED_INK, lw=1.2)
    ax.text(10.25, 1.55, "solution x", fontsize=9, color=MUTED_INK)
    save(fig, "CodeMapDataFlow")


def exercisesRoadmap():
    stages = [("0", "Physics\nwarm-up", "derivations"), ("1", "Mesh +\nRWG", "N = 357 / 477"),
              ("2", "Singular\nintegrals", "I₁ = 2.2810a"), ("3", "Operators\n(derive)", "Z, Y, K signs"),
              ("4", "EFIE +\nMie test", "PEC sphere RCS"), ("5", "Feed, Zin,\ngain", "strip dipole"),
              ("6", "PMCHWT", "dielectric sphere"), ("7", "Patch +\nlens", "P_rad/P_in = 1"),
              ("8", "Speed-up", "vectorise"), ("9", "Rust port", "same digits")]
    fig, ax = plt.subplots(figsize=(11.5, 3.6))
    blankAxes(ax, (-0.2, 11.7), (-1.1, 2.9))
    w = 1.08
    for i, (num, name, check) in enumerate(stages):
        x = i * 1.16
        theory = num in ("0", "3")
        box(ax, (x, 1.0), w, 1.25, "", face=MEDIUM0_FILL if theory else PLUS_FILL, edge=MUTED_INK if theory else PEC_BLUE)
        ax.text(x + w / 2, 2.0, f"Stage {num}", ha="center", fontsize=8, color=MUTED_INK)
        ax.text(x + w / 2, 1.5, name, ha="center", va="center", fontsize=7.6, weight="bold")
        yCheck = 0.55 if i % 2 == 0 else 0.05
        ax.plot([x + w / 2, x + w / 2], [1.0, yCheck + 0.05], color=PROBE_GREEN, lw=1.2)
        ax.plot(x + w / 2, yCheck, "D", color=PROBE_GREEN, ms=6)
        ax.text(x + w / 2, yCheck - 0.15, check, ha="center", va="top", fontsize=7.5, color="#00805f")
        if i:
            arrow(ax, (x - 0.08, 1.62), (x - 0.005, 1.62), color=MUTED_INK, lw=1, scale=8)
    ax.text(0, 2.6, "Work left to right; do not start a stage until its checkpoint (green) reproduces.", fontsize=9.5)
    ax.text(0, -1.0, "grey = pen-and-paper stages; blue = implement + test; §10 lists every golden number",
            fontsize=8.5, color=MUTED_INK)
    save(fig, "ExercisesRoadmap")


def main():
    OUT_DIR.mkdir(exist_ok=True)
    for make in (problemSetup, equivalence, jumpTerm, coupledBlocks, farFieldGeometry, deltaGap,
                 triangleAnatomy, meshGenerators, rwgBasisFigure, basisOnMesh, junctionFigure, assemblyFigure,
                 quadratureFigure, kernelSplitFigure, edgeGeometryFigure, singularityAccuracyFigure,
                 adaptiveSubdivisionFigure, nearFarFigure, conditioningFigure,
                 validationLadder, sphereConvergence, mieCurves, bugStagesFigure, moduleGraph, dataFlowFigure,
                 exercisesRoadmap):
        make()
    # These plot cached solver runs; create the CSVs with ComputeValidationData.py.
    for name, make in (("DipoleSweep", dipoleFigure), ("PatchSweep", patchSweepFigure), ("PatchPatterns", patternFigure)):
        if not (DATA_DIR / f"{name}.csv").exists():
            print(f"skipped {make.__name__}: Data/{name}.csv missing (run ComputeValidationData.py)")
            continue
        make()


if __name__ == "__main__":
    main()
