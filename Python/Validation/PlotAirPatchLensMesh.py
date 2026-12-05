"""Usage: python3 PlotAirPatchLensMesh.py [out.png]   (needs matplotlib)

Render the AirPatchLens mesh: isometric, side (x-z) and top (x-y) views, coloured by part."""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from AirPatchLens import buildMesh, gapEdges, H, X0
from Bem.Mesh import mergeMeshes, rectGrid, icoSphere, translate
from Bem.Rwg import RwgBasis

OUT = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parents[1] / "Docs" / "Images" / "AirPatchLensMesh.png")
PART_NAMES = ["Patch (PEC)", "Ground plate (PEC)", "Probe (PEC)", "Lens εr (dielectric)"]
PART_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4, fixed order
EDGE_INK, TEXT_INK, MUTED_INK, GAP_INK = "#3b3b3b", "#1f1f1f", "#6b6b6b", "#d62728"

mesh, lensTri = buildMesh(withLens=True)
# recover the per-triangle owner (0 patch, 1 ground, 2 probe, 3 lens) the same way buildMesh does
patch = rectGrid([-0.2, -0.15, H], [0.4, 0, 0], [0, 0.3, 0], 8, 6)
ground = rectGrid([-0.25, -0.2, 0], [0.5, 0, 0], [0, 0.4, 0], 10, 8)
probe = rectGrid([X0, 0.0, 0], [0, 0, H], [0, 0.05, 0], 2, 1)
lens = translate(icoSphere(0.3, 1), [0, 0, H + 0.1 + 0.3])
_, owner = mergeMeshes([patch, ground, probe, lens])
assert np.array_equal(owner == 3, lensTri)

basis = RwgBasis(mesh)
gi, _ = gapEdges(mesh, basis)
gapSegs = []
for n in gi:
    shared = np.intersect1d(mesh.tris[basis.triPlus[n]], mesh.tris[basis.triMinus[n]])
    gapSegs.append(mesh.nodes[shared])
nLens = int(np.sum(lensTri[basis.triPlus]))
counts = [int(np.sum(owner == k)) for k in range(4)]


def drawParts(ax, alphaLens, withLens=True):
    ax.computed_zorder = False  # paint bottom-up: ground, patch, probe, gap, lens
    for zo, k in enumerate([1, 0, 2] + ([3] if withLens else [])):
        polys = mesh.nodes[mesh.tris[owner == k]]
        pc = Poly3DCollection(polys, facecolor=PART_COLORS[k], edgecolor=EDGE_INK, linewidth=0.4,
                              alpha=alphaLens if k == 3 else 1.0, zorder=zo if k != 3 else 10)
        ax.add_collection3d(pc)
    for s in gapSegs:
        ax.plot(s[:, 0], s[:, 1], s[:, 2], color=GAP_INK, linewidth=3.5, zorder=5)


def style(ax, title, elev, azim, ortho=False, zlim=(-0.02, 0.78), aspect=(0.64, 0.64, 0.80)):
    ax.set_xlim(-0.32, 0.32); ax.set_ylim(-0.32, 0.32); ax.set_zlim(*zlim)
    ax.set_box_aspect(aspect)
    ax.view_init(elev=elev, azim=azim)
    if ortho:
        ax.set_proj_type("ortho")
    ax.set_xlabel("x (λ)", color=MUTED_INK, fontsize=8); ax.set_ylabel("y (λ)", color=MUTED_INK, fontsize=8)
    ax.set_zlabel("z (λ)", color=MUTED_INK, fontsize=8)
    ax.tick_params(colors=MUTED_INK, labelsize=7)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((1, 1, 1, 0)); a.pane.set_edgecolor("#dddddd")
        a._axinfo["grid"]["color"] = "#ececec"
    ax.set_title(title, color=TEXT_INK, fontsize=10, pad=2)


fig = plt.figure(figsize=(15, 12), facecolor="white")
ax1 = fig.add_subplot(2, 2, 1, projection="3d"); drawParts(ax1, 0.22); style(ax1, "Full model (isometric, lens translucent)", 22, -55)
ax2 = fig.add_subplot(2, 2, 2, projection="3d"); drawParts(ax2, 0.0, withLens=False)
style(ax2, "Antenna only, z stretched ×4 (probe + feed visible)", 18, -70, zlim=(0, 0.06), aspect=(0.64, 0.64, 0.24))
ax2.set_zticks([0, H / 2, H]); ax2.set_zticklabels(["0", "H/2", "H=0.05"])
ax3 = fig.add_subplot(2, 2, 3, projection="3d"); drawParts(ax3, 0.25); style(ax3, "Side view (x–z): 0.1 λ air gap between patch and lens", 0, -90, True)
ax3.set_yticks([]); ax3.set_ylabel("")
ax4 = fig.add_subplot(2, 2, 4, projection="3d"); drawParts(ax4, 0.15); style(ax4, "Top view (x–y), lens see-through", 90, -90, True)
ax4.set_zticks([]); ax4.set_zlabel("")

handles = [Patch(facecolor=PART_COLORS[k], edgecolor=EDGE_INK, label=f"{PART_NAMES[k]} — {counts[k]} tris")
           for k in range(4)]
handles.append(Line2D([0], [0], color=GAP_INK, linewidth=3, label=f"Delta-gap feed edge(s) at z=H/2 — {len(gi)}"))
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9, labelcolor=TEXT_INK)
fig.suptitle(f"AirPatchLens mesh  ·  {len(mesh.tris)} triangles  ·  {basis.count} RWG edges (J)  +  {nLens} lens edges (M)"
             f"  ·  λ = 1 m @ 300 MHz", color=TEXT_INK, fontsize=12)
fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.05, wspace=0.02, hspace=0.08)
fig.savefig(OUT, dpi=140)
print("saved", OUT, "| tris", len(mesh.tris), "| N", basis.count, "| M", nLens, "| gap edges", gi.tolist(), "| per part", counts)
