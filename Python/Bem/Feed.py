"""Delta-gap voltage feed and input impedance."""
import numpy as np


def findGapEdges(mesh, basis, xGap=0.0, tol=1e-9):
    """Basis edges lying on the line x = xGap and running along y.

    Returns (indices, signs); sign is +1 if the RWG reference current (T+ -> T-)
    points along +x, else -1.
    """
    idx, signs = [], []
    for n in range(basis.count):
        tp, tm = basis.triPlus[n], basis.triMinus[n]
        # shared edge = the two nodes common to both triangles
        shared = np.intersect1d(mesh.tris[tp], mesh.tris[tm])
        pts = mesh.nodes[shared]
        if np.all(np.abs(pts[:, 0] - xGap) < tol) and abs(pts[0, 1] - pts[1, 1]) > tol:
            idx.append(n)
            dx = mesh.centroids[tm][0] - mesh.centroids[tp][0]
            signs.append(1.0 if dx > 0 else -1.0)
    return np.array(idx), np.array(signs)


def deltaGapRhs(basis, gapIdx, gapSigns, voltage=1.0):
    rhs = np.zeros(basis.count, complex)
    rhs[gapIdx] = gapSigns * voltage * basis.length[gapIdx]  # int f.E = V * l (f_normal = 1 on edge)
    return rhs


def inputImpedance(coeffs, basis, gapIdx, gapSigns, voltage=1.0):
    # coefficient x edge length = current (A) crossing the edge
    current = np.sum(gapSigns * coeffs[gapIdx] * basis.length[gapIdx])
    return voltage / current, current
