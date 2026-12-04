"""Air-substrate probe-fed patch over a finite ground plate with a separate dielectric sphere lens.

Checks: (1) lens with eps_r = 1 changes nothing, (2) power balance P_rad / P_in = 1 (lossless),
which exercises the PEC<->dielectric coupling blocks. Units: lambda = 1 m (300 MHz).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from Bem.Mesh import rectGrid, icoSphere, translate, mergeMeshes
from Bem.Rwg import RwgBasis
from Bem.Coupled import fillCoupled
from Bem.FarField import farFieldGrid, radiatedPower

FREQ, H, X0 = 300e6, 0.05, -0.1


def buildMesh(withLens, lensRadius=0.3, lensGap=0.1, subdiv=1):
    patch = rectGrid([-0.2, -0.15, H], [0.4, 0, 0], [0, 0.3, 0], 8, 6)
    ground = rectGrid([-0.25, -0.2, 0], [0.5, 0, 0], [0, 0.4, 0], 10, 8)
    probe = rectGrid([X0, 0.0, 0], [0, 0, H], [0, 0.05, 0], 2, 1)  # 2 cells high -> gap edge at z=H/2
    parts = [patch, ground, probe]
    if withLens:
        parts.append(translate(icoSphere(lensRadius, subdiv), [0, 0, H + lensGap + lensRadius]))
    mesh, owner = mergeMeshes(parts)
    return mesh, owner == 3


def gapEdges(mesh, basis):
    idx, sg = [], []
    for n in range(basis.count):
        tp, tm = basis.triPlus[n], basis.triMinus[n]
        pts = mesh.nodes[np.intersect1d(mesh.tris[tp], mesh.tris[tm])]
        if np.all(np.abs(pts[:, 2] - H / 2) < 1e-9) and np.all(np.abs(pts[:, 0] - X0) < 1e-9):
            idx.append(n)
            sg.append(1.0 if mesh.centroids[tm][2] > mesh.centroids[tp][2] else -1.0)
    return np.array(idx), np.array(sg)


def run(epsR, withLens, freq=FREQ):
    mesh, lensTri = buildMesh(withLens)
    basis = RwgBasis(mesh)
    A, L = fillCoupled(mesh, basis, freq, epsR, lensTri)
    n = basis.count
    gi, gs = gapEdges(mesh, basis)
    rhs = np.zeros(A.shape[0], complex)
    rhs[gi] = gs * basis.length[gi]
    x = np.linalg.solve(A, rhs)
    current = np.sum(gs * x[gi] * basis.length[gi])
    zin = 1.0 / current
    pin = 0.5 * np.real(np.conj(current))
    cj, cm = x[:n], (np.concatenate([x[n:]]) if len(L) else None)
    mFull = None
    if len(L):
        mFull = np.zeros(n, complex); mFull[L] = x[n:]
    prad = radiatedPower(mesh, basis, cj, mFull, freq)
    zdir = np.array([[0, 0, 1.0]])
    gz = 4 * np.pi * np.sum(np.abs(farFieldGrid(mesh, basis, cj, mFull, freq, zdir)) ** 2) / (2 * 376.730313668) / pin
    print(f"f={freq/1e6:.0f}MHz epsR={epsR:<4} lens={withLens!s:<5} tris={len(mesh.tris)} N={n} Zin={zin.real:.2f}{zin.imag:+.2f}j  "
          f"Prad/Pin={prad/pin:.3f}  gain(+z)={10*np.log10(gz):.2f} dBi", flush=True)
    return zin, prad / pin, 10 * np.log10(gz)


if __name__ == "__main__":
    run(1.0, False)
    run(1.0, True)
    run(2.5, True)
