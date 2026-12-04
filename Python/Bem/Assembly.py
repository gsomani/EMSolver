"""Vectorised building blocks shared by the EFIE, PMCHWT and coupled solvers.

Matrix fill is split in two steps so that the heavy numpy work stays simple:
  1. farLocals : local integrals for every triangle pair with plain quadrature (batched numpy).
                 Wrong for near/touching pairs, which the callers overwrite afterwards.
  2. assemble  : scatter the local (triangle-pair) integrals into the RWG basis matrix.
"""
import numpy as np
from .Quadrature import TRI_WEIGHTS, TRI_BARY


def quadArrays(mesh):
    verts = mesh.nodes[mesh.tris]                      # (T,3,3)
    pts = np.einsum('qi,tid->tqd', TRI_BARY, verts)    # (T,7,3)
    rho = pts[:, None, :, :] - verts[:, :, None, :]    # (T,3,7,3): r - v_a
    wts = TRI_WEIGHTS[None, :] * mesh.areas[:, None]   # (T,7)
    return pts, rho, wts


def gradKernel(R, k):
    """gk with grad G = gk * (r - r'): -(1 + jkR) exp(-jkR) / (4 pi R^3)."""
    return -(1 + 1j * k * R) * np.exp(-1j * k * R) / (4 * np.pi * R**3)


def farLocals(mesh, ks, chunk=16, withK=True):
    """Vectorised triangle-pair integrals using plain quadrature (valid for well-separated pairs)."""
    T = len(mesh.tris)
    pts, rho, wts = quadArrays(mesh)
    V = [np.zeros((T, T, 3, 3), complex) for _ in ks]
    S = [np.zeros((T, T), complex) for _ in ks]
    K = [np.zeros((T, T, 3, 3), complex) for _ in ks]
    for c0 in range(0, T, chunk):
        sl = slice(c0, min(c0 + chunk, T))
        Rv = pts[sl, None, :, None, :] - pts[None, :, None, :, :]   # (c,T,7,7,3)
        Rn = np.linalg.norm(Rv, axis=-1)
        Rn[Rn < 1e-14] = 1.0                                         # coincident points: overwritten later
        wpq = wts[sl, None, :, None] * wts[None, :, None, :]
        Gs = [np.exp(-1j * k * Rn) / (4 * np.pi * Rn) * wpq for k in ks]
        Gk = [gradKernel(Rn, k) * wpq for k in ks] if withK else None
        for i in range(len(ks)):
            S[i][sl] = Gs[i].sum(axis=(2, 3))
        for b in range(3):
            cr = np.cross(Rv, rho[None, :, b, None, :, :]) if withK else None  # (c,T,7,7,3)
            for a in range(3):
                dot = np.einsum('cid,qjd->cqij', rho[sl, a], rho[:, b])
                kdot = np.einsum('cid,cqijd->cqij', rho[sl, a], cr) if withK else None
                for i in range(len(ks)):
                    V[i][sl, :, a, b] = (Gs[i] * dot).sum(axis=(2, 3))
                    if withK:
                        K[i][sl, :, a, b] = (Gk[i] * kdot).sum(axis=(2, 3))
    return V, S, K


def assemble(basis, mesh, loc):
    """sum_{sides s,t} sgn_s sgn_t l_m l_n / (A_p A_q) * loc[tri_s, tri_t (, local_s, local_t)]."""
    tri = (basis.triPlus, basis.triMinus)
    lv = (basis.vertPlus, basis.vertMinus)
    sg = (1.0, -1.0)
    out = np.zeros((basis.count, basis.count), complex)
    lenOuter = basis.length[:, None] * basis.length[None, :]
    for s in range(2):
        for t in range(2):
            tm, tn = tri[s][:, None], tri[t][None, :]
            val = loc[tm, tn] if loc.ndim == 2 else loc[tm, tn, lv[s][:, None], lv[t][None, :]]
            area = mesh.areas[tm] * mesh.areas[tn]
            out += sg[s] * sg[t] * lenOuter / area * val
    return out


