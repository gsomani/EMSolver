"""Coupled PEC (EFIE) + homogeneous dielectric (PMCHWT) system on one RWG mesh.

Unknowns: J on every edge (PEC currents and dielectric electric currents), then M on dielectric edges.
The PEC and dielectric bodies must not share nodes (no PEC-dielectric junction support).
"""
import numpy as np
from .Efie import pairLocal, C0, MU0, EPS0
from .Pmchwt import nearK, isNear
from .Assembly import farLocals, assemble


def fillCoupled(mesh, basis, freq, epsR, lensTri):
    lensTri = np.asarray(lensTri, bool)
    w = 2 * np.pi * freq
    k0, k1 = w * np.sqrt(MU0 * EPS0), w * np.sqrt(MU0 * EPS0 * epsR)
    V, S, K = farLocals(mesh, [k0, k1])
    T = len(mesh.tris)
    for p in range(T):
        for q in range(T):
            if not isNear(mesh, p, q):
                continue
            bothLens, bothPec = lensTri[p] and lensTri[q], (not lensTri[p]) and (not lensTri[q])
            V[0][p, q], S[0][p, q] = pairLocal(mesh, p, q, k0, True)
            if not bothPec:
                K[0][p, q] = nearK(mesh, p, q, k0)
            if bothLens:
                V[1][p, q], S[1][p, q] = pairLocal(mesh, p, q, k1, True)
                K[1][p, q] = nearK(mesh, p, q, k1)
    n = basis.count
    L = np.where(lensTri[basis.triPlus])[0]
    aV0, aS0, aK0 = assemble(basis, mesh, V[0]), assemble(basis, mesh, S[0]), assemble(basis, mesh, K[0]) / 4
    aV1, aS1, aK1 = assemble(basis, mesh, V[1]), assemble(basis, mesh, S[1]), assemble(basis, mesh, K[1]) / 4
    z0 = 1j * w * MU0 / 4 * aV0 - 1j / (w * EPS0) * aS0
    y0 = 1j * w * EPS0 / 4 * aV0 - 1j / (w * MU0) * aS0
    ix = np.ix_(L, L)
    z1 = 1j * w * MU0 / 4 * aV1[ix] - 1j / (w * EPS0 * epsR) * aS1[ix]
    y1 = 1j * w * EPS0 * epsR / 4 * aV1[ix] - 1j / (w * MU0) * aS1[ix]
    nL = len(L)
    A = np.zeros((n + nL, n + nL), complex)
    A[:n, :n] = z0
    A[np.ix_(L, L)] += z1
    A[:n, n:] = aK0[:, L]
    A[np.ix_(L, n + np.arange(nL))] += aK1[ix]
    A[n:, :n] = -aK0[L, :]
    A[n:, :n][:, L] -= aK1[ix]
    A[n:, n:] = y0[ix] + y1
    return A, L
