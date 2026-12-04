"""PMCHWT formulation for a homogeneous dielectric body (e^{+j w t}).

Unknowns: J = n x H, M = -n x E (n outward) on the body surface, both expanded in RWG.
    [ Z0+Z1    K0+K1 ] [J]   [ <f,E_inc> ]
    [-(K0+K1)  Y0+Y1 ] [M] = [ <f,H_inc> ]
Z_i = j w mu_i <f,A> - j/(w eps_i) <div f, Phi>,  Y_i = same with mu<->eps,
K_i[m,n] = <f_m, PV int grad G_i x f_n dS'>. The identity (1/2) terms cancel between media.
"""
import numpy as np
from .Quadrature import TRI_WEIGHTS, TRI_BARY
from .Efie import pairLocal, C0, MU0, EPS0
from .Assembly import gradKernel, farLocals, assemble


def nearK(mesh, p, q, k, maxDepth=7):
    """K local integral for a near, non-identical pair, by adaptive subdivision of the source triangle."""
    if p == q:
        return np.zeros((3, 3), complex)  # planar triangle: R x f is normal, f_m tangential -> 0
    vp, vq = mesh.triVerts(p), mesh.triVerts(q)
    rp = TRI_BARY @ vp
    wp = TRI_WEIGHTS * mesh.areas[p]
    Kloc = np.zeros((3, 3), complex)
    for i in range(len(rp)):
        r = rp[i]
        vec = np.zeros((3, 3), complex)  # vec[b] = int gk (R x (r'-v_b)) dS'
        stack = [(vq[0], vq[1], vq[2], 0)]
        while stack:
            a0, a1, a2, depth = stack.pop()
            cen = (a0 + a1 + a2) / 3
            size = max(np.linalg.norm(a1 - a0), np.linalg.norm(a2 - a1), np.linalg.norm(a0 - a2))
            if size > 0.5 * np.linalg.norm(r - cen) and depth < maxDepth:  # too close: split in 4
                m01, m12, m20 = (a0 + a1) / 2, (a1 + a2) / 2, (a2 + a0) / 2
                stack += [(a0, m01, m20, depth + 1), (m01, a1, m12, depth + 1),
                          (m20, m12, a2, depth + 1), (m01, m12, m20, depth + 1)]
                continue
            area = 0.5 * np.linalg.norm(np.cross(a1 - a0, a2 - a0))
            x = TRI_BARY @ np.array([a0, a1, a2])                          # (7,3)
            Rv = r - x
            w = TRI_WEIGHTS * area * gradKernel(np.linalg.norm(Rv, axis=1), k)
            vec += np.einsum('j,jbd->bd', w, np.cross(Rv[:, None, :], x[:, None, :] - vq[None, :, :]))
        Kloc += wp[i] * np.einsum('ad,bd->ab', r - vp, vec)
    return Kloc


def isNear(mesh, p, q, factor=1.5):
    h = np.sqrt(mesh.areas)
    return p == q or np.linalg.norm(mesh.centroids[p] - mesh.centroids[q]) < factor * (h[p] + h[q])


def fillPmchwt(mesh, basis, freq, epsR, muR=1.0):
    w = 2 * np.pi * freq
    media = [(MU0, EPS0), (MU0 * muR, EPS0 * epsR)]
    ks = [w * np.sqrt(mu * eps) for mu, eps in media]
    V, S, K = farLocals(mesh, ks)
    T = len(mesh.tris)
    for p in range(T):
        for q in range(T):
            if isNear(mesh, p, q):
                for i, k in enumerate(ks):
                    V[i][p, q], S[i][p, q] = pairLocal(mesh, p, q, k, True)
                    K[i][p, q] = nearK(mesh, p, q, k)
    Z = Y = Kt = 0
    for i, (mu, eps) in enumerate(media):
        aV, aS = assemble(basis, mesh, V[i]), assemble(basis, mesh, S[i])
        Z = Z + 1j * w * mu / 4 * aV - 1j / (w * eps) * aS
        Y = Y + 1j * w * eps / 4 * aV - 1j / (w * mu) * aS
        Kt = Kt + assemble(basis, mesh, K[i]) / 4
    return np.block([[Z, Kt], [-Kt, Y]])
