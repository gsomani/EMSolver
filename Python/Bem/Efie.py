"""PEC EFIE impedance matrix with RWG basis (Galerkin), e^{+j w t} convention.

Z_mn = j w mu <f_m, A[f_n]> - j/(w eps) <div f_m, Phi[div f_n]>,  G = exp(-jkR)/(4 pi R)
Near/touching triangle pairs use singularity extraction: 1/(4 pi R) is integrated
analytically over the source triangle (Wilton et al. 1984), the smooth remainder by quadrature.
"""
import numpy as np
from .Quadrature import TRI_WEIGHTS, triPoints
from .Assembly import farLocals, assemble, quadArrays

C0 = 299792458.0
MU0 = 4e-7 * np.pi
EPS0 = 1.0 / (MU0 * C0**2)
ETA0 = MU0 * C0


def _logRatio(rPlus, lPlus, rMinus, lMinus):
    """ln((R+ + l+)/(R- + l-)); uses the (R - l) form where R + l would cancel (l < 0)."""
    with np.errstate(all='ignore'):
        direct = np.log((rPlus + lPlus) / (rMinus + lMinus))
        flipped = np.log((rMinus - lMinus) / (rPlus - lPlus))
    useDirect = (rPlus + lPlus > 1e-300) & (rMinus + lMinus > 1e-300)
    return np.where(useDirect, direct, np.where((lPlus < 0) & (lMinus < 0), flipped, 0.0))


def analyticPotentials(r, verts, normal):
    """For observation points r (n,3) return (I1 (n,), Ivec (n,3)):
    I1 = int 1/R dS',  Ivec = int (r'-r)/R dS'  over the triangle `verts`."""
    r = np.atleast_2d(r)
    d = (r - verts[0]) @ normal                       # signed height above the triangle plane
    rProj = r - d[:, None] * normal
    i1, ivec = np.zeros(len(r)), np.zeros((len(r), 3))
    for k in range(3):
        a, b = verts[k], verts[(k + 1) % 3]
        edge = b - a
        le = np.linalg.norm(edge)
        t = edge / le
        u = np.cross(t, normal)                       # in-plane outward normal of the edge
        p0 = (a - rProj) @ u                          # signed in-plane distance to the edge line
        lMinus, lPlus = (a - rProj) @ t, (b - rProj) @ t
        rMinus, rPlus = np.linalg.norm(r - a, axis=1), np.linalg.norm(r - b, axis=1)
        r0sq = p0**2 + d**2
        logTerm = _logRatio(rPlus, lPlus, rMinus, lMinus)
        i1 += p0 * logTerm
        ad = np.abs(d)
        angle = np.arctan2(p0 * lPlus, r0sq + ad * rPlus) - np.arctan2(p0 * lMinus, r0sq + ad * rMinus)
        i1 -= np.where(ad > 1e-14 * le, ad * angle, 0.0)
        ivec += u * (0.5 * (r0sq * logTerm + lPlus * rPlus - lMinus * rMinus))[:, None]
    ivec -= d[:, None] * normal * i1[:, None]         # (r'-r).n = -d
    return i1, ivec


def _smoothKernel(R, k):
    """(exp(-jkR) - 1)/(4 pi R), finite at R=0."""
    out = np.empty_like(R, dtype=complex)
    small = R < 1e-12
    out[small] = -1j * k / (4 * np.pi)
    out[~small] = (np.exp(-1j * k * R[~small]) - 1.0) / (4 * np.pi * R[~small])
    return out


def pairLocal(mesh, p, q, k, near):
    """Local integrals over triangle pair (p observation, q source).

    Returns V[a,b] = int int (r-v_a).(r'-v_b) G  and S = int int G  (G includes 1/4pi).
    """
    vp, vq = mesh.triVerts(p), mesh.triVerts(q)
    rp, rq = triPoints(vp), triPoints(vq)
    Ap, Aq = mesh.areas[p], mesh.areas[q]
    wp, wq = TRI_WEIGHTS * Ap, TRI_WEIGHTS * Aq
    V = np.zeros((3, 3), complex)
    if not near:
        R = np.linalg.norm(rp[:, None, :] - rq[None, :, :], axis=2)
        G = np.exp(-1j * k * R) / (4 * np.pi * R)
        W = wp[:, None] * wq[None, :] * G
        for a in range(3):
            for b in range(3):
                dot = (rp[:, None, :] - vp[a]) * (rq[None, :, :] - vq[b])
                V[a, b] = np.sum(W * dot.sum(axis=2))
        return V, np.sum(W)
    # Near pair: analytic 1/R part + quadrature of the smooth remainder, for all 7 outer points at once.
    smooth = _smoothKernel(np.linalg.norm(rp[:, None, :] - rq[None, :, :], axis=2), k) * wq[None, :]  # (i,j)
    i1, ivec = analyticPotentials(rp, vq, mesh.normals[q])
    S = wp @ (smooth.sum(axis=1) + i1 / (4 * np.pi))
    rhoQ = rq[:, None, :] - vq[None, :, :]                                   # (j,b,3)
    rhoP = rp[:, None, :] - vp[None, :, :]                                   # (i,a,3)
    vecB = np.einsum('ij,jbd->ibd', smooth, rhoQ) \
        + (ivec[:, None, :] + (rp[:, None, :] - vq[None, :, :]) * i1[:, None, None]) / (4 * np.pi)
    V = np.einsum('i,iad,ibd->ab', wp, rhoP, vecB).astype(complex)
    return V, S


def fillZ(mesh, basis, freq, nearFactor=1.0):
    """Assemble the dense EFIE matrix.

    Pair (p,q) is "near" if p == q or centroid distance < 3*nearFactor*(h_p + h_q), h = sqrt(area).
    Far pairs come from batched quadrature; near pairs are recomputed one by one with singularity extraction.
    """
    w = 2 * np.pi * freq
    k = w / C0
    V, S, _ = farLocals(mesh, [k], withK=False)
    h = np.sqrt(mesh.areas)
    dist = np.linalg.norm(mesh.centroids[:, None, :] - mesh.centroids[None, :, :], axis=2)
    nearMask = dist < 3.0 * nearFactor * (h[:, None] + h[None, :])
    np.fill_diagonal(nearMask, True)
    for p, q in np.argwhere(nearMask):
        V[0][p, q], S[0][p, q] = pairLocal(mesh, p, q, k, near=True)
    return 1j * w * MU0 / 4 * assemble(basis, mesh, V[0]) - 1j / (w * EPS0) * assemble(basis, mesh, S[0])


def planeWaveRhs(mesh, basis, freq, eInc, kHat):
    """V_m = int f_m . E_inc dS for E_inc = eInc exp(-j k kHat . r)."""
    k = 2 * np.pi * freq / C0
    pts, rho, wts = quadArrays(mesh)
    weightedPhase = np.exp(-1j * k * pts @ kHat) * wts          # (T,7)
    rhs = np.zeros(basis.count, complex)
    for tri, loc, sg in ((basis.triPlus, basis.vertPlus, 1.0), (basis.triMinus, basis.vertMinus, -1.0)):
        fDotE = rho[tri, loc] @ eInc                              # (N,7): (r - v_a).E_inc at quad points
        scale = sg * basis.length / (2 * mesh.areas[tri])
        rhs += scale * np.sum(weightedPhase[tri] * fDotE, axis=1)
    return rhs
