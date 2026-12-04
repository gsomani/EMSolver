"""Far-field, RCS and gain from RWG surface-current coefficients."""
import numpy as np
from .Quadrature import TRI_WEIGHTS, TRI_BARY
from .Efie import C0, MU0, ETA0


def rcs(farAmp, eIncMag=1.0):
    return 4 * np.pi * np.sum(np.abs(farAmp) ** 2) / eIncMag**2


def gain(farAmp, inputPower):
    """Gain (linear) = 4 pi U / P_in, U = |rE|^2/(2 eta)."""
    return 4 * np.pi * np.sum(np.abs(farAmp) ** 2) / (2 * ETA0) / inputPower


def currentsAtQuad(mesh, basis, coeffs):
    """Surface current density (T,7,3) at triangle quadrature points from RWG coefficients."""
    pts = np.einsum('qi,tid->tqd', TRI_BARY, mesh.nodes[mesh.tris])
    out = np.zeros((len(mesh.tris), pts.shape[1], 3), complex)
    for tri, loc, sg in ((basis.triPlus, basis.vertPlus, 1.0), (basis.triMinus, basis.vertMinus, -1.0)):
        rho = pts[tri] - mesh.nodes[mesh.tris[tri, loc]][:, None, :]
        scale = coeffs * sg * basis.length / (2 * mesh.areas[tri])
        np.add.at(out, tri, scale[:, None, None] * rho)
    return pts, out


def farFieldGrid(mesh, basis, coeffJ, coeffM, freq, dirs):
    """Vectorised r*E_far for directions (D,3); coeffM may be None (PEC only)."""
    k = 2 * np.pi * freq / C0
    pts, jq = currentsAtQuad(mesh, basis, coeffJ)
    wts = TRI_WEIGHTS[None, :] * mesh.areas[:, None]
    ph = np.exp(1j * k * np.einsum('dv,tqv->dtq', dirs, pts)) * wts[None]
    nJ = np.einsum('dtq,tqv->dv', ph, jq)
    nJ = nJ - dirs * np.sum(dirs * nJ, axis=1, keepdims=True)
    out = ETA0 * nJ
    if coeffM is not None:
        _, mq = currentsAtQuad(mesh, basis, coeffM)
        out = out - np.cross(dirs, np.einsum('dtq,tqv->dv', ph, mq))
    return -1j * k / (4 * np.pi) * out


def radiatedPower(mesh, basis, coeffJ, coeffM, freq, nTheta=24, nPhi=48):
    x, wx = np.polynomial.legendre.leggauss(nTheta)
    phi = np.arange(nPhi) * 2 * np.pi / nPhi
    ct, ph = np.meshgrid(x, phi, indexing='ij')
    st = np.sqrt(1 - ct**2)
    dirs = np.stack([st * np.cos(ph), st * np.sin(ph), ct], axis=-1).reshape(-1, 3)
    e = farFieldGrid(mesh, basis, coeffJ, coeffM, freq, dirs)
    u = np.sum(np.abs(e) ** 2, axis=1) / (2 * ETA0)
    wgt = (wx[:, None] * np.ones(nPhi)[None, :] * 2 * np.pi / nPhi).reshape(-1)
    return np.sum(u * wgt)


def farFieldAmplitude(mesh, basis, coeffs, freq, rHat):
    """r*E_far (3,) for one direction, PEC currents only."""
    return farFieldGrid(mesh, basis, coeffs, None, freq, np.asarray(rHat, float)[None])[0]


def farFieldAmplitudeJM(mesh, basis, coeffJ, coeffM, freq, rHat):
    """r*E_far (3,) for one direction, electric and magnetic currents."""
    return farFieldGrid(mesh, basis, coeffJ, coeffM, freq, np.asarray(rHat, float)[None])[0]
