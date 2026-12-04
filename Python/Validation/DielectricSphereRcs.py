"""Validate PMCHWT: monostatic RCS of a homogeneous dielectric sphere vs Mie."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.special import spherical_jn, spherical_yn
from Bem.Mesh import icoSphere
from Bem.Rwg import RwgBasis
from Bem.Efie import planeWaveRhs, C0, ETA0
from Bem.Pmchwt import fillPmchwt
from Bem.FarField import farFieldAmplitudeJM, rcs


def mieMonostatic(x, m):
    nMax = int(x + 4 * x ** (1 / 3) + 2)
    n = np.arange(1, nMax + 1)
    psi = lambda z, d=False: z * spherical_jn(n, z) if not d else spherical_jn(n, z) + z * spherical_jn(n, z, derivative=True)
    xi = lambda z, d=False: (z * (spherical_jn(n, z) + 1j * spherical_yn(n, z))) if not d else \
        (spherical_jn(n, z) + 1j * spherical_yn(n, z)) + z * (spherical_jn(n, z, derivative=True) + 1j * spherical_yn(n, z, derivative=True))
    an = (m * psi(m * x) * psi(x, True) - psi(x) * psi(m * x, True)) / (m * psi(m * x) * xi(x, True) - xi(x) * psi(m * x, True))
    bn = (psi(m * x) * psi(x, True) - m * psi(x) * psi(m * x, True)) / (psi(m * x) * xi(x, True) - m * xi(x) * psi(m * x, True))
    return abs(np.sum((-1.0) ** n * (2 * n + 1) * (an - bn))) ** 2 / x**2


if __name__ == "__main__":
    ka = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    epsR = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
    subs = [int(s) for s in sys.argv[3:]] or [1]
    freq = ka * C0 / (2 * np.pi)
    ref = mieMonostatic(ka, np.sqrt(epsR))
    kHat = np.array([0, 0, 1.0])
    eInc, hInc = np.array([1.0, 0, 0]), np.cross(kHat, [1.0, 0, 0]) / ETA0
    for sub in subs:
        mesh = icoSphere(1.0, sub)
        basis = RwgBasis(mesh)
        A = fillPmchwt(mesh, basis, freq, epsR)
        rhs = np.concatenate([planeWaveRhs(mesh, basis, freq, eInc, kHat),
                              planeWaveRhs(mesh, basis, freq, hInc, kHat)])
        x = np.linalg.solve(A, rhs)
        n = basis.count
        sigma = rcs(farFieldAmplitudeJM(mesh, basis, x[:n], x[n:], freq, -kHat))
        print(f"subdiv={sub} N={n}: sigma/(pi a^2) = {sigma/np.pi:.4f}   Mie = {ref:.4f}")
