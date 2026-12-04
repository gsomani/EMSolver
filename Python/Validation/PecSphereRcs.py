"""Validate PEC EFIE solver: monostatic RCS of a PEC sphere vs Mie series."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.special import spherical_jn, spherical_yn
from Bem.Mesh import icoSphere
from Bem.Rwg import RwgBasis
from Bem.Efie import fillZ, planeWaveRhs, C0
from Bem.FarField import farFieldAmplitude, rcs


def mieMonostaticPec(x, nMax=None):
    nMax = nMax or int(x + 4 * x ** (1 / 3) + 2)
    n = np.arange(1, nMax + 1)
    jn, jnp = spherical_jn(n, x), spherical_jn(n, x, derivative=True)
    yn, ynp = spherical_yn(n, x), spherical_yn(n, x, derivative=True)
    hn, hnp = jn + 1j * yn, jnp + 1j * ynp
    an = (jn + x * jnp) / (hn + x * hnp)  # psi'/xi'
    bn = jn / hn
    s = np.sum((-1.0) ** n * (2 * n + 1) * (an - bn))
    return abs(s) ** 2 / x**2  # Q_back = sigma / (pi a^2)


if __name__ == "__main__":
    radius, ka = 1.0, float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    freq = ka * C0 / (2 * np.pi * radius)
    ref = mieMonostaticPec(ka)  # sigma / (pi a^2) = |sum|^2 / x^2
    for sub in (1, 2):
        mesh = icoSphere(radius, sub)
        basis = RwgBasis(mesh)
        Z = fillZ(mesh, basis, freq)
        kHat = np.array([0, 0, -1.0])
        rhs = planeWaveRhs(mesh, basis, freq, np.array([1.0, 0, 0]), kHat)
        coeffs = np.linalg.solve(Z, rhs)
        sigma = rcs(farFieldAmplitude(mesh, basis, coeffs, freq, -kHat))
        print(f"subdiv={sub} N={basis.count}: sigma/(pi a^2) = {sigma/(np.pi*radius**2):.4f}  Mie = {ref:.4f}")
