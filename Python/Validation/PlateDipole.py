"""Validate delta-gap feed, input impedance and gain on a free-space strip dipole.

Thin half-wave strip: expect Zin ~ 70 + j(small) ohm near L ~ 0.47 lambda, gain ~ 2.15 dBi.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from Bem.Mesh import rectPlate
from Bem.Rwg import RwgBasis
from Bem.Efie import fillZ, C0
from Bem.Feed import findGapEdges, deltaGapRhs, inputImpedance
from Bem.FarField import farFieldAmplitude, gain

if __name__ == "__main__":
    freq = 300e6
    lam = C0 / freq
    for lenFrac in (0.45, 0.47, 0.49):
        mesh = rectPlate(lenFrac * lam, 0.02 * lam, 20, 1)
        basis = RwgBasis(mesh)
        Z = fillZ(mesh, basis, freq)
        gapIdx, gapSigns = findGapEdges(mesh, basis)
        rhs = deltaGapRhs(basis, gapIdx, gapSigns, 1.0)
        coeffs = np.linalg.solve(Z, rhs)
        zin, current = inputImpedance(coeffs, basis, gapIdx, gapSigns, 1.0)
        power = 0.5 * np.real(1.0 * np.conj(current))
        gains = [gain(farFieldAmplitude(mesh, basis, coeffs, freq,
                  np.array([np.sin(t), 0.0, np.cos(t)])), power) for t in np.linspace(0, np.pi, 19)]
        print(f"L={lenFrac:.2f} lambda  N={basis.count}  Zin={zin.real:.1f}{zin.imag:+.1f}j ohm  "
              f"gain(max over xz-cut)={10*np.log10(max(gains)):.2f} dBi")
