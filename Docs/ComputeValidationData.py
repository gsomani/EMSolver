#!/usr/bin/env python3
"""Run the solver sweeps plotted in Validation.md and cache the results as CSV in ./Data/.

Usage:  python3 ComputeValidationData.py [patch] [dipole] [pattern]   (default: all; ~6 min in Python)
MakeFigures.py only reads these files, so the figures can be redrawn without re-solving.
"""
import sys
import pathlib
import numpy as np

DOCS_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS_DIR.parent / "Python"))
sys.path.insert(0, str(DOCS_DIR.parent / "Python" / "Validation"))
from Bem.Mesh import rectPlate  # noqa: E402
from Bem.Rwg import RwgBasis  # noqa: E402
from Bem.Efie import fillZ, C0, ETA0  # noqa: E402
from Bem.Feed import findGapEdges, deltaGapRhs, inputImpedance  # noqa: E402
from Bem.FarField import farFieldAmplitude, gain, farFieldGrid, radiatedPower  # noqa: E402
from Bem.Coupled import fillCoupled  # noqa: E402
from AirPatchLens import buildMesh, gapEdges, run  # noqa: E402

DATA_DIR = DOCS_DIR / "Data"
PATCH_FREQS_MHZ = sorted(set(range(290, 346, 5)) | set(range(312, 324)))  # 1 MHz steps around resonance
DIPOLE_LENGTHS = np.round(np.arange(0.40, 0.561, 0.01), 2)
PATTERN_FREQ = 318e6
PATTERN_CASES = [("patch alone", 1.0, False), ("lens epsR=1", 1.0, True), ("lens epsR=2.5", 2.5, True)]


def writeCsv(name, header, rows):
    path = DATA_DIR / f"{name}.csv"
    with open(path, "w") as fh:
        fh.write(",".join(header) + "\n")
        for row in rows:
            fh.write(",".join(r if isinstance(r, str) else f"{r:.6g}" for r in row) + "\n")
    print("wrote", path.relative_to(DOCS_DIR), flush=True)


def patchSweep():
    rows = []
    for f in PATCH_FREQS_MHZ:
        zin, ratio, gdb = run(1.0, False, f * 1e6)
        rows.append((f, zin.real, zin.imag, gdb, ratio))
    writeCsv("PatchSweep", ["freqMHz", "reZin", "imZin", "gainZdBi", "pradOverPin"], rows)


def dipoleSweep():
    freq = 300e6
    lam = C0 / freq
    thetas = np.linspace(0, np.pi, 19)
    rows = []
    for lenFrac in DIPOLE_LENGTHS:
        mesh = rectPlate(lenFrac * lam, 0.02 * lam, 20, 1)
        basis = RwgBasis(mesh)
        Z = fillZ(mesh, basis, freq)
        gapIdx, gapSigns = findGapEdges(mesh, basis)
        coeffs = np.linalg.solve(Z, deltaGapRhs(basis, gapIdx, gapSigns, 1.0))
        zin, current = inputImpedance(coeffs, basis, gapIdx, gapSigns, 1.0)
        power = 0.5 * np.real(np.conj(current))
        gains = [gain(farFieldAmplitude(mesh, basis, coeffs, freq, np.array([np.sin(t), 0.0, np.cos(t)])), power)
                 for t in thetas]
        rows.append((lenFrac, zin.real, zin.imag, 10 * np.log10(max(gains))))
        print(f"L={lenFrac:.2f}  Zin={zin.real:.1f}{zin.imag:+.1f}j", flush=True)
    writeCsv("DipoleSweep", ["lengthOverLambda", "reZin", "imZin", "gainMaxdBi"], rows)


def patternCuts():
    """Gain in the E-plane (xz, feed current along x) and H-plane (yz) at PATTERN_FREQ."""
    theta = np.radians(np.arange(-180, 181, 3))
    planes = {"E": np.stack([np.sin(theta), 0 * theta, np.cos(theta)], 1),
              "H": np.stack([0 * theta, np.sin(theta), np.cos(theta)], 1)}
    rows = []
    for label, epsR, withLens in PATTERN_CASES:
        mesh, lensTri = buildMesh(withLens)
        basis = RwgBasis(mesh)
        A, L = fillCoupled(mesh, basis, PATTERN_FREQ, epsR, lensTri)
        n = basis.count
        gi, gs = gapEdges(mesh, basis)
        rhs = np.zeros(A.shape[0], complex)
        rhs[gi] = gs * basis.length[gi]
        x = np.linalg.solve(A, rhs)
        current = np.sum(gs * x[gi] * basis.length[gi])
        pin = 0.5 * np.real(np.conj(current))
        cj, mFull = x[:n], None
        if len(L):
            mFull = np.zeros(n, complex); mFull[L] = x[n:]
        prad = radiatedPower(mesh, basis, cj, mFull, PATTERN_FREQ)
        print(f"{label}: Zin={1 / current:.2f}  Prad/Pin={prad / pin:.3f}", flush=True)
        for plane, dirs in planes.items():
            amp = farFieldGrid(mesh, basis, cj, mFull, PATTERN_FREQ, dirs)
            g = 4 * np.pi * np.sum(np.abs(amp) ** 2, axis=1) / (2 * ETA0) / pin
            rows += [(label, plane, np.degrees(t), 10 * np.log10(max(v, 1e-12))) for t, v in zip(theta, g)]
    writeCsv("PatchPatterns", ["case", "plane", "thetaDeg", "gaindBi"], rows)


def main():
    DATA_DIR.mkdir(exist_ok=True)
    jobs = {"patch": patchSweep, "dipole": dipoleSweep, "pattern": patternCuts}
    for name in [a for a in sys.argv[1:] if a in jobs] or list(jobs):
        jobs[name]()


if __name__ == "__main__":
    main()
