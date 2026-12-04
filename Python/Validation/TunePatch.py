"""Frequency sweep of the air patch (no lens) to locate resonance; compare with the cavity model."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from AirPatchLens import run

if __name__ == "__main__":
    freqs = [float(f) * 1e6 for f in (sys.argv[1:] or [230, 250, 270, 290])]
    for f in freqs:
        zin, ratio, gdb = run(1.0, False, f)
        gamma = (zin - 50) / (zin + 50)
        print(f"    |S11| = {20*np.log10(abs(gamma)):.1f} dB")
