# EMSolver

A frequency-domain **boundary-element (method of moments) electromagnetic solver** for PEC antennas combined with homogeneous dielectric bodies, for example a probe-fed patch antenna with a dielectric lens in front of it.

- **Python reference** (`Python/`): readable and vectorised with NumPy. Start here to understand the method.
- **Rust port** (`Rust/`): parallel (rayon) and much faster, and it reproduces the Python numbers to the printed digits.
- **Documentation** (`Docs/`): every equation the code implements, with derivations, validation results and staged exercises for rebuilding the solver yourself.

![AirPatchLens mesh](Docs/Images/AirPatchLensMesh.png)

*The `AirPatchLens` example: an air-substrate patch (blue) over a finite ground plate (orange), fed by a probe strip (green) with a delta-gap source (red), and a separate dielectric sphere lens (yellow) above it.*

## What it solves

| Formulation | Bodies | Unknowns |
|---|---|---|
| EFIE | PEC (metal) sheets and closed surfaces | surface current **J** |
| PMCHWT | homogeneous dielectric bodies | **J** and **M** on the boundary |
| Coupled EFIE + PMCHWT | PEC antenna with separate dielectric bodies | **J** everywhere, **M** on dielectric edges |

It uses RWG basis functions on flat triangles, Galerkin testing, analytic singularity extraction and a dense LU solve.

- **Excitations:** plane wave (scattering, RCS) and delta-gap voltage source (antennas).
- **Outputs:** input impedance, far field, gain, RCS and radiated power, with a `P_rad / P_in` power-balance check.

## Quick start

### Python

Requirements: Python 3, `numpy` and `scipy`. `matplotlib` is needed only for the mesh plot.

```bash
pip install --user numpy scipy matplotlib

python3 Python/Validation/PlateDipole.py                      # strip dipole, < 1 s
python3 Python/Validation/PecSphereRcs.py 1.0                 # PEC sphere vs Mie, ~18 s
python3 Python/Validation/DielectricSphereRcs.py 1.0 4.0 1 2  # dielectric sphere vs Mie, ~3.5 min
python3 Python/Validation/AirPatchLens.py                     # patch + lens, ~2 min
python3 Python/Validation/TunePatch.py 310 320 330            # patch frequency sweep (MHz)
python3 Python/Validation/PlotAirPatchLensMesh.py             # regenerate the figure above
```

### Rust

```bash
cd Rust
cargo run --release --bin AirPatchLens 318        # optional argument: frequency in MHz
cargo run --release --bin PecSphereRcs
cargo run --release --bin DielectricSphereRcs
cargo run --release --bin PlateDipole
```

### Expected output (`AirPatchLens`, 300 MHz)

| Case | Zin (Ω) | Gain (+z) | P_rad / P_in |
|---|---|---|---|
| patch alone | 49.32 + j125.68 | 7.68 dBi | 1.000 |
| lens, εr = 1 (should change nothing) | 49.62 + j126.17 | 7.68 dBi | 1.000 |
| lens, εr = 2.5 | 56.50 + j113.89 | 9.75 dBi | 1.000 |

See [Docs/Validation.md](Docs/Validation.md) for all reference numbers, including convergence against the Mie series.

## Simulating your own structure

Every simulation follows the same pipeline. Copy a script in `Python/Validation/` and change the geometry.

```
geometry → Mesh → RwgBasis → fill matrix → excitation (rhs) → solve → far field / Zin / gain
```

```python
from Bem.Mesh import rectGrid, icoSphere, translate, mergeMeshes
from Bem.Rwg import RwgBasis
from Bem.Coupled import fillCoupled
from Bem.FarField import farFieldGrid, radiatedPower

mesh, owner = mergeMeshes([patch, ground, probe, lens])  # welds shared nodes
basis = RwgBasis(mesh)
A, L = fillCoupled(mesh, basis, freq, epsR, owner == 3)  # owner == 3 marks the dielectric triangles
x = np.linalg.solve(A, rhs)                              # J on all edges, then M on lens edges
```

[`Python/Validation/AirPatchLens.py`](Python/Validation/AirPatchLens.py) is the complete worked example: geometry, feed-edge detection, input impedance, radiated power and gain.

Rules of thumb:

- Keep triangle edges below about λ/10, and below λ_d/10 inside dielectrics.
- Always check that `P_rad / P_in ≈ 1` for lossless structures, and re-run on a refined mesh.

## Limitations

- **No PEC–dielectric junctions:** a dielectric body must not touch metal, so you can't put a substrate directly under a patch.
- **Size:** dense matrices with dense LU are practical up to about 4000 unknowns.
- **Geometry:** planar triangles only.
- **Accuracy:** the near-singular K operator has limited accuracy, and delta-gap input impedance depends on the mesh.

## Documentation

Read in this order. To build HTML pages with offline KaTeX math rendering, run `python3 Docs/BuildHtml.py` (needs `pip install markdown`). To regenerate the diagrams, run `python3 Docs/MakeFigures.py` (run `python3 Docs/ComputeValidationData.py` first if the solver changed, to refresh the cached sweep data).

1. [Physics](Docs/Physics.md): conventions, equivalence principle, EFIE, PMCHWT, the coupled system, far field and the feed model, with diagrams for each.
2. [Discretisation](Docs/Discretisation.md): meshes, RWG functions, assembly and block structure, illustrated with figures drawn from the solver's own mesh and basis classes.
3. [Numerics](Docs/Numerics.md): quadrature, singularity extraction, the K operator and cost, with measured accuracy and conditioning plots.
4. [Validation](Docs/Validation.md): tests, references, expected numbers and bugs found, with convergence plots, the dipole and patch sweeps, and radiation patterns with and without the lens.
5. [CodeMap](Docs/CodeMap.md): a module-by-module guide, the Python↔Rust correspondence and data-flow diagrams.
6. [Exercises](Docs/Exercises.md): rebuild the solver yourself, step by step, following a roadmap of stages and checkpoints.

The time convention is e^{+jωt}, the engineering convention.

## Repository layout

```
EMSolver/
├── Docs/                 documentation (Markdown + prebuilt HTML in Docs/Html/)
├── Python/
│   ├── Bem/              solver library
│   └── Validation/       runnable examples and validation scripts
└── Rust/
    └── Src/              library; Src/Bin/ holds the example executables
```

## License

[MIT](LICENSE)
