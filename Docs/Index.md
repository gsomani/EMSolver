# EMSolver documentation

A boundary-element (surface integral equation, "method of moments") solver for
**PEC antennas + homogeneous dielectric bodies** (a probe-fed patch with a dielectric lens in front).
A readable **Python reference** (`Python/`) and a fast **Rust port** (`Rust/`) that reproduces the Python numbers to the printed digits.

## Reading order

| # | File | What it gives you |
|---|---|---|
| 1 | [Physics.md](Physics.md) | Conventions, equivalence principle, EFIE, PMCHWT, coupled PEC+dielectric system, far field, gain, RCS, feed model. Every equation the code implements, with derivations. |
| 2 | [Discretisation.md](Discretisation.md) | Meshes, RWG basis functions, Galerkin testing, local→global assembly, junction edges, unknown ordering, block structure. |
| 3 | [Numerics.md](Numerics.md) | Quadrature, singularity extraction (full derivation of the analytic 1/R integrals), the K operator and its near-singular treatment, near/far classification, vectorisation, solve, cost, accuracy rules. |
| 4 | [Validation.md](Validation.md) | Every test, the reference it uses (Mie, cavity model, power balance), the expected numbers, the three real bugs and how each was caught. |
| 5 | [CodeMap.md](CodeMap.md) | Module-by-module guide, Python↔Rust correspondence, naming conventions, data layout, known limits. |
| 6 | [Exercises.md](Exercises.md) | Staged exercises (derive → implement → test → break it) designed so that doing them in order lets you rebuild the whole solver independently. Includes answers/hints and target numbers. |

## Notation used throughout

| Symbol | Meaning |
|---|---|
| $\omega,\ f$ | angular frequency, frequency; $k=\omega\sqrt{\mu\varepsilon}$, $\eta=\sqrt{\mu/\varepsilon}$ |
| $G(R)=\dfrac{e^{-jkR}}{4\pi R}$ | free-space scalar Green's function, $R=\lvert\mathbf r-\mathbf r'\rvert$ |
| $S$ | the union of all surfaces (PEC sheets and dielectric boundaries) |
| $\hat n$ | unit normal, **outward** from a dielectric body |
| $\mathbf J,\ \mathbf M$ | electric / magnetic surface current densities (A/m, V/m) |
| $T,\ p,\ q$ | a triangle; $p,q$ index triangles |
| $m,\ n$ | index basis functions |
| $A_p,\ l_m$ | triangle area, edge length |
| $\mathbf v_a$ | vertex $a\in\{0,1,2\}$ of a triangle ("local vertex") |
| $\mathbf f_m$ | RWG basis function |
| $Z,\ Y,\ K$ | EFIE-type operators (Physics §5) |

Time convention is $e^{+j\omega t}$ everywhere (engineering convention). **Mixing in the $e^{-i\omega t}$ convention (used by many Mie references) flips the sign of every imaginary part**; magnitudes such as RCS are unaffected.

## Viewing the documentation

The equations are LaTeX (`$...$` inline, `$$...$$` display). They render on GitHub and in the HTML pages built by `python3 BuildHtml.py` (offline, via the bundled KaTeX). In a plain terminal viewer (`glow`, `bat`) they show as raw LaTeX; use the HTML pages for the nicely typeset version. `node CheckMath.js` validates every formula.

## Repository layout

```
EMSolver/
├── Docs/                      this documentation
├── Python/
│   ├── Bem/                   Quadrature, Mesh, Rwg, Assembly, Efie, Feed, Pmchwt, Coupled, FarField
│   └── Validation/            PecSphereRcs, PlateDipole, DielectricSphereRcs, AirPatchLens, TunePatch
└── Rust/
    ├── Cargo.toml
    └── Src/                   Vec3, Quadrature, Mesh, Rwg, Efie, FarField, Feed, Pmchwt, Coupled
        └── Bin/               PecSphereRcs, PlateDipole, DielectricSphereRcs, AirPatchLens
```

Names follow the organisation conventions: UpperCamelCase for files/folders/classes, camelCase for functions and variables, UPPER_CASE for constants.
