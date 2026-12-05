# Code map

## Python (`Python/Bem/`)

| Module | Contents | Notes |
|---|---|---|
| `Quadrature.py` | `TRI_BARY (7×3)`, `TRI_WEIGHTS (7)`, `triPoints(verts)` | Radon 7-point rule |
| `Mesh.py` | `Mesh`, `icoSphere`, `rectGrid`, `rectPlate`, `translate`, `mergeMeshes` | `Mesh` stores `nodes, tris, areas, normals, centroids` |
| `Rwg.py` | `RwgBasis(mesh)`: `triPlus, triMinus, vertPlus, vertMinus, length, count, perTri` | 3-owner junction edges → 2 functions |
| `Assembly.py` | `quadArrays`, `gradKernel`, `farLocals(mesh, ks, chunk, withK)`, `assemble(basis, mesh, loc)` | Vectorised, shared by all solvers |
| `Efie.py` | constants `C0, MU0, EPS0, ETA0`; `analyticPotentials`, `_logRatio`, `_smoothKernel`, `pairLocal`, `fillZ`, `planeWaveRhs` | `pairLocal(near=False)` is a plain-quadrature reference not used by the solvers |
| `Feed.py` | `findGapEdges`, `deltaGapRhs`, `inputImpedance` | gap along y at fixed x (the patch example has its own z-gap finder in the validation script) |
| `Pmchwt.py` | `nearK`, `isNear`, `fillPmchwt` | block matrix `[[Z,K],[−K,Y]]` |
| `Coupled.py` | `fillCoupled(mesh, basis, freq, epsR, lensTri) → (A, L)` | PEC+lens |
| `FarField.py` | `rcs`, `gain`, `currentsAtQuad`, `farFieldGrid`, `radiatedPower`, `farFieldAmplitude(JM)` | single-direction functions are wrappers of `farFieldGrid` |

Import graph (no cycles): `Quadrature ← Assembly ← Efie ← Pmchwt ← Coupled`; `Efie ← FarField`; `Feed` is standalone.

![Python module graph with Rust counterparts](Images/CodeMapModules.svg)

*Each box is a Python module, with its role and (orange) the Rust file that holds the same code. Arrows point from a module to the modules that import it. `Mesh` and `Rwg` are not in the chain: their objects are built by the caller and passed into every fill function.*

Validation scripts: `Python/Validation/{PecSphereRcs, PlateDipole, DielectricSphereRcs, AirPatchLens, TunePatch}.py`.

## Rust (`Rust/Src/`)

| Module | Python counterpart | Notes |
|---|---|---|
| `Vec3.rs` | `numpy` vector ops | `type V3 = [f64;3]` and free functions |
| `Quadrature.rs` | `Quadrature.py` | constants hard-coded to 15 digits |
| `Mesh.rs` | `Mesh.py` | `Mesh`, `icoSphere`, `rectGrid`, `rectPlate`, `translate`, `mergeMeshes` |
| `Rwg.rs` | `Rwg.py` | `BTreeMap` for deterministic edge order |
| `Efie.rs` | `Efie.py` (+ part of `Assembly`) | `analyticPotentials`, `pairLocal`, `fillZ` (rayon), `planeWaveRhs` |
| `FarField.rs` | `FarField.py` | single-direction amplitude, `rcs`, `gain` |
| `Feed.rs` | `Feed.py` | |
| `Pmchwt.rs` | `Pmchwt.py` + `Assembly.py` | `PairAll`, `nearK`, `pairAll(Opt)`, `assemble`, `fillPmchwt`, `farFieldAmplitudeJM`, `mieMonostatic` |
| `Coupled.rs` | `Coupled.py` + `FarField.farFieldGrid` | `fillCoupled`, `currentsAtQuad`, `farFieldGrid`, `radiatedPower`, Gauss–Legendre |
| `Bin/*.rs` | `Validation/*.py` | executables with the same arguments |

Dependencies: `num-complex`, `rayon`, `nalgebra`. `#![allow(non_snake_case)]` is set because the organisation naming convention is UpperCamelCase for files/modules.

## Data flow of a solve

![Data flow of a solve](Images/CodeMapDataFlow.svg)

*Blue: geometry and matrix fill, which takes nearly all of the time. Yellow: excitation and solve. Grey: post-processing of the solution vector. The same pipeline as text:*

```
geometry ──► Mesh ──► RwgBasis
                │          │
                ▼          ▼
         local tables (farLocals + near overrides)   ← Efie.pairLocal, Pmchwt.nearK
                │
                ▼
          assemble → Z, Y, K  → block matrix A
                                  │
 excitation (plane wave / delta gap) ─► rhs
                                  ▼
                           x = A⁻¹ rhs   (dense LU)
                                  │
              ┌───────────────────┼─────────────────────┐
              ▼                   ▼                     ▼
          far field          Zin = V/I              P_rad = ∮U dΩ
          RCS / gain         P_in = ½Re(V I*)       check P_rad / P_in
```

## Known limitations

* No PEC–dielectric junction ⇒ no substrate directly on a patch.
* Dense matrices and dense LU: practical to ~4000 unknowns.
* Near-K accuracy is limited (no analytic/Duffy treatment); the Python near loops are slow.
* Planar triangles only (self-K = 0 relies on this).
* Gap finder in `Feed.py` handles one orientation; `AirPatchLens` carries its own.
* Local pair tables are `O(T²)` memory.
* Lens mesh in the validation is coarse (indicative numbers only).
