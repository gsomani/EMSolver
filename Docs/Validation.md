# Validation

Every number below was produced by the code in this repository (Python and Rust agree to the printed digits unless stated).

## 1. Strategy: one test per ingredient

| Ingredient added | Test | Reference | Catches |
|---|---|---|---|
| EFIE + RWG + singularity extraction + plane wave + far field | PEC sphere monostatic RCS | Mie series | quadrature, singular integrals, assembly, RHS, far field |
| Delta-gap feed + input impedance + gain | Free-space strip dipole | thin half-wave dipole theory: Zin≈73+j42 Ω for L=λ/2 (thin wire), resonance near 0.47 λ for a strip, gain 2.15 dBi | feed scaling/sign, gain normalisation |
| PMCHWT (K, Y, two media) | Dielectric sphere monostatic RCS | Mie series | K operator, sign conventions, two-media assembly, magnetic far field |
| Coupled PEC + dielectric | Air patch + sphere lens | (a) lens $\varepsilon_r=1$ is invisible, (b) power balance $P_{\rm rad}/P_{\rm in}=1$, (c) cavity-model resonance | cross-blocks, unknown ordering, junction basis |

**Principle:** use a reference that is independent of the discretisation (Mie, physics identities), and convergence under mesh refinement, rather than comparing the code to itself.

## 2. Mie references

Size parameter $x=ka$, relative index $m=\sqrt{\varepsilon_r\mu_r}$ ($\mu_r=1$), Riccati–Bessel functions $\psi_n(z)=z\,j_n(z)$ and $\xi_n(z)=z\,h^{(1)}_n(z)$.

* **PEC sphere:**
$$a_n=\frac{\psi_n'(x)}{\xi_n'(x)},\qquad b_n=\frac{\psi_n(x)}{\xi_n(x)}.$$
* **Dielectric sphere:**
$$a_n=\frac{m\,\psi_n(mx)\,\psi_n'(x)-\psi_n(x)\,\psi_n'(mx)}{m\,\psi_n(mx)\,\xi_n'(x)-\xi_n(x)\,\psi_n'(mx)},\qquad
b_n=\frac{\psi_n(mx)\,\psi_n'(x)-m\,\psi_n(x)\,\psi_n'(mx)}{\psi_n(mx)\,\xi_n'(x)-m\,\xi_n(x)\,\psi_n'(mx)}.$$
* **Backscatter efficiency:**
$$Q_{\rm back}=\frac{\sigma}{\pi a^2}=\frac{1}{x^2}\Big\lvert\sum_{n=1}^{n_{\max}}(-1)^n(2n+1)(a_n-b_n)\Big\rvert^{2},\qquad n_{\max}\approx x+4x^{1/3}+2 .$$

The Rust version (`mieMonostatic`) uses the Bohren–Huffman logarithmic-derivative recurrence (downward for $D_n$, upward for $\psi,\chi$) and reproduces the SciPy-based Python value.

Convention note: Mie references usually use $e^{-i\omega t}$; $\lvert\cdot\rvert^2$ quantities such as $Q_{\rm back}$ are identical in both conventions.

## 3. Results

### 3.1 PEC sphere, $ka=1$ (Mie: 3.6376)

| Subdivision | RWG edges | $\sigma/\pi a^2$ | error |
|---|---|---|---|
| 1 | 120 | 3.2367 | −11 % |
| 2 | 480 | 3.5387 | −2.7 % |
| 3 | 1920 | 3.6130 | −0.7 % |

(Subdivision 3: Rust only.)

### 3.2 Strip dipole (0.02 λ wide, 20 segments, 300 MHz, gap at the centre)

| L/λ | Zin (Ω) | Gain (dBi) |
|---|---|---|
| 0.45 | 63.2 − j21.5 | 2.11 |
| 0.47 | 74.1 + j2.8 | 2.14 |
| 0.49 | 87.0 + j27.9 | 2.18 |

### 3.3 Dielectric sphere, $\varepsilon_r=4$, $ka=1$ (Mie: 0.5358)

| Subdivision | RWG edges | $\sigma/\pi a^2$ | error |
|---|---|---|---|
| 1 | 120 | 0.4596 | −14 % |
| 2 | 480 | 0.5168 | −3.5 % |
| 3 | 1920 | 0.5311 | −0.9 % |

### 3.4 Air patch + lens

Geometry (λ = 1 m at 300 MHz): patch 0.40×0.30 λ at height 0.05 λ over a 0.5×0.4 λ ground plate, probe at `x = −0.1 λ` (strip 0.05 λ wide), delta gap at mid-height; sphere lens radius 0.3 λ centred at `z = 0.45 λ`; lens mesh subdivision 1 (80 triangles); total 340 triangles / 477 RWG edges + 120 M-unknowns.

| f | Case | Zin (Ω) | Gain(+z) | $P_{\rm rad}/P_{\rm in}$ |
|---|---|---|---|---|
| 300 MHz | patch alone | 49.32 + j125.68 | 7.68 dBi | 1.000 |
| 300 MHz | lens, $\varepsilon_r=1$ | 49.62 + j126.17 | 7.68 dBi | 1.000 |
| 300 MHz | lens, $\varepsilon_r=2.5$ | 56.50 + j113.89 | 9.75 dBi | 1.000 |
| 318 MHz | patch alone | 218.76 − j1.84 | 8.11 dBi | 1.000 |
| 318 MHz | lens, $\varepsilon_r=1$ | 218.63 − j4.75 | 8.10 dBi | 1.000 |
| 318 MHz | lens, $\varepsilon_r=2.5$ | 171.85 + j49.23 | 10.03 dBi | 1.000 |

Patch frequency sweep (no lens): `Re Zin` peaks ≈190 Ω and `Im Zin` crosses zero at ≈316–320 MHz; gain flattens at ≈8.1 dBi.

**Analytic cross-check (cavity model with Hammerstad fringing).** With $W/h=6$ and $\varepsilon_e\approx1$,

$$\frac{\Delta L}{h}=0.412\,\frac{(\varepsilon_e+0.3)(W/h+0.264)}{(\varepsilon_e-0.258)(W/h+0.8)}\approx0.665\ \Rightarrow\ \Delta L\approx0.033\lambda,$$

$$L_{\rm eff}=0.4\lambda+2\Delta L\approx0.4665\lambda,\qquad f_{\rm res}=\frac{c}{2L_{\rm eff}}\approx321\ \text{MHz}.$$

Solver: about 316–320 MHz (the probe inductance pulls it slightly lower).

### What these checks do *not* establish

* The patch impedance is not validated against an independent full-wave solver, only against a textbook model. The strip-dipole impedance is a consistency check, not a benchmark (thin-wire theory differs from strip + delta gap).
* The delta-gap input impedance is mesh-dependent.
* The coarse lens (≈0.26 λ_d edges) gives only indicative gain numbers.

## 4. The three real bugs and how each was caught

| Bug | Symptom | Why it was caught | Lesson |
|---|---|---|---|
| Mie $Q_{\rm back}$ normalisation $\pi/x^2$ instead of $1/x^2$ | Reference value 11.43, solver ≈ 3.5 | The solver *converged to a different number* than the reference: the Mie value contradicted the known `Q_back ≈ 3.6` at `ka=1`. | Sanity-check the reference against a known value too. |
| Delta-gap used $V$ instead of $V\,l$ (and current $c$ instead of $c\,l$) | `Zin = 0.0 Ω`, but gain still looked right | Gain is invariant under an overall current scale, so it cannot catch a feed scaling error. Impedance can. | Test **absolute** quantities (impedance, power), not only normalised ones. |
| Rust far field used $\mathbf L\times\hat r$ where $\hat r\times\mathbf L$ is required (magnetic term sign) | Rust dielectric sphere: 4.2 vs Python 0.46 | The Mie reference in the same run was correct, so the failure localised to the solver path; the Python/Rust mismatch pointed at the far field, since the matrix assembly matched. | Compare ports against the reference *stage by stage* (matrix → solution → far field). |

## 5. How to use the tests

* `python3 Python/Validation/PecSphereRcs.py 1.0` (≈18 s)
* `python3 Python/Validation/PlateDipole.py` (<1 s)
* `python3 Python/Validation/DielectricSphereRcs.py 1.0 4.0 1 2` (≈3.5 min)
* `python3 Python/Validation/AirPatchLens.py` (≈2 min)
* `python3 Python/Validation/TunePatch.py 310 320 330` (frequency sweep, ≈1 min per 4 freqs)
* Rust: `cd Rust && cargo run --release --bin <PecSphereRcs|PlateDipole|DielectricSphereRcs|AirPatchLens> [args]`

Regression rule when refactoring: **every number in §3 must reproduce to the printed digits.**
