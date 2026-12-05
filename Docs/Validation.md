# Validation

Every number below was produced by the code in this repository (Python and Rust agree to the printed digits unless stated).

## 1. Strategy: one test per ingredient

| Ingredient added | Test | Reference | Catches |
|---|---|---|---|
| EFIE + RWG + singularity extraction + plane wave + far field | PEC sphere monostatic RCS | Mie series | quadrature, singular integrals, assembly, RHS, far field |
| Delta-gap feed + input impedance + gain | Free-space strip dipole | thin half-wave dipole theory: Zin≈73+j42 Ω for L=λ/2 (thin wire), resonance near 0.47 λ for a strip, gain 2.15 dBi | feed scaling/sign, gain normalisation |
| PMCHWT (K, Y, two media) | Dielectric sphere monostatic RCS | Mie series | K operator, sign conventions, two-media assembly, magnetic far field |
| Coupled PEC + dielectric | Air patch + sphere lens | (a) lens $\varepsilon_r=1$ is invisible, (b) power balance $P_{\rm rad}/P_{\rm in}=1$, (c) cavity-model resonance | cross-blocks, unknown ordering, junction basis |

![The validation ladder](Images/ValidationLadder.svg)

*The four tests form a ladder. Each one adds one group of new code on top of code the earlier tests have already verified, so when a test fails the suspect list is short.*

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

![Mie backscatter curves with the solver results](Images/ValidationMieCurves.svg)

*Mie backscatter efficiency over $ka$ for both spheres, from `mieMonostaticPec` and `mieMonostatic` in the validation scripts. The open circles are the solver at $ka=1$ for icosphere subdivisions 1–3 (§3.1, §3.3), approaching the curve from below. $ka=1$ sits near the first resonance of the PEC sphere, so it is a sensitive test point. For the dielectric sphere it is below the strong internal resonances at $ka\gtrsim2$, which would need a much finer mesh ($\lambda_d=\lambda_0/2$ inside).*

Convention note: Mie references usually use $e^{-i\omega t}$; $\lvert\cdot\rvert^2$ quantities such as $Q_{\rm back}$ are identical in both conventions.

## 3. Results

### 3.1 PEC sphere, $ka=1$ (Mie: 3.6376)

| Subdivision | RWG edges | $\sigma/\pi a^2$ | error |
|---|---|---|---|
| 1 | 120 | 3.2367 | −11 % |
| 2 | 480 | 3.5387 | −2.7 % |
| 3 | 1920 | 3.6130 | −0.7 % |

(Subdivision 3: Rust only.)

![Convergence of the sphere tests](Images/ValidationSphereConvergence.svg)

*The numbers of §3.1 and §3.3 as plots. Left: both solvers converge to Mie from below. Right: the error falls by about 4× each time the edge length halves, i.e. second-order convergence ($O(h^2)$), for both EFIE and PMCHWT. That the two converge at the same rate, with similar constants, suggests that the shared ingredients (flat facets, RWG, quadrature) limit the accuracy, not the near-$K$ treatment. Exercise 4.4 asks you to reproduce this plot.*

### 3.2 Strip dipole (0.02 λ wide, 20 segments, 300 MHz, gap at the centre)

| L/λ | Zin (Ω) | Gain (dBi) |
|---|---|---|
| 0.45 | 63.2 − j21.5 | 2.11 |
| 0.47 | 74.1 + j2.8 | 2.14 |
| 0.49 | 87.0 + j27.9 | 2.18 |

![Strip dipole length sweep](Images/ValidationDipole.svg)

*The same dipole swept from $0.40\lambda$ to $0.56\lambda$ (`ComputeValidationData.py dipole`). The table rows above are points on these curves. $\mathrm{Im}\,Z_{\rm in}$ crosses zero near $0.468\lambda$, a little shorter than $\lambda/2$ as expected for a dipole of finite width, where $\mathrm{Re}\,Z_{\rm in}\approx73\ \Omega$, close to thin-wire theory. The peak gain rises steadily with length (2.03 to 2.32 dBi) as the pattern narrows, and passes the 2.15 dBi of an ideal half-wave dipole at about $0.48\lambda$.*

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

Patch frequency sweep (no lens): `Re Zin` peaks at ≈226 Ω at 316 MHz and `Im Zin` crosses zero at ≈318 MHz; broadside gain rises to a broad maximum of ≈8.17 dBi near 330 MHz.

![Patch frequency sweep](Images/ValidationPatchSweep.svg)

*The patch without the lens, from 290 to 345 MHz, with 1 MHz steps around resonance (`ComputeValidationData.py patch`; the 300 and 318 MHz points match the table above). The impedance traces a classic parallel resonance: $\mathrm{Re}\,Z_{\rm in}$ peaks where $\mathrm{Im}\,Z_{\rm in}$ swings from inductive to capacitive. The zero crossing lies about 3 MHz below the cavity-model estimate (dotted line); the probe inductance accounts for that shift. $P_{\rm rad}/P_{\rm in}$ stays at 1.0000 (to within $5\times10^{-5}$) at every frequency.*

**Analytic cross-check (cavity model with Hammerstad fringing).** With $W/h=6$ and $\varepsilon_e\approx1$,

$$\frac{\Delta L}{h}=0.412\,\frac{(\varepsilon_e+0.3)(W/h+0.264)}{(\varepsilon_e-0.258)(W/h+0.8)}\approx0.665\ \Rightarrow\ \Delta L\approx0.033\lambda,$$

$$L_{\rm eff}=0.4\lambda+2\Delta L\approx0.4665\lambda,\qquad f_{\rm res}=\frac{c}{2L_{\rm eff}}\approx321\ \text{MHz}.$$

Solver: $\mathrm{Im}\,Z_{\rm in}=0$ at about 318 MHz (the probe inductance pulls it slightly lower).

![Radiation patterns with and without the lens](Images/ValidationPatterns.svg)

*Gain cuts at 318 MHz in the E-plane (xz, the plane of the feed current) and the H-plane (yz), for the three cases of the table (`ComputeValidationData.py pattern`). The $\varepsilon_r=1$ lens (dashed) overlays the patch-alone curve everywhere, which is the "invisible lens" check carried out over the whole pattern rather than at one direction. The $\varepsilon_r=2.5$ lens raises broadside gain from 8.1 to 10.0 dBi and narrows the 3 dB beamwidth from about 63° to 51° (E-plane) and from 84° to 54° (H-plane). It also lifts the E-plane sidelobes near $\theta=\pm80°$ to about 0 dBi. The patch alone radiates strongly backwards (−0.7 dBi at $\theta=180°$) because the ground plate is only $0.5\lambda\times0.4\lambda$; the lens lowers that to −3.5 dBi.*

### What these checks do *not* establish

* The patch impedance is not validated against an independent full-wave solver, only against a textbook model. The strip-dipole impedance is a consistency check, not a benchmark (thin-wire theory differs from strip + delta gap).
* The delta-gap input impedance is mesh-dependent.
* The coarse lens (≈0.26 λ_d edges) gives only indicative gain numbers.

## 4. The three real bugs and how each was caught

![Stage-by-stage comparison localises the far-field bug](Images/ValidationBugStages.svg)

*How bug 3 was localised. The Rust and Python intermediate results were compared in pipeline order. Everything up to and including the solution vector agreed, so the error had to be in the far-field step. One sign in the magnetic term turned out to be wrong.*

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
