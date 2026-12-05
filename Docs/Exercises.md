# Exercises: rebuild the solver independently

How to use this file:

* Work **in order**. Each stage ends with a *checkpoint*: numbers your code must reproduce (taken from this repository). Do not move on until the checkpoint passes.
* Exercises are tagged **[Derive]** (pen and paper), **[Implement]**, **[Test]**, **[Break]** (deliberately damage the code, predict the symptom, then observe it) and **[Design]** (explain a choice).
* Try each exercise before reading the *Answers and hints* section (§11).
* Write the reference first in a language where you can print intermediate arrays (Python/NumPy). Only then port.
* Use the conventions of `Index.md` (time dependence $e^{+j\omega t}$) from the start; mixing conventions is the most common source of sign bugs.

Definition of done for the whole project: the **golden numbers** (§10) reproduce.

![Exercise roadmap](Images/ExercisesRoadmap.svg)

*The ten stages and the checkpoint that closes each one. Stages 0 and 3 are pen and paper; the others end with numbers your code must reproduce. Figures in the other documents show what several intermediate results should look like. They are linked from the exercises below, so you can compare your plots with them.*

---

## Stage 0: Physics warm-up (no code)

**0.1 [Derive]** Starting from $\nabla\times\mathbf E=-j\omega\mu\mathbf H$ and $\nabla\times\mathbf H=j\omega\varepsilon\mathbf E+\mathbf J$, show that for sources in a homogeneous medium $\mathbf E=-j\omega\mathbf A-\nabla\phi$ with $\mathbf A=\mu\!\int G\mathbf J$, and find $\phi$ in terms of $\nabla\!\cdot\mathbf J$.

**0.2 [Derive]** Show that $G=e^{-jkR}/(4\pi R)$ satisfies $(\nabla^2+k^2)G=-\delta$. Which sign of the exponent corresponds to $e^{-i\omega t}$?

**0.3 [Design]** The boundary-element method discretises only surfaces. List two reasons this suits a patch plus dielectric lens, and two situations where it is the wrong tool.

**0.4 [Derive]** For a PEC sheet derive the EFIE $\langle\mathbf f,\mathbf E^{\rm scat}\rangle=-\langle\mathbf f,\mathbf E^{\rm inc}\rangle$ and then $Z\mathbf J=\mathbf V$, including the *integration by parts* that turns $-\langle\mathbf f,\nabla\phi\rangle$ into $+\langle\nabla\!\cdot\mathbf f,\phi\rangle$. State exactly which property of $\mathbf f$ removes the boundary term.

---

## Stage 1: Mesh and RWG basis

**1.1 [Implement]** A `Mesh` class: nodes, triangles, areas, normals, centroids. Generators: icosphere and rectangular grid.

**1.2 [Test]** Closed icosphere: $T=20\cdot4^s$ triangles and $3T/2$ edges. Verify $T=80,320,1280$ and edge counts $120,480,1920$. Verify every edge has exactly two owners and the normals point outward ($\hat n\cdot\bar{\mathbf r}>0$).

**1.3 [Implement]** RWG construction from the edge→owners map, including the local-vertex convention (vertex opposite the edge).

**1.4 [Derive]** For an open sheet with $T$ triangles and $B$ boundary edges, show the number of RWG functions is $N=(3T-B)/2$.

**1.5 [Test]** Using 1.4, predict then verify: the patch `rectGrid(8×6)` ($T=96$, $B=28$) gives $N=130$; the ground plate $10\times8$ gives $N=222$. Now predict the *total* for patch, ground and a $2\times1$ probe welded into one mesh, using the junction rule. **Checkpoint: 357.** With the lens (80 triangles): **477**.

**1.6 [Test]** (Compare with the RWG figure in [Discretisation §2](Discretisation.md#2-rwg-basis-functions).) Verify the RWG properties numerically on a random pair of triangles: (i) $\mathbf f\cdot\hat n_{\rm edge}=1$ on the shared edge, from both sides; (ii) $\mathbf f\cdot\hat n=0$ on the other four edges; (iii) $\nabla\!\cdot\mathbf f=\pm l/A$; (iv) $\int\nabla\!\cdot\mathbf f\,dS=0$ over the support.

**1.7 [Break]** Drop the sign $\sigma$ on $T^-$. Which of (i)–(iv) fail? What does that do to a matrix element $Z_{mn}$ for two basis functions sharing a triangle?

**1.8 [Design]** Why does the code give *each triangle* a list `perTri` of `(basis, local vertex, sign)` rather than storing per-basis vertex coordinates?

---

## Stage 2: Quadrature and the singular integral

**2.1 [Implement]** The 7-point degree-5 triangle rule. **[Test]** integrate all monomials $x^iy^j$ with $i+j\le5$ on a reference triangle and compare with the exact value $\dfrac{i!\,j!}{(i+j+2)!}$ (area-normalised). It must be exact to about $10^{-15}$; $i+j=6$ must fail.

**2.2 [Derive]** For the smooth part $s(R)=\dfrac{e^{-jkR}-1}{4\pi R}$ show $s(0)=-jk/4\pi$ and expand it in $R$. Explain why plain quadrature converges quickly for $s$.

**2.3 [Implement]** The analytic potential integral $I_1(\mathbf r)=\int_T dS'/R$ using the edge formula in Numerics §2.2. **[Test]**

* (a) Observation point at the centroid of an equilateral triangle of side $a$, in-plane: $I_1=\sqrt3\,\ln(2+\sqrt3)\,a\approx2.2810\,a$. Derive this closed form from the edge sum.
* (b) Observation point at height $d=10a$ above the centroid: compare with plain 7-point quadrature; agreement to about $10^{-8}$ relative.
* (c) Height $d=0.01a$ (nearly in-plane): compare with a brute-force reference (the accuracy figure in [Numerics §2.1](Numerics.md#21-singularity-extraction) shows what plain and adaptive quadrature achieve) (e.g. a $40\times40$ subdivision midpoint rule); agreement to about $10^{-4}$ or better.

**2.4 [Derive]** Derive $\mathbf I_{\rm vec}=\int(\mathbf r'-\mathbf r)/R\,dS'$ with the 2-D gradient theorem (Numerics §2.3). Show it vanishes at the centroid of an equilateral triangle, in-plane, by symmetry. **[Test]** against brute force at an off-centre point with $d\ne0$.

**2.5 [Test]** Near-pair integrals: implement `pairLocal(near=True)` for $V^{\rm loc}$ and $S^{\rm loc}$ and test on *two coincident unit triangles* against a brute-force reference (high-order Duffy or very fine subdivision). Target: relative error below $10^{-3}$ for $S^{\rm loc}$.

**2.6 [Break]** Use plain quadrature for the self pair ($p=q$). What happens at $R=0$? Replace $R=0$ by a tiny $\epsilon$: how does the sphere RCS change with $\epsilon$? (This shows why singularity extraction is not optional.)

**2.7 [Design]** The code applies the analytic integral on the *inner* (source) triangle and quadrature on the outer. Why not both analytic? What is lost if you swap inner and outer?

**Checkpoint:** 2.3(a)–(c) and 2.5 pass.

---

## Stage 3: Operators and equations (derivations before code)

**3.1 [Derive]** The RWG expansion of the EFIE: show
$$Z_{mn}=\sum_{s,t}\frac{\sigma_s\sigma_t\,l_ml_n}{A_pA_q}\Big[\frac{j\omega\mu}{4}V^{\rm loc}-\frac{j}{\omega\varepsilon}S^{\rm loc}\Big].$$
Explain each factor, in particular the $\tfrac14$ on the vector part but not on the scalar part.

**3.2 [Derive]** Duality: from the EFIE operator $Z(\mu,\varepsilon)$ obtain $Y=Z(\mu\to\varepsilon,\varepsilon\to\mu)$ and show $Y=Z/\eta^2$ for the same medium.

**3.3 [Derive]** Write the fields of $\mathbf J$ and $\mathbf M$ in terms of $Z,Y,K$ tested with $\mathbf f$ (Physics §5): the four identities $\langle\mathbf f,\mathbf E[\mathbf J]\rangle=-Z\mathbf J$, and so on. Check the signs with the limiting case $\varepsilon_r=\mu_r=1$ (see 6.4).

**3.4 [Derive]** The ½ terms: the exterior limit of $\nabla\times\mathbf A_{\mathbf J}$ is $\mathrm{PV}+\tfrac12\mathbf J\times\hat n$ and the interior limit is $\mathrm{PV}-\tfrac12\mathbf J\times\hat n$. With the interior equivalent currents $(-\mathbf J,-\mathbf M)$, show that the identity terms cancel in both PMCHWT rows. Why is the cancellation independent of $\varepsilon_1,\mu_1$?

**3.5 [Derive]** Show that the $K$ self term vanishes for a planar triangle. Does it vanish for adjacent coplanar triangles? For adjacent non-coplanar triangles?

**3.6 [Derive]** Write the *coupled* equations for a PEC body and a non-touching dielectric body (Physics §8). Which blocks involve $Z^1,K^1,Y^1$? Why is there no $\mathbf M_P$? Show the unknown count is $N+N_L$ ($N$ edges in total, $N_L$ on the lens).

**3.7 [Design]** PMCHWT tests both equations with $\mathbf f_m$ rather than $\hat n\times\mathbf f_m$. What does this do to the matrix? (Hint: think about the condition number.)

---

## Stage 4: PEC EFIE solver and the first Mie test

**4.1 [Implement]** `fillZ`: (a) local tables for all triangle pairs using plain quadrature plus singularity extraction for near pairs; (b) scatter into the $N\times N$ matrix. Keep the loops simple first; vectorise only after the checkpoint passes.

**4.2 [Implement]** Plane-wave RHS $V_m=\int\mathbf f_m\cdot\mathbf E^{\rm inc}$, the far field $r\mathbf E$, and $\sigma=4\pi\lvert r\mathbf E\rvert^2/\lvert\mathbf E^{\rm inc}\rvert^2$.

**4.3 [Implement]** The Mie PEC sphere $Q_{\rm back}$. **[Test]** At $ka=1$ your Mie gives **3.6376**, and for $ka\to0$ it tends to $9(ka)^4$ (Rayleigh).

**4.4 [Test]** Run subdivisions 1, 2 (and 3 if fast enough). **Checkpoint: 3.2367, 3.5387 (, 3.6130).** Plot $\log(\text{error})$ against $\log h$ and report the observed convergence order. (Compare with the convergence figure in [Validation §3](Validation.md#3-results).)

**4.5 [Break]** (a) Change the near-pair threshold from $3(h_p+h_q)$ to $0.5(h_p+h_q)$. (b) Remove the analytic term (keep only the smooth remainder). Record the RCS against the mesh and explain which pairs are now wrong.

**4.6 [Break]** Flip the sign $\sigma$ of half of the basis functions. Predict whether $Z$ stays symmetric and what happens to the solution.

**4.7 [Test]** $Z$ is complex **symmetric** ($Z=Z^{T}$, not Hermitian) for a reciprocal problem. Measure $\max\lvert Z-Z^T\rvert/\max\lvert Z\rvert$ for the 120-edge sphere. Is it exactly zero? Why or why not? What size of asymmetry would indicate a bug?

**4.8 [Design]** Estimate the memory for $Z$ at $N=5000$. At what $N$ does a direct complex LU stop being practical on your machine? What would you replace it with?

---

## Stage 5: Feed, impedance, gain

**5.1 [Derive]** The delta-gap RHS $V_m=V\,l_m$ and the current $I=\sum s_mc_ml_m$ (Physics §10). Explain why the normal component of $\mathbf f$ on its own edge being exactly 1 makes this clean.

**5.2 [Implement]** Strip dipole mesh, gap finder, $Z_{\rm in}$, and the gain over directions in the $xz$-plane.

**5.3 [Test]** At 300 MHz, width $0.02\lambda$, 20 segments:

| $L/\lambda$ | $Z_{\rm in}$ ($\Omega$) | Gain |
|---|---|---|
| 0.45 | 63.2 − j21.5 | 2.11 dBi |
| 0.47 | 74.1 + j2.8 | 2.14 dBi |
| 0.49 | 87.0 + j27.9 | 2.18 dBi |

**5.4 [Break]** Use $V_m=V$ and $I=\sum c_m$, i.e. forget the $l_m$ factors. Predict how $Z_{\rm in}$ scales with the gap edge length, then predict whether *gain* changes. Explain why gain cannot expose this bug but impedance can. Compute $P_{\rm rad}/P_{\rm in}$ too and decide whether it would have exposed it.

**5.5 [Implement]** The radiated power $\oint U\,d\Omega$ with Gauss–Legendre nodes in $\cos\theta$ and a uniform $\phi$ grid. **[Test]** $P_{\rm rad}/P_{\rm in}=1.000$ for the dipole at any length. **[Design]** How many $(\theta,\phi)$ nodes are enough? Try $(8,16)$, $(16,32)$, $(24,48)$, $(48,96)$.

**5.6 [Test]** Show that the directivity integrates to $4\pi$: $\oint G\,d\Omega=4\pi$ (gain equals directivity, lossless).

---

## Stage 6: PMCHWT dielectric body

**6.1 [Implement]** The $K$ operator: far pairs by plain quadrature, $p=q$ exactly 0, near pairs by adaptive subdivision of the source triangle. Print the number of leaf sub-triangles per near pair as a function of distance. (The subdivision figure in [Numerics §3](Numerics.md#3-the-k-operator-and-its-difficulties) shows the expected pattern.)

**6.2 [Implement]** `fillPmchwt` for two media, the block matrix $\left[\begin{smallmatrix}Z&K\\-K&Y\end{smallmatrix}\right]$, and the E and H plane-wave RHS ($\mathbf H=\hat k\times\mathbf e_0/\eta_0$).

**6.3 [Implement]** The far field with both $\mathbf J$ and $\mathbf M$: $r\mathbf E=-\frac{jk}{4\pi}\big[\eta_0\mathbf N_t-\hat r\times\mathbf L\big]$.

**6.4 [Test]** $\varepsilon_r=1$: the body is invisible, so the *scattered far field* of the solution must vanish (compare $\sigma/\pi$ with the $\varepsilon_r=4$ value). Note what the currents themselves are (they are **not** zero; derive what they must equal). This is a strong test of *all* signs in the block matrix. **[Test]** $\varepsilon_r=4$, $ka=1$, subdivisions 1, 2: **checkpoint 0.4596, 0.5168** (Mie 0.5358); subdivision 3: 0.5311.

**6.5 [Break]** One at a time: flip the sign of $K$ (both off-diagonal blocks); flip only one block; use $Y=Z$; drop the interior medium. For each, record the RCS and the $\varepsilon_r=1$ invisibility residual (scattered RCS at $\varepsilon_r=1$, which should be about 0). Which sign errors does the invisibility test catch that a single Mie comparison might hide, and vice versa?

**6.6 [Break]** Use $\mathbf L\times\hat r$ instead of $\hat r\times\mathbf L$ in the far field (the real bug of this project). Predict, then check, whether the $\varepsilon_r=1$ test catches it, and whether the Mie test does.

**6.7 [Test]** Verify energy conservation for a lossless sphere using only the solution: use the optical theorem to compare the extinction cross-section (forward amplitude) with the integrated scattering cross-section. This is *independent* of Mie.

**6.8 [Design]** Mesh the dielectric sphere with flat facets: compute $V_{\rm mesh}/V_{\rm sphere}$ for subdivisions 1–3 ($V=\tfrac13\sum(\bar{\mathbf r}\cdot\hat n)A$). Compare with the RCS errors. What would a curvilinear mesh change?

---

## Stage 7: Coupling: patch and lens

**7.1 [Implement]** `mergeMeshes` with node welding; the probe strip joining the patch ($z=H$) and the ground ($z=0$). Make the lattices consistent so the probe's top and bottom edges match existing mesh edges. **Checkpoint:** basis count 357 (no lens) / 477 (lens).

**7.2 [Implement]** Junction RWG: 3-owner edges become 2 functions sharing the first owner.

**7.3 [Implement]** `fillCoupled`: a single mesh, a boolean `lensTri`, $K$ skipped for PEC–PEC pairs, medium 1 only for lens–lens pairs. Unknown order $[\mathbf J\ (N),\ \mathbf M\ (N_L)]$.

**7.4 [Test]** Without the lens: $Z_{\rm in}=49.32+j125.68\ \Omega$, gain $7.68$ dBi at 300 MHz; $P_{\rm rad}/P_{\rm in}=1.000$.

**7.5 [Test]** $\varepsilon_r=1$ lens: $Z_{\rm in}=49.62+j126.17$; nearly identical to 7.4 (differences of about 0.6 % are numerical error of the cross blocks). If your difference is large, a cross block has a wrong sign or scale.

**7.6 [Test]** $\varepsilon_r=2.5$ lens: $Z_{\rm in}=56.50+j113.89$, gain $9.75$ dBi, $P_{\rm rad}/P_{\rm in}=1.000$.

**7.7 [Break]** Flip the sign of only $K^0[:,L]$ (PEC rows), i.e. the coupling of the lens $\mathbf M$ into the PEC equations. Predict then observe the effect on (a) $P_{\rm rad}/P_{\rm in}$ and (b) the $\varepsilon_r=1$ result (compare 7.5). Repeat for $-K^0[L,:]$. Record the numbers.

**7.8 [Break]** Remove the PEC–lens cross blocks (set the lens–PEC coupling to 0). What gain do you get with the lens present?

**7.9 [Test]** Resonance by sweep: for the patch alone, $\mathrm{Re}\,Z_{\rm in}$ peaks at about 226 $\Omega$ (316 MHz) and $\mathrm{Im}\,Z_{\rm in}$ crosses zero at about 318 MHz. Compare with the cavity-model estimate (about 321 MHz). Explain the sign of the discrepancy using the probe inductance. (Your sweep should resemble the patch-sweep figure in [Validation §3.4](Validation.md#34-air-patch-lens).)

**7.10 [Design]** Why does a thin dielectric *substrate under the patch* need new machinery? Sketch the junction functions for a PEC patch touching a dielectric surface.

---

## Stage 8: Performance and numerical design

**8.1 [Design]** The local tables are indexed by *triangle pairs*, not basis pairs. Count the integrals per matrix entry in each design and compute the ratio for an interior edge.

**8.2 [Implement]** Vectorise the far-pair fill with batched array operations over chunks of observation triangles. Measure the speedup against a loop version, then check that you reproduce the checkpoint numbers exactly.

**8.3 [Design]** Why is the **assembly loop over rows** (not over triangle pairs) the right unit of parallelism in Rust? Which alternative design needs atomics or locks?

**8.4 [Implement]** Profile the dielectric sphere at subdivision 2: what fraction of the time is `farLocals`, near pairs (`pairLocal`), `nearK`, assembly and LU? Where would ACA compression help, and what does it *not* help (hint: near pairs)?

**8.5 [Design]** Plan an iterative solver: which preconditioner would you use for PMCHWT? What goes wrong with unpreconditioned GMRES on a dense first-kind system?

**8.6 [Design]** At which lens size do you stop using dense BEM? Estimate the number of unknowns ($\approx10$ per $\lambda$ in each direction, so $N\propto(D/\lambda)^2$) for $D=5\lambda,10\lambda,20\lambda$, and the dense memory and LU time.

---

## Stage 9: The Rust port

**9.1 [Implement]** Port module by module in the order `Vec3`, `Quadrature`, `Mesh`, `Rwg`, `Efie`, then the PEC sphere binary. Compare **against the Python numbers at each stage**, not only at the end: matrix entries (e.g. `Z[0,0]`, `Z[5,7]`), then the solution vector norm, then the far field.

**9.2 [Test]** Golden-file testing: dump $Z$ from Python for the 120-edge sphere to a text file; load it in a Rust test and assert $\max\lvert Z_{\rm rust}-Z_{\rm py}\rvert/\max\lvert Z\rvert<10^{-12}$.

**9.3 [Design]** Where does the floating-point order of summation differ between the NumPy vectorised and Rust loop versions? What tolerance is realistic? (The repository results agree to the printed 4–5 digits.)

**9.4 [Implement]** Rayon: parallelise the fill over observation triangles; verify the result is bit-identical to the serial version, or explain why it need not be.

**9.5 [Break]** Introduce the real far-field sign bug ($\mathbf L\times\hat r$) in Rust. Which step-by-step comparison from 9.1 localises it fastest?

**9.6 [Design]** The Rust local tables store `PairAll` for all $T^2$ pairs. Propose a blocked computation that keeps memory $O(N\cdot T)$.

---

## 10. Golden numbers (all must reproduce)

| Case | Value |
|---|---|
| Mie PEC $Q_{\rm back}$, $ka=1$ | 3.6376 |
| PEC sphere, 120 / 480 / 1920 edges | 3.2367 / 3.5387 / 3.6130 |
| Mie dielectric, $\varepsilon_r=4$, $ka=1$ | 0.5358 |
| Dielectric sphere, 120 / 480 / 1920 edges | 0.4596 / 0.5168 / 0.5311 |
| Strip dipole $L=0.45/0.47/0.49\,\lambda$ | 63.2−j21.5 / 74.1+j2.8 / 87.0+j27.9 $\Omega$; 2.11 / 2.14 / 2.18 dBi |
| Patch alone, 300 MHz | 49.32+j125.68 $\Omega$, 7.68 dBi |
| Patch + $\varepsilon_r=1$ lens, 300 MHz | 49.62+j126.17 $\Omega$, 7.68 dBi |
| Patch + $\varepsilon_r=2.5$ lens, 300 MHz | 56.50+j113.89 $\Omega$, 9.75 dBi |
| Patch alone / $\varepsilon_r=2.5$ lens, 318 MHz | 218.76−j1.84 $\Omega$, 8.11 dBi / 171.85+j49.23 $\Omega$, 10.03 dBi |
| Basis counts (patch, patch + lens) | 357, 477 |
| $P_{\rm rad}/P_{\rm in}$ (all lossless antenna cases) | 1.000 |

---

## 11. Answers and hints

### Stage 0

**0.1** From $\nabla\!\cdot\mathbf B=0$ write $\mathbf B=\nabla\times\mathbf A$. Then $\nabla\times(\mathbf E+j\omega\mathbf A)=0$, so $\mathbf E+j\omega\mathbf A=-\nabla\phi$. In the Lorenz gauge $\nabla\!\cdot\mathbf A=-j\omega\mu\varepsilon\,\phi$, which gives $\phi=\frac1\varepsilon\int G\rho$ with $\rho=-\nabla\!\cdot\mathbf J/(j\omega)$ from continuity, i.e.
$$\phi=\frac{j}{\omega\varepsilon}\int G\,\nabla'\!\cdot\mathbf J\,dS'.$$

**0.2** Away from the origin, $\frac1R\frac{d^2}{dR^2}(RG)+k^2G=0$, so $G\propto e^{\mp jkR}/R$; the constant $1/4\pi$ comes from the delta function. With $e^{+j\omega t}$ outgoing waves are $e^{-jkR}$; $e^{-i\omega t}$ uses $e^{+ikR}$.

**0.3** Reasons: no volumetric lens mesh; exact radiation condition (no PML); the far field is a surface integral. Wrong tool: inhomogeneous media (GRIN), and electrically huge bodies (dense $O(N^2)$).

**0.4** $\langle\mathbf f,-\nabla\phi\rangle=-\oint\phi\,\mathbf f\cdot\hat\nu\,dl+\langle\nabla_s\!\cdot\mathbf f,\phi\rangle$. The boundary term vanishes because the RWG normal component is zero on the boundary of its support (and on open PEC edges the current normal to the edge is zero).

### Stage 1

**1.2** Euler: $V-E+F=2$ and $3F=2E$, so $E=3F/2$; and $T=20\cdot4^s$.

**1.4** Counting half-edges: $3T=2\,(\text{interior edges})+B$, so $N=(3T-B)/2$.

**1.5** Patch alone: $130+222=352$ for two separate sheets. The probe has 3 interior edges of its own ($2\times1$ cells, 4 triangles, 6 boundary edges: $(12-6)/2$). The two junction edges each go from 1 function to 2 (+1 on the patch, +1 on the ground). So $352+3+2=357$. The lens is closed with 80 triangles, hence 120 edges, so $477$.

**1.6** For $T^+$: $\mathbf f=\frac{l}{2A}(\mathbf r-\mathbf v)$. On the shared edge $(\mathbf r-\mathbf v)\cdot\hat n_e=h=2A/l$, so $\mathbf f\cdot\hat n_e=1$. On the other edges $(\mathbf r-\mathbf v)$ is parallel to the edge (it points along a line through the opposite vertex), so the normal component is 0. And $\nabla\!\cdot(\mathbf r-\mathbf v)=2$ in 2-D, so $\nabla\!\cdot\mathbf f=l/A$.

**1.7** (i) fails on $T^-$, (iii) has the wrong sign, (iv) is no longer zero. For two functions sharing a triangle, the cross terms of $Z_{mn}$ get the wrong sign, so the matrix is wrong.

**1.8** Assembly iterates over triangles and needs the local contributions of every basis function that lives on a triangle; this avoids recomputing geometry per basis.

### Stage 2

**2.2** Expanding $e^{-jkR}=1-jkR-(kR)^2/2+\dots$ gives $s(R)=-\frac{jk}{4\pi}-\frac{k^2R}{8\pi}+\dots$ So $s(0)$ is finite. The term linear in $R=\lvert\mathbf r-\mathbf r'\rvert$ has a weak non-smoothness (a conical point) at coincidence, which the 7-point rule integrates with small error because the integrand is bounded and continuous.

**2.3(a)** $P_0=a/(2\sqrt3)$, $l^\pm=\pm a/2$, $R^\pm=a/\sqrt3$. Then
$$I_1=3P_0\ln\frac{R+a/2}{R-a/2}=\frac{\sqrt3\,a}{2}\ln\frac{2+\sqrt3}{2-\sqrt3}=\sqrt3\,a\,\ln(2+\sqrt3).$$

**2.4** At the in-plane equilateral centroid $l^+R^+-l^-R^-=a^2/\sqrt3$ is the same for all three edges and $\sum\hat u=0$, so $\mathbf I_{\rm vec}=0$ (the $-d\hat nI_1$ term vanishes because $d=0$).

**2.6** At $R=0$, $1/R=\infty$ gives NaN. With an $\epsilon$, the answer depends on $\epsilon$ (no convergence), because the integrable singularity is under-resolved.

**2.7** The outer integral of the analytic inner result is smooth. Making both analytic is possible but harder (no simple closed form for the double integral). The value of the double integral is symmetric in $p\leftrightarrow q$, but the accuracy depends on which triangle holds the singular point.

### Stage 3

**3.1** Each RWG contributes $\sigma\frac{l}{2A}(\mathbf r-\mathbf v)$ to the vector term (two bases: $\frac{1}{4A_pA_q}$) and $\sigma\frac lA$ to the divergence (two: $\frac{1}{A_pA_q}$). So $\tfrac14$ multiplies only the $V$ term.

**3.2** Swapping $\mu\leftrightarrow\varepsilon$ in $Z=j\omega\mu\langle\dots\rangle-\frac{j}{\omega\varepsilon}\langle\dots\rangle$ gives $Y=j\omega\varepsilon\langle\dots\rangle-\frac{j}{\omega\mu}\langle\dots\rangle$, with ratio $Y/Z=\varepsilon/\mu=1/\eta^2$.

**3.3** The four identities follow from the potential formulas of Physics §1 by testing with $\mathbf f$; check each sign by duality and by the $\varepsilon_r=1$ experiment of 6.4. There both media coincide, so $Z^1=Z^0$, $K^1=K^0$, $Y^1=Y^0$, and the solution is the equivalent currents of the incident field, $\mathbf J=\hat n\times\mathbf H^{\rm inc}$, $\mathbf M=-\hat n\times\mathbf E^{\rm inc}$, which radiate nothing outside. Measured in this repository for the 120-edge sphere: $\max\lvert\mathbf M\rvert\approx0.99$ for $\lvert\mathbf E^{\rm inc}\rvert=1$, $\max\lvert\mathbf J\rvert\approx0.0026\approx1/\eta_0$, and scattered $\sigma/\pi\approx8\times10^{-11}$.

**3.4** Exterior: $\mathrm{PV}_0+\tfrac12\mathbf J\times\hat n$. The interior equation uses $-\mathbf J$ and the inside limit $-\tfrac12(-\mathbf J)\times\hat n=+\tfrac12\mathbf J\times\hat n$; moving this to the other side of the continuity equation gives $-\tfrac12\mathbf J\times\hat n$. Added to the exterior $+\tfrac12\mathbf J\times\hat n$ the result is zero. The $\tfrac12$ is a purely local term independent of $k,\varepsilon,\mu$, hence of the medium.

**3.5** $\mathbf R=\mathbf r-\mathbf r'$ and $\mathbf f(\mathbf r')$ are both in the triangle plane, so $\mathbf R\times\mathbf f\parallel\hat n$. Tested with the in-plane $\mathbf f_m$ this gives 0. Coplanar neighbours give 0 for the same reason. Non-coplanar neighbours give a non-zero, nearly singular result.

**3.6** $\mathbf M$ exists only where there is a dielectric boundary; on a PEC $\hat n\times\mathbf E=0$, so $\mathbf M=0$. $Z^1,K^1,Y^1$ appear only in lens–lens positions.

**3.7** Testing both equations with the same $\mathbf f_m$ gives a first-kind system whose condition number grows as the mesh is refined. The literature on PMCHWT conditioning (testing with $\hat n\times\mathbf f$, Calderón preconditioning) addresses this; the repository uses a direct solver, which does not need it at these sizes.

### Stage 4

**4.3** Rayleigh limit: $Q_{\rm back}\to9x^4$ for a PEC sphere. Measured with the Mie code at $x=0.1$: $8.98\times10^{-4}$ versus $9x^4=9.0\times10^{-4}$.

**4.4** $h$ halves per refinement and the error drops $11\,\%\to2.7\,\%\to0.7\,\%$, a factor of about 4 each time: observed order about 2 in $h$.

**4.5** (a) A band of pairs between "near" and "far" falls into the far class, so errors appear for adjacent non-touching triangles. (b) The singular $p=q$ and touching pairs have $O(h)$ relative errors, so the RCS stalls at a wrong value or gives NaN.

**4.6** Flipping the sign of basis function $m$ multiplies row and column $m$ of $Z$ by $-1$ ($Z\to DZD$ with $D$ diagonal $\pm1$) and the RHS entry by $-1$. If you flip it consistently in the matrix, the RHS *and* the far-field/current evaluation, the physical current is unchanged. If you flip it in one place only, results are wrong. The exercise is to find every place the sign $\sigma$ is used.

**4.7** The EFIE operator with Galerkin testing is complex symmetric: $Z_{mn}=Z_{nm}$. In this implementation the measured asymmetry is $\max\lvert Z-Z^T\rvert/\max\lvert Z\rvert\approx4\times10^{-4}$ for the 120-edge sphere, **not** zero: the near/far classification and the choice of which triangle carries the analytic integral differ between $(p,q)$ and $(q,p)$, so the discretisation error is not exactly symmetric. An asymmetry of order 1 would indicate a bug such as inconsistent signs.

**4.8** $N=5000$: $25\times10^6\times16\ \text{B}=400$ MB; an LU costs about $\tfrac83N^3\approx3.3\times10^{11}$ complex flops (minutes). Replace it with an iterative solver plus compression (ACA/MLFMM).

### Stage 5

**5.4** $Z_{\rm in}$ is wrong by a power of the gap edge length ($V$ should be $Vl$ and the current $cl$); with $l=0.02\lambda$ the first run printed $Z_{\rm in}\approx0.0\ \Omega$. Gain $4\pi U/P_{\rm in}$ is invariant to an overall rescaling of the current coefficients (both $U$ and $P_{\rm in}$ scale together), so gain cannot expose it. Whether $P_{\rm rad}/P_{\rm in}$ would is for you to test.

**5.5** $(24,48)$ gives $P_{\rm rad}/P_{\rm in}=1.000$ to 3 digits in the repository tests; Gauss–Legendre converges exponentially for smooth patterns.

**5.6** $G(\Omega)=4\pi U/P_{\rm rad}$, so $\oint G\,d\Omega=4\pi$.

### Stage 6

**6.1** The number of leaves grows roughly like $\log(\text{size}/\text{distance})$ times a constant: more refinement as the distance shrinks.

**6.4** For $\varepsilon_r=1$ the two media coincide, so the physical solution is $\mathbf J=\hat n\times\mathbf H^{\rm inc}$, $\mathbf M=-\hat n\times\mathbf E^{\rm inc}$ (the incident field's own equivalent currents, nonzero), whose scattered field outside is zero. Measured: $\sigma/\pi\approx8\times10^{-11}$ versus 0.4596 for $\varepsilon_r=4$.

**6.5** Flipping both $K$ blocks changes the coupling between $\mathbf J$ and $\mathbf M$ and gives a wrong RCS. Flipping one block breaks the skew structure of $\left[\begin{smallmatrix}Z&K\\-K&Y\end{smallmatrix}\right]$. $Y=Z$ is wrong by $\eta^2$ ($\approx1.4\times10^5$) in the magnetic row. Record what you see; the point is to compare which test flags each.

**6.6** The sign error affects only the $\mathbf M$ term of the far field. For $\varepsilon_r=1$, $\mathbf M$ is large ($\approx1$), so the error does not cancel and should show up; check it. The Mie comparison in this repository exposed the bug (Rust gave 4.2 versus Python 0.46).

**6.7** For a lossless body the extinction cross-section from the forward-scattering amplitude equals the integrated scattering cross-section $\oint\lvert r\mathbf E\rvert^2d\Omega/\lvert\mathbf E^{\rm inc}\rvert^2$. Derive the exact prefactor and sign for the $e^{+j\omega t}$ convention yourself.

**6.8** Measured $V_{\rm mesh}/V_{\rm sphere}$: 0.873, 0.966, 0.991 for subdivisions 1, 2, 3. The volume errors (12.7 %, 3.4 %, 0.9 %) track the RCS errors (14 %, 3.5 %, 0.9 %) closely, so facet geometry error is a major contributor on these meshes. A curvilinear mesh would remove it.

### Stage 7

**7.5** About 0.6 % difference comes from the *numerical* error of the cross blocks (non-zero currents on an $\varepsilon_r=1$ lens that should carry none). A large difference means a wrong sign or scale in a cross block.

**7.7** Record $P_{\rm rad}/P_{\rm in}$ and the $\varepsilon_r=1$ result with the flipped block; the healthy values are in 7.4–7.6.

**7.8** With the lens decoupled from the patch the lens never sees the antenna field, so it carries no current and the gain equals the patch-alone gain.

**7.9** The series probe inductance adds $+j\omega L_p$, which moves the zero crossing of the total reactance to a lower frequency than the patch's own parallel-resonance peak.

**7.10** Where a PEC patch touches a dielectric surface, an edge is shared by a PEC sheet and a dielectric boundary. $\mathbf J$ on both and $\mathbf M$ on the dielectric must satisfy conservation of electric current and of magnetic current at the junction, with $\mathbf M=0$ on the PEC side. Work out how many independent functions you need per junction edge; this is the standard composite-structure junction treatment.

### Stage 8

**8.1** An interior edge's basis function lives on 2 triangles, so a matrix entry $Z_{mn}$ needs 4 triangle pairs. Each triangle pair's 9 local $(a,b)$ integrals come from a single set of quadrature evaluations. Triangle-pair tables compute each pair once ($T^2$ evaluations in total); basis-pair loops would redo a pair's integrals for every $(m,n)$ that touches it, up to 9 times.

**8.3** Rows are independent, so there are no shared writes. A scatter by triangle pair would write the same $Z_{mn}$ from several pairs, needing atomics or per-thread buffers.

**8.4** Near-pair work (`nearK`, `pairLocal`) dominates in Python. ACA compresses the *far* blocks, so it does not help the near part.

**8.5** Candidates: block-diagonal, sparse approximate inverse (SAI), or Calderón-based preconditioners. GMRES iteration counts grow with mesh refinement for first-kind systems.

**8.6** For a sphere-like surface $N\propto(D/\lambda)^2$ with the 10-per-wavelength rule. Compute $N$ for your lens, then dense memory $16N^2$ bytes and LU time $\approx\tfrac83N^3$ complex flops. With $N\approx1920$ the repository takes 13 s (3 s fill plus 10 s LU).

### Stage 9

**9.1** Compare in this order: mesh, `RwgBasis`, local tables, `Z[i,j]`, `rhs`, solution norm, far field.

**9.3** The reduction order differs (vector sums, `einsum` versus loops), as do fused multiply-add and parallel reduction, giving about $10^{-13}$ relative differences. Do not assert bitwise equality across implementations.

**9.4** Parallelising over triangles with each thread owning its output slot is deterministic, and the summation order inside a row is fixed, so the result is bit-identical.

**9.6** Compute local integrals only for the triangles touching a block of $m$ rows at a time, assemble that block, then solve or accumulate; memory is $O(N\cdot T/\text{blocks})$.
