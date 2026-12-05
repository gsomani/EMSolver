# Physics

Everything here is derived for **time-harmonic fields, $e^{+j\omega t}$**, in **piecewise-homogeneous, isotropic, linear** media.

## 0. The problem in one picture

![Problem setup: PEC antenna and dielectric lens in free space](Images/PhysicsProblemSetup.svg)

*Side view of the problem the solver is built for. Medium 0 (free space) fills all of space except the lens interior, medium 1. The metal parts (patch, ground plate, probe) are infinitely thin PEC sheets that carry only an electric surface current $\mathbf J_P$. The lens boundary carries both $\mathbf J_L$ and $\mathbf M_L$. The structure is driven either by a delta-gap voltage on the probe (antenna mode) or by an incident plane wave (scattering mode).*

The rest of this page follows the path from this picture to a matrix equation:

| Step | Section | Result |
|---|---|---|
| Write the fields of surface currents | §1 | potentials $\mathbf A,\mathbf F,\phi_e,\phi_m$ |
| State what must hold on each surface | §2 | $\hat n\times\mathbf E=0$ on PEC; continuity on the lens |
| Replace each region by currents on its boundary | §3 | one $(\mathbf J,\mathbf M)$ pair per dielectric surface |
| Take the observation point onto the surface | §4 | the ½ terms, and why they cancel |
| Test with basis functions | §5 | the $Z$, $Y$, $K$ operators |
| Assemble per body type | §6–§8 | PMCHWT, EFIE, coupled block system |
| Post-process | §9–§10 | far field, gain, RCS, $Z_{\rm in}$ |

## 1. Maxwell's equations with equivalent sources

In a medium $(\varepsilon,\mu)$ with electric current $\mathbf J$ and fictitious magnetic current $\mathbf M$:

$$\nabla\times\mathbf E=-j\omega\mu\,\mathbf H-\mathbf M,\qquad \nabla\times\mathbf H=j\omega\varepsilon\,\mathbf E+\mathbf J .$$

$\mathbf M$ has no physical existence; it is a bookkeeping device (§3). Including it makes the equations symmetric under **duality** ($\mathbf E\to\mathbf H$, $\mathbf H\to-\mathbf E$, $\mathbf J\to\mathbf M$, $\mathbf M\to-\mathbf J$, $\varepsilon\leftrightarrow\mu$), which halves the derivation work: every formula for $\mathbf J$ has a mirror formula for $\mathbf M$.

Taking the divergence of the curl equations gives the **continuity equation** $\nabla\cdot\mathbf J=-j\omega\rho_e$. On a surface this becomes $\nabla_s\cdot\mathbf J=-j\omega\rho_s$: wherever surface current converges, charge accumulates. The RWG basis (Discretisation §2) is built so that this charge is piecewise constant and finite.

### Potentials

For sources in an unbounded homogeneous medium (wavenumber $k=\omega\sqrt{\mu\varepsilon}$, $G=e^{-jkR}/4\pi R$, $R=\lvert\mathbf r-\mathbf r'\rvert$):

$$\mathbf A=\mu\!\int G\,\mathbf J\,dS',\qquad \mathbf F=\varepsilon\!\int G\,\mathbf M\,dS',\qquad
\phi_e=\frac{1}{\varepsilon}\!\int G\,\rho_e\,dS',\quad \rho_e=-\frac{\nabla'_s\!\cdot\mathbf J}{j\omega}$$

$$\mathbf E=-j\omega\mathbf A-\nabla\phi_e-\frac{1}{\varepsilon}\nabla\times\mathbf F,\qquad
\mathbf H=-j\omega\mathbf F-\nabla\phi_m+\frac{1}{\mu}\nabla\times\mathbf A .$$

In the code the material constants are folded into the operators of §5, so "$\mathbf A$" there means the *unscaled* integral $\int G\mathbf J$.

**Physical reading.** $\mathbf E$ has two parts: $-j\omega\mathbf A$ is the *inductive* field from the current itself, and $-\nabla\phi_e$ is the *capacitive* field from the charge that the current leaves behind. These two parts become the two terms of the $Z$ operator in §5, and their balance decides whether a structure looks inductive or capacitive at its feed.

**The Green's function.** $G$ is the field at $\mathbf r$ of a unit point source at $\mathbf r'$. It has a $1/R$ singularity when $\mathbf r\to\mathbf r'$; integrating it over triangles that touch or overlap is the main numerical difficulty, covered in [Numerics](Numerics.md). In a lossless medium $k$ is real, so $\lvert G\rvert$ decays as $1/R$ and the phase rotates by $2\pi$ per wavelength.

## 2. Boundary conditions and the radiation condition

* On a **PEC** surface the tangential total field vanishes: $\hat n\times\mathbf E=0$. A PEC surface carries $\mathbf J=\hat n\times\mathbf H$.
* On a **dielectric** interface, tangential $\mathbf E$ and $\mathbf H$ are continuous.
* The free-space Green's function $e^{-jkR}/4\pi R$ already satisfies the **radiation condition**. This is the key advantage of a boundary-integral solver: no absorbing boundary, no volume mesh, and the far field is a direct integral over the surface currents.

## 3. Equivalence principle (why surface currents are enough)

Take a dielectric body with boundary $S$ and outward normal $\hat n$. Define the equivalent currents on $S$

$$\mathbf J=\hat n\times\mathbf H,\qquad \mathbf M=-\hat n\times\mathbf E\qquad(\text{fields evaluated on }S).$$

* **Outside:** the exterior field is the incident field plus the field radiated by $(\mathbf J,\mathbf M)$ in the *exterior* medium $(\varepsilon_0,\mu_0)$. Inside the body these currents radiate zero total field.
* **Inside:** the interior field equals the field radiated by $(-\mathbf J,-\mathbf M)$ in the *interior* medium $(\varepsilon_1,\mu_1)$, with zero field outside. (The interior region's own outward normal is $-\hat n$.)

![Equivalence principle: original, exterior and interior problems](Images/PhysicsEquivalence.svg)

*(a) The real problem: two different media with fields $(\mathbf E_0,\mathbf H_0)$ outside and $(\mathbf E_1,\mathbf H_1)$ inside. (b) Exterior equivalent: fill the interior with medium 0 and declare the field there zero. The jump in tangential field across $S$ must then be supported by the currents $\mathbf J$, $\mathbf M$, which radiate in a homogeneous medium 0. (c) Interior equivalent: fill the exterior with medium 1 and declare the field there zero. Now the jump has the opposite sign, so the currents are $-\mathbf J$, $-\mathbf M$, radiating in a homogeneous medium 1.*

So one pair $(\mathbf J,\mathbf M)$ on $S$ lives in two media. The two PMCHWT equations (§6) force the tangential fields to be consistent on both sides.

**Why this helps.** Each equivalent problem is *homogeneous*, so its fields are integrals of the known free-space Green's function over $S$. The unknown field everywhere has been replaced by unknown currents on a surface: a 3D problem has become a 2D one. Because both equivalent problems use *the same* $\mathbf J$ and $\mathbf M$, tangential continuity across $S$ is built in. What remains is to demand that the null fields in (b) and (c) really are zero, which gives two equations for the two unknowns.

**PEC as a special case.** For a PEC body the interior field is zero to begin with, and $\hat n\times\mathbf E=0$ on $S$ forces $\mathbf M=0$. Only $\mathbf J$ remains, and only the exterior problem (b) is needed. This is the EFIE of §7.

## 4. Jump relations and the "½" terms (needed for §6)

When the observation point approaches the surface, the curl operators give a principal-value (PV) integral plus a local term:

$$\nabla\times\mathbf A_{\mathbf J}\;\longrightarrow\;\mathrm{PV}\!\int\nabla G\times\mathbf J\,dS'\;\pm\;\tfrac12\,\mathbf J\times\hat n\qquad(+\text{ outside},\;-\text{ inside}).$$

![Jump term: the observation point approaching the surface from either side](Images/PhysicsJumpTerm.svg)

*Split the surface integral into a small disc of radius $\delta$ around the point $\mathbf r_0$ being approached, plus everything else. The "everything else" part is smooth and tends to the principal value (PV) integral. The disc part does not vanish as $\delta\to0$: the field just above a sheet of current sees half of a $\nabla G$ "delta function", with a sign that depends on which side it sits.*

This is the surface analogue of a familiar fact: the magnetic field just above an infinite current sheet is $\tfrac12\mathbf J\times\hat n$, and just below it is $-\tfrac12\mathbf J\times\hat n$. The jump between the two, $\mathbf J\times\hat n$, is exactly the boundary condition $\hat n\times(\mathbf H_{\rm above}-\mathbf H_{\rm below})=\mathbf J$.

The same holds for the $\mathbf E$-field of $\mathbf M$. **The ½ terms from the exterior limit (medium 0) and the interior limit (medium 1) cancel exactly.** That is why the PMCHWT matrix contains only PV integrals, and why the $K$ operator in the code has no identity term. (Exercise 3.4 asks you to prove this.)

## 5. The operators

Test everything with the same RWG functions $\mathbf f_m$ (see Discretisation). With $\langle\mathbf u,\mathbf v\rangle=\int_S\mathbf u\cdot\mathbf v\,dS$, define for a medium $(\mu,\varepsilon,k)$:

$$Z_{mn}=j\omega\mu\Big\langle\mathbf f_m,\!\int G\,\mathbf f_n\Big\rangle-\frac{j}{\omega\varepsilon}\Big\langle\nabla\!\cdot\mathbf f_m,\!\int G\,\nabla\!\cdot\mathbf f_n\Big\rangle$$

$$Y_{mn}=j\omega\varepsilon\Big\langle\mathbf f_m,\!\int G\,\mathbf f_n\Big\rangle-\frac{j}{\omega\mu}\Big\langle\nabla\!\cdot\mathbf f_m,\!\int G\,\nabla\!\cdot\mathbf f_n\Big\rangle$$

$$K_{mn}=\Big\langle\mathbf f_m,\;\mathrm{PV}\!\!\int\nabla G\times\mathbf f_n\,dS'\Big\rangle,\qquad
\nabla G=g_k(R)\,(\mathbf r-\mathbf r'),\quad g_k(R)=-\frac{(1+jkR)\,e^{-jkR}}{4\pi R^{3}} .$$

The four consequences of the potential formulas:

$$\langle\mathbf f,\mathbf E[\mathbf J]\rangle=-Z\mathbf J,\qquad
\langle\mathbf f,\mathbf E[\mathbf M]\rangle=-K\mathbf M,\qquad
\langle\mathbf f,\mathbf H[\mathbf J]\rangle=+K\mathbf J,\qquad
\langle\mathbf f,\mathbf H[\mathbf M]\rangle=-Y\mathbf M .$$

**Why $Z$ has two terms.** $\mathbf E=-j\omega\mathbf A-\nabla\phi$. Testing $-\nabla\phi$ with $\mathbf f$ and integrating by parts on the surface (the RWG normal component vanishes on the boundary of its support) gives $+\langle\nabla\!\cdot\mathbf f,\phi\rangle$. With $\phi=\frac{j}{\omega\varepsilon}\int G\,\nabla'\!\cdot\mathbf J$ this produces the second term with the minus sign shown.

**Reading the operators.** Each matrix entry is a *reaction*: $Z_{mn}$ is (minus) the tangential electric field produced by unit current in basis $n$, averaged with weight $\mathbf f_m$ over the support of basis $m$. $Z$ maps $\mathbf J$ to $\mathbf E$ (units of ohms), $Y$ maps $\mathbf M$ to $\mathbf H$ (siemens), and $K$ is dimensionless and couples $\mathbf J\leftrightarrow\mathbf H$ and $\mathbf M\leftrightarrow\mathbf E$. $Z$ and $Y$ are symmetric ($Z_{mn}=Z_{nm}$) because $G$ is symmetric in $\mathbf r,\mathbf r'$ and the same functions are used for expansion and testing (Galerkin). The assembled matrix is symmetric only up to quadrature error, because the two triangles of a pair are not integrated identically (the analytic part is always done over the *source* triangle). On a refined $0.5\lambda$ plate $\max\lvert Z-Z^{\mathsf T}\rvert/\max\lvert Z\rvert\approx10^{-4}$. A much larger asymmetry points to an assembly bug.

**Why $Y$ is $Z$ with $\mu\leftrightarrow\varepsilon$.** Duality: $\mathbf E\to\mathbf H,\ \mathbf H\to-\mathbf E,\ \mathbf J\to\mathbf M,\ \mathbf M\to-\mathbf J,\ \varepsilon\leftrightarrow\mu$. For the same medium, $Y=Z/\eta^2$.

## 6. Scattering by one homogeneous dielectric body: PMCHWT

Enforce continuity of tangential $\mathbf E$ and $\mathbf H$ across $S$ using the equivalence picture of §3. Evaluate the exterior fields from the outside and the interior fields from the inside; after the ½ cancellation:

$$\sum_{i=0,1}\big[Z_i\mathbf J+K_i\mathbf M\big]=\langle\mathbf f,\mathbf E^{\rm inc}\rangle,\qquad
\sum_{i=0,1}\big[-K_i\mathbf J+Y_i\mathbf M\big]=\langle\mathbf f,\mathbf H^{\rm inc}\rangle,$$

or as a block matrix (exactly `fillPmchwt`):

$$\begin{bmatrix} Z_0+Z_1 & K_0+K_1\\[2pt] -(K_0+K_1) & Y_0+Y_1\end{bmatrix}
\begin{bmatrix}\mathbf J\\ \mathbf M\end{bmatrix}=
\begin{bmatrix}\langle\mathbf f,\mathbf E^{\rm inc}\rangle\\ \langle\mathbf f,\mathbf H^{\rm inc}\rangle\end{bmatrix}.$$

Notes:

* $i=0$ uses $(\mu_0,\varepsilon_0,k_0)$; $i=1$ uses $(\mu_0\mu_r,\ \varepsilon_0\varepsilon_r,\ k_1=k_0\sqrt{\mu_r\varepsilon_r})$.
* Both rows are tested with $\mathbf f_m$ (not $\hat n\times\mathbf f_m$). This is the classical Galerkin PMCHWT; it is a *first-kind* equation, so the condition number grows with mesh refinement.
* Plane-wave excitation: $\mathbf E^{\rm inc}=\mathbf e_0\,e^{-jk_0\hat k\cdot\mathbf r}$, $\ \mathbf H^{\rm inc}=\dfrac{\hat k\times\mathbf e_0}{\eta_0}e^{-jk_0\hat k\cdot\mathbf r}$.
* For a **lossless** body there is no absorption: the scattered power equals the power removed from the incident beam. For PEC bodies set $\mathbf M\equiv0$, drop the $\mathbf H$ row, and the $\mathbf E$ row alone (the EFIE, §7) remains.

## 7. PEC bodies: EFIE

On a PEC, $\mathbf E^{\rm inc}+\mathbf E^{\rm scat}=0$ tangentially, with $\mathbf E^{\rm scat}=\mathbf E[\mathbf J]$. Testing with $\mathbf f$:

$$Z\,\mathbf J=\langle\mathbf f,\mathbf E^{\rm inc}\rangle\qquad(Z\text{ from Sec. 5, exterior medium}).$$

PEC sheets (patch, ground plate, probe) are open surfaces. A thin sheet carries one current $\mathbf J$ (the sum of top and bottom face currents); RWG on open surfaces is standard.

## 8. The coupled system: PEC antenna plus a separate dielectric lens

Unknowns: $\mathbf J_P$ on the PEC edges, and $\mathbf J_L,\mathbf M_L$ on the lens edges. All interactions between the two bodies go through the exterior medium; only the lens interior uses medium 1. Blocks, with rows labelled by region:

$$\begin{aligned}
\text{PEC rows (E):}\quad & Z^0_{PP}\mathbf J_P+Z^0_{PL}\mathbf J_L+K^0_{PL}\mathbf M_L=\mathbf V^E_P\\
\text{lens rows (E):}\quad & Z^0_{LP}\mathbf J_P+(Z^0+Z^1)_{LL}\mathbf J_L+(K^0+K^1)_{LL}\mathbf M_L=\mathbf V^E_L\\
\text{lens rows (H):}\quad & -K^0_{LP}\mathbf J_P-(K^0+K^1)_{LL}\mathbf J_L+(Y^0+Y^1)_{LL}\mathbf M_L=\mathbf V^H_L
\end{aligned}$$

* The PEC and the lens interact **only through medium 0** (the $Z^0,K^0$ cross blocks). $Z^1,K^1,Y^1$ exist only between lens edges.
* Excitation: for an antenna problem $\mathbf V^E_P$ is a delta-gap voltage (§10) and $\mathbf V^E_L=\mathbf V^H_L=0$.
![Block structure of the coupled matrix](Images/PhysicsCoupledBlocks.svg)

*The coupled system as a picture. Blue blocks involve only medium 0: these are all interactions where at least one partner is a PEC edge, since metal surfaces see only the exterior. Yellow blocks couple two lens edges and receive contributions from both media, exactly as in the PMCHWT matrix of §6. Note that there is no $\mathbf H$-test row for the PEC: on a PEC only $\hat n\times\mathbf E=0$ is enforced.*

The unknown count is $N_P+2N_L$. The PEC rows are the EFIE of §7, with extra columns for the lens currents; the lens rows are the PMCHWT of §6, with extra columns for the PEC current. Setting $N_P=0$ recovers PMCHWT, and setting $N_L=0$ recovers the EFIE. `fillCoupled` builds this matrix by assembling the medium-0 operators over *all* edges and the medium-1 operators over the lens edges only, then adding.

* **Limitation:** the PEC and dielectric surfaces must not touch (no PEC–dielectric junction). A thin dielectric substrate under the patch is the standard next step and needs a junction basis.

## 9. Far field, RCS, gain, power

With the phase advance $e^{+jk\,\hat r\cdot\mathbf r'}$, define

$$\mathbf N(\hat r)=\!\int\mathbf J(\mathbf r')\,e^{jk\hat r\cdot\mathbf r'}dS',\qquad
\mathbf L(\hat r)=\!\int\mathbf M(\mathbf r')\,e^{jk\hat r\cdot\mathbf r'}dS',$$

$$r\,\mathbf E_{\rm far}(\hat r)=-\,\frac{jk}{4\pi}\Big[\eta_0\big(\mathbf N-\hat r(\hat r\cdot\mathbf N)\big)-\hat r\times\mathbf L\Big]\qquad(\text{the factor }e^{-jkr}\text{ dropped}).$$

![Far-field geometry and the path-difference phase](Images/PhysicsFarFieldGeometry.svg)

*Far from the structure ($r\gg$ size, $r\gg\lambda$), all rays to the observer are parallel. A source point at $\mathbf r'$ is closer to the observer by $\hat r\cdot\mathbf r'$ than the origin is, so its contribution arrives with an extra phase $e^{+jk\hat r\cdot\mathbf r'}$. In the amplitude, $1/\lvert\mathbf r-\mathbf r'\rvert\approx1/r$ is accurate enough. In the phase it is not, because an error of $\lambda/2$ in path length flips the sign.*

*Derivation sketch.* The far field of $\mathbf A$ is $\mu\,\frac{e^{-jkr}}{4\pi r}\mathbf N$ and only its transverse part radiates; $\mathbf E=-j\omega\mathbf A_t$ gives the first term (using $\omega\mu=k\eta$). The $-\nabla\times\mathbf F$ term becomes $+jk\,\hat r\times\mathbf F$ in the far zone.

Derived quantities:

$$U(\hat r)=\frac{\lvert r\mathbf E_{\rm far}\rvert^{2}}{2\eta_0},\qquad
G(\hat r)=\frac{4\pi U(\hat r)}{P_{\rm in}},\qquad
P_{\rm in}=\tfrac12\,\mathrm{Re}\,(V I^{*}),\qquad
P_{\rm rad}=\oint U\,d\Omega,$$

$$\sigma(\hat r)=4\pi\,\frac{\lvert r\mathbf E_{\rm far}\rvert^{2}}{\lvert\mathbf E^{\rm inc}\rvert^{2}},\qquad
\sigma_{\rm mono}=\sigma(-\hat k).$$

* $P_{\rm rad}$ is evaluated by Gauss–Legendre quadrature in $\cos\theta$ times a uniform grid in $\phi$.
* **Power balance** $P_{\rm rad}/P_{\rm in}=1$ (to about 3 digits) for a lossless antenna is a strong consistency test of the *entire* solve, including cross blocks that no analytic reference covers.

## 10. Feed model: delta gap

A voltage source $V$ across a gap of vanishing width on a mesh edge is modelled by an impressed field $\mathbf E^{\rm imp}=V\,\delta_{\rm gap}\,\hat g$. Testing with an RWG whose reference edge is the gap edge gives

![Delta-gap feed on a strip](Images/PhysicsDeltaGap.svg)

*The gap edge (red) is the shared edge of the RWG pair $T^+,T^-$. The impressed field is an infinitely thin sheet of $\mathbf E$ across that edge whose line integral is $V$. Only the basis function that lives on the gap edge sees it, so the right-hand side has one nonzero entry per gap edge.*

$$V_m=\int\mathbf f_m\cdot\mathbf E^{\rm imp}\,dS=V\,l_m\qquad(\text{since }\mathbf f_m\cdot\hat n=1\text{ on its own edge}),$$

and the terminal current is the flux of $\mathbf J$ through the edge, $I=c_m l_m$ ($c_m$ is the RWG coefficient). Hence

$$Z_{\rm in}=\frac{V}{I}=\frac{V}{\sum_{\rm gap}s_m c_m l_m},$$

where $s_m=\pm1$ makes the current point the same way as the voltage. When the gap spans several parallel edges, all driven with the same $V$, their currents add.

**Mesh dependence.** A delta gap on a coarse mesh bakes the gap capacitance and edge length into the result. Compare impedances across meshes only qualitatively, and prefer converged feeds for design.

## 11. Why BEM for a patch plus lens

* Lens and substrate are piecewise homogeneous, so a boundary-only discretisation works. No PML, no volumetric lens mesh.
* Gain needs the far field and the input power; both are direct surface integrals.
* **Cost:** dense $O(N^2)$ memory and $O(N^3)$ direct solve, practical to a few thousand unknowns on a laptop. Larger lenses need acceleration (ACA, MLFMM), which is future work.
* **When BEM is the wrong tool:** inhomogeneous (GRIN) lenses (use FEM or a volume integral equation) and electrically very large lenses (use physical-optics/SBR hybrids).
