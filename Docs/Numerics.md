# Numerics

[Discretisation](Discretisation.md) reduced every matrix entry to a few double integrals over triangle pairs. This page is about evaluating those integrals accurately and cheaply. The difficulty is entirely in the kernel: $G$ and $\nabla G$ blow up when the two triangles touch. Most of the code (and most of the error) lives in how that is handled.

| Pair type | $S^{\rm loc}$, $V^{\rm loc}$ (kernel $G$, $\sim1/R$) | $K^{\rm loc}$ (kernel $\nabla G$, $\sim1/R^2$) |
|---|---|---|
| far | $7\times7$ quadrature (§1) | $7\times7$ quadrature |
| near | analytic $1/R$ + quadrature of smooth rest (§2) | adaptive subdivision (§3) |
| same triangle | as near | exactly 0 (§3) |

## 1. Triangle quadrature

Radon 7-point, degree-5 rule (`Quadrature.TRI_BARY`, `TRI_WEIGHTS`). Weights sum to 1; multiply by the triangle area. Barycentric points and weights:

| Points | Weight |
|---|---|
| $(\tfrac13,\tfrac13,\tfrac13)$ | $\tfrac{9}{40}=0.225$ |
| $(a_2,a_2,b_2)$ and permutations (3 points) | $\dfrac{155-\sqrt{15}}{1200}$ |
| $(a_3,a_3,b_3)$ and permutations (3 points) | $\dfrac{155+\sqrt{15}}{1200}$ |

$$a_2=\frac{6-\sqrt{15}}{21},\quad b_2=\frac{9+2\sqrt{15}}{21},\quad a_3=\frac{6+\sqrt{15}}{21},\quad b_3=\frac{9-2\sqrt{15}}{21}.$$

![Radon 7-point rule](Images/NumericsQuadrature.svg)

*The 7 points on the reference triangle (left) and mapped to a physical triangle (right). Marker area is proportional to the weight. The rule is symmetric under any permutation of the vertices, so the result does not depend on how a triangle's vertices are ordered.*

Physical points are $\mathbf r_q=\sum_i\lambda_i\mathbf v_i$. The rule integrates polynomials up to degree 5 exactly, which is more than enough for the smooth parts (the integrands are linear times smooth).

A double integral over a pair uses $7\times7=49$ kernel evaluations. This is only accurate when the kernel is smooth over both triangles, i.e. when the triangles are well separated compared with their size (§2, figure below).

## 2. The problem: a singular kernel

For $p=q$ or neighbouring triangles, $G=e^{-jkR}/(4\pi R)$ is **singular at $R=0$**. Plain quadrature on the double integral loses accuracy, and for $p=q$ it breaks outright (a quadrature point meets itself: $R=0$).

### 2.1 Singularity extraction

Split

$$G=\underbrace{\frac{1}{4\pi R}}_{\text{analytic}}+\underbrace{\frac{e^{-jkR}-1}{4\pi R}}_{\text{smooth}} .$$

![Splitting the Green's function](Images/NumericsKernelSplit.svg)

*The two parts of $G$ as functions of $kR$ (scaled by $4\pi/k$ so the curves are dimensionless). The singular part (red) blows up at $R=0$ but has a closed-form integral over a flat triangle. The remainder (blue, orange) is bounded and smooth, with value $-jk/4\pi$ at $R=0$, so 7-point quadrature handles it well. Near pairs are at most a few cells apart, i.e. $kR\lesssim1$ for a $\lambda/10$ mesh. In that range the remainder is almost linear.*

* The bracket is **smooth**: finite at $R=0$ with value $-jk/4\pi$, so plain quadrature is accurate (code: `_smoothKernel`, with the explicit `R < 1e-12` branch).
* $1/(4\pi R)$ is integrated **analytically over the inner (source) triangle** for each outer quadrature point $\mathbf r_i$. The remaining outer integral is smooth and done with the 7-point rule.

For the vector-potential term the inner integrand is $(\mathbf r'-\mathbf v_b)/R$. Write $\mathbf r'-\mathbf v_b=(\mathbf r'-\mathbf r)+(\mathbf r-\mathbf v_b)$, so

$$\int_T\frac{\mathbf r'-\mathbf v_b}{R}\,dS'=\mathbf I_{\rm vec}(\mathbf r)+(\mathbf r-\mathbf v_b)\,I_1(\mathbf r),\qquad
I_1=\int_T\frac{dS'}{R},\quad \mathbf I_{\rm vec}=\int_T\frac{\mathbf r'-\mathbf r}{R}\,dS' .$$

Only $I_1$ and $\mathbf I_{\rm vec}$ are needed analytically (function `analyticPotentials`).

![Accuracy of plain and adaptive quadrature for the 1/R integral](Images/NumericsSingularityAccuracy.svg)

*Relative error of $\int_T dS'/R$ computed numerically, measured against `analyticPotentials`, as the observation point approaches a triangle of size $h=\sqrt A$. Solid lines: point above the centroid. Dashed lines: point in the triangle's plane, beyond one edge (the situation for a neighbouring triangle). The 7-point rule (red) is worse than 0.1 % once the point is closer than about $1.5h$, and is useless at contact. Adaptive subdivision (blue, the scheme §3 uses for $K$) does much better, but its error grows again below $10^{-2}h$, where it reaches its depth limit. The analytic formula has no such limit. This is why the code extracts the singularity analytically for $G$, and why the error of the near-$K$ treatment (which has no analytic part) is the dominant one.*

Assembly of a near pair (`pairLocal(near=True)`), with source weights $w^q_j=w_jA_q$ folded in and $s(R)=\dfrac{e^{-jkR}-1}{4\pi R}$:

$$S^{\rm loc}=\sum_i w^p_i\Big[\sum_j w^q_j\,s(R_{ij})+\frac{I_1(\mathbf r_i)}{4\pi}\Big],$$

$$\mathbf u_{ib}=\sum_j w^q_j\,s(R_{ij})\,(\mathbf r'_j-\mathbf v_b)+\frac{\mathbf I_{\rm vec}(\mathbf r_i)+(\mathbf r_i-\mathbf v_b)\,I_1(\mathbf r_i)}{4\pi},\qquad
V^{\rm loc}_{ab}=\sum_i w^p_i\,(\mathbf r_i-\mathbf v_a)\cdot\mathbf u_{ib}.$$

### 2.2 Analytic $I_1$ (Wilton, Rao, Glisson et al. 1984)

Observation point $\mathbf r$; the triangle lies in a plane with unit normal $\hat n$. Let

$$d=(\mathbf r-\mathbf v_0)\cdot\hat n\ \ \text{(signed height)},\qquad \mathbf r_p=\mathbf r-d\,\hat n\ \ \text{(projection onto the plane)}.$$

![Per-edge quantities in the analytic formulas](Images/NumericsEdgeGeometry.svg)

*Left: the triangle seen from above, with the projected observation point $\mathbf r_p$ and one edge $\mathbf a\to\mathbf b$. $l^\pm$ are signed positions of the edge end points along $\hat t$, measured from the foot of the perpendicular from $\mathbf r_p$; here $l^-<0<l^+$. $P_0$ is the perpendicular distance, positive because $\mathbf r_p$ lies inside. Right: the same edge seen end-on, showing how the height $d$ and $P_0$ combine into $R_0$, the distance from $\mathbf r$ to the edge line.*

For each edge $i$ (from $\mathbf a$ to $\mathbf b$, length $l_e$):

$$\hat t=\frac{\mathbf b-\mathbf a}{l_e},\qquad \hat u=\hat t\times\hat n\ \ \text{(in-plane, outward for counter-clockwise vertices)},$$

$$P_0=(\mathbf a-\mathbf r_p)\cdot\hat u,\qquad l^-=(\mathbf a-\mathbf r_p)\cdot\hat t,\qquad l^+=(\mathbf b-\mathbf r_p)\cdot\hat t,$$

$$R^-=\lvert\mathbf r-\mathbf a\rvert,\qquad R^+=\lvert\mathbf r-\mathbf b\rvert,\qquad R_0^2=P_0^2+d^2 .$$

$P_0$ is the signed in-plane distance from $\mathbf r_p$ to the edge line, positive when $\mathbf r_p$ is on the inner side. Then

$$I_1=\sum_{\rm edges}\Big[P_0\ln\frac{R^++l^+}{R^-+l^-}-\lvert d\rvert\Big(\operatorname{atan2}\!\frac{P_0l^+}{R_0^2+\lvert d\rvert R^+}-\operatorname{atan2}\!\frac{P_0l^-}{R_0^2+\lvert d\rvert R^-}\Big)\Big].$$

The $\lvert d\rvert$ term is the solid-angle contribution. It is dropped when $\lvert d\rvert<10^{-14}l_e$ (the observation point lies in the plane).

**Numerical trap.** When $\mathbf r$ lies on the *extension* of an edge on the side where $l<0$, the sum $R+l$ cancels catastrophically. Use $(R+l)(R-l)=R_0^2$ to switch to the $R-l$ form (`_logRatio` / `logSafe`). The coefficient $P_0$ is then about zero anyway, so the guard mainly prevents NaNs.

### 2.3 Analytic $\mathbf I_{\rm vec}$ (via the gradient theorem)

The in-plane part of $(\mathbf r'-\mathbf r)/R$ is the in-plane gradient $\nabla'_sR$ of the distance $R=\lvert\mathbf r'-\mathbf r\rvert$. The 2-D gradient theorem on the triangle gives

$$\int_T\nabla'_sR\,dS'=\oint\hat u\,R\,dl=\sum_{\rm edges}\hat u\int_{\rm edge}R\,dl,\qquad
\int_{\rm edge}R\,dl=\tfrac12\Big[R_0^2\ln\frac{R^++l^+}{R^-+l^-}+l^+R^+-l^-R^-\Big].$$

The normal part is $(\mathbf r'-\mathbf r)\cdot\hat n=-d$ for every $\mathbf r'$ in the plane, which contributes $-d\,\hat n\,I_1$. Hence

$$\mathbf I_{\rm vec}=\sum_{\rm edges}\hat u\;\tfrac12\Big[R_0^2\ln\frac{R^++l^+}{R^-+l^-}+l^+R^+-l^-R^-\Big]-d\,\hat n\,I_1 .$$

(Derive and check it: Exercises 2.3 and 2.4.)

## 3. The $K$ operator and its difficulties

$K$ involves $\nabla G\times\mathbf f$, whose kernel behaves like $1/R^2$. It is **not** integrable by naive quadrature at coincident points, and the principal-value interpretation applies at the surface.

| Pair type | Treatment |
|---|---|
| $p=q$ (same triangle) | **Exactly 0.** For a *planar* triangle, $\mathbf R\times(\mathbf r'-\mathbf v_b)$ is parallel to $\hat n$, while $\mathbf f_m$ is tangential. |
| Near (touching or close) | Adaptive subdivision of the **source** triangle for each outer point: split a sub-triangle into 4 while $\text{size}>0.5\cdot\text{dist}(\mathbf r,\text{centroid})$ (max depth 7), then 7-point quadrature on each leaf. |
| Far | Plain $7\times7$ quadrature. |

![Adaptive subdivision of the source triangle](Images/NumericsAdaptiveSubdivision.svg)

*The leaves the subdivision rule produces on a source triangle $T_q$ for two of the 7 outer quadrature points (red) of a neighbouring triangle $T_p$. The refinement concentrates along the shared edge, nearest the observation point. The outer points are interior to $T_p$, never on the edge, so the recursion stops after a few levels (here depth 3) rather than at the depth limit of 7. A point closer to the edge, as on a finer or more distorted mesh, would refine further.*

**Honest caveat.** This near-$K$ treatment does *not* extract the singularity analytically. Accuracy near shared edges is limited; it is the main source of residual error on coarse meshes, and its cost dominates the Python PMCHWT run time. A better scheme (Duffy or polar singularity cancellation, or analytic evaluation of the $\nabla(1/R)\times$ integrals) is a worthwhile improvement.

For curved elements (not used here; all triangles are flat) the "self-$K=0$" argument would not hold.

## 4. Near/far classification

Let $h_p=\sqrt{A_p}$ (a triangle size proxy) and $\bar{\mathbf r}_p$ the centroid.

| Solver | Pair is "near" if |
|---|---|
| EFIE (`fillZ`) | $p=q$ or $\lVert\bar{\mathbf r}_p-\bar{\mathbf r}_q\rVert<3\,\kappa\,(h_p+h_q)$ with `nearFactor` $\kappa=1$ (conservative) |
| PMCHWT, coupled | $p=q$ or $\lVert\bar{\mathbf r}_p-\bar{\mathbf r}_q\rVert<1.5\,(h_p+h_q)$ |

![Near and far pairs for one observation triangle](Images/NumericsNearFar.svg)

*On a $10\times10$ cell plate (200 triangles), the triangles classified near to the red one under each rule. The dashed circle has the threshold radius, assuming equal-sized triangles; a triangle is near when its **centroid** is inside it. The EFIE rule is deliberately generous: more than half of this small plate is near. On large meshes the near count per triangle stays constant while $T$ grows, so the near work is $O(T)$, not $O(T^2)$.*

Far pairs use plain quadrature (cheap, vectorisable); near pairs use singularity extraction. A larger radius only costs time; a radius that is too small loses accuracy for near-but-not-touching pairs. In the patch geometry the ground plate and patch are $0.05\lambda$ apart with $0.05\lambda$ cells, so they must (and do) fall in the near class.

## 5. Vectorisation strategy (Python)

* **`farLocals`** (in `Assembly.py`) computes $V^{\rm loc},S^{\rm loc},K^{\rm loc}$ for **all** triangle pairs at once with plain quadrature, in chunks of 16 observation triangles to bound memory. Shapes: `R: (chunk,T,7,7,3)`. It is wrong for near pairs, which the callers overwrite afterwards.
* **Near pairs:** a Python loop over pairs, but each pair is evaluated with array operations over the 7 outer points (`analyticPotentials` takes `(n,3)` points).
* **`assemble`:** four fancy-indexed gathers (side combinations $s,t\in\{+,-\}$) of the local tables, scaled by $\sigma\sigma\,l\,l/(AA)$. No Python loop over basis functions.
* **Far field and RHS:** gather the current densities at the quadrature points once (`currentsAtQuad`), then contract with phase factors over directions.

Readability rule used: *vectorise when the array formula mirrors the maths line by line; keep a Python loop when vectorising would obscure a branch* (the adaptive subdivision in `nearK`).

## 6. Rust implementation notes

* Same algorithm, constants and near/far rules, so results match Python to printed precision.
* `fillZ`: parallel (rayon) over the observation triangle $p$ to build the local table; a second pass parallel over matrix rows $m$ scatters it. Rows are independent, so there are **no write races**.
* `fillPmchwt`/`fillCoupled`: tables of `PairAll {V (3×3), S, K (3×3)}` per pair. Memory is $O(T^2)$ (about 300 B per pair); fine up to about 2000 triangles, after which compute per row block.
* Dense solve: `nalgebra` complex LU. For $N\approx4000$ the LU (not the fill) dominates the run time.

## 7. Cost model

| Step | Time | Memory |
|---|---|---|
| Local tables (far) | $O(T^2)$ | $O(T^2)$ |
| Local tables (near) | $O(T\,k_{\rm near})$ times a large constant | n/a |
| Assembly | $O(N^2)$ | $O(N^2)$ |
| Solve (LU) | $O(N^3)$ | $O(N^2)$ |
| Far field | $O(D\,T)$ for $D$ directions | small |

Typical numbers: with $N\approx2000$ (PEC) the Rust fill takes about 3 s and the LU about 10 s.

## 8. Conditioning and accuracy

* The EFIE is well-behaved for open sheets and non-resonant closed bodies. Closed PEC bodies at *internal* resonances give spurious near-singular matrices (a CFIE would fix this). That is not an issue for the patch (open) or for the dielectric PMCHWT.
* The condition number grows as the mesh is refined (first-kind equations); a rough rule is $\kappa=O(1/h^2)$ for the EFIE. Direct LU is fine; iterative solvers need preconditioning.

![EFIE condition number under mesh refinement](Images/NumericsConditioning.svg)

*Measured with `fillZ` on a $0.5\lambda\times0.5\lambda$ PEC plate at 300 MHz, refined from $2\times2$ to $12\times12$ cells. The condition number grows from 5 to 200, close to the $h^{-2}$ slope. The two terms of $Z$ pull in opposite directions. The vector-potential term is smoothing, so its smallest eigenvalues shrink like $h$ as finer, more oscillatory currents become representable. The scalar-potential term is hypersingular, so its largest eigenvalues grow like $1/h$. Their ratio gives $h^{-2}$. This "dense-discretisation breakdown" is what Calderón preconditioning addresses.*
* Error contributions on the sphere tests, in rough order: discretisation ($h$), flat-facet geometry error (the sphere approximated by planes), near-$K$ quadrature.
* Floating-point trap list: $R=0$ in the smooth kernel; $R+l$ cancellation; zero-area triangles from `mergeMeshes` if the weld tolerance is too large.
