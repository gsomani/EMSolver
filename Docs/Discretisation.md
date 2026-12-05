# Discretisation: meshes, RWG basis, Galerkin assembly

[Physics](Physics.md) ends with integral equations for continuous surface currents. This page turns them into a finite matrix in three moves: approximate the surface by flat triangles (§1), approximate the current by a weighted sum of RWG functions, one per interior edge (§2), and require the equations to hold on average against each RWG function (§3).

## 1. Mesh

A `Mesh` holds `nodes (Nn×3)`, `tris (T×3)` of node indices, and derived per-triangle data:

$$\mathbf c=(\mathbf v_1-\mathbf v_0)\times(\mathbf v_2-\mathbf v_0),\qquad
A=\tfrac12\lVert\mathbf c\rVert,\qquad \hat n=\frac{\mathbf c}{\lVert\mathbf c\rVert},\qquad
\bar{\mathbf r}=\tfrac13(\mathbf v_0+\mathbf v_1+\mathbf v_2)\ \text{(centroid)}.$$

![Triangle anatomy: vertices, local edges, normal, centroid](Images/DiscretisationTriangle.svg)

*One triangle as the code sees it. Vertices are listed counter-clockwise when viewed from the side the normal points to. Edge $k$ is the edge opposite local vertex $k$; this "opposite vertex" index is how the RWG code refers to edges (§2). The normal follows from the cross product of the two edges leaving $\mathbf v_0$.*

**Orientation matters only for dielectric bodies.** PMCHWT's $\hat n$ must point **outward**; the icosphere generator emits counter-clockwise triangles seen from outside. For PEC sheets the sign of the normal never enters the equations (the EFIE operators involve $\mathbf f$ and $\nabla\!\cdot\mathbf f$, not $\hat n$).

Generators:

| Function | Produces |
|---|---|
| `icoSphere(radius, s)` | Icosahedron subdivided $s$ times (each triangle splits into 4, new nodes pushed onto the sphere). $T=20\cdot4^{s}$. |
| `rectGrid(origin, U, V, nu, nv)` | Planar rectangle spanned by edge vectors `U`, `V`, `nu×nv` cells, each split by a diagonal into 2 triangles. |
| `rectPlate(L, W, nx, ny)` | `rectGrid` centred at a point in the $xy$-plane. |
| `translate(mesh, d)` | Rigid shift. |
| `mergeMeshes(list, tol)` | Concatenate and **weld coincident nodes** (nodes whose coordinates round to the same grid cell of size `tol`). Returns the per-triangle owner (which input mesh), used to mark lens triangles. |

![rectGrid and icoSphere meshes](Images/DiscretisationMeshGenerators.svg)

*Left: `rectGrid` with `nu = 3`, `nv = 2`. Grey numbers are node indices (row by row along U), blue numbers are triangle indices. Each cell `(a, b, c, d)` is split along the diagonal `a–c` into triangles `(a, b, c)` and `(a, c, d)`. Right: `icoSphere` at subdivision levels 0, 1, 2. Each level splits every triangle into four and pushes the new midpoints onto the sphere, so the edge length halves and $T$ quadruples.*

The flat triangles of an icosphere sit slightly *inside* the true sphere. That geometric error is part of the convergence behaviour seen in [Validation](Validation.md): a sphere mesh has a slightly smaller volume than the sphere it approximates.

**Welding is how junctions are made.** The probe strip, patch and ground share nodes, so the edges where they meet appear in more than two triangles (§4). The patch/ground/probe lattices were chosen so the probe's top and bottom edges coincide with existing mesh edges (cell size $0.05\lambda$, probe at $x=-0.1\lambda$, $y\in[0,0.05]\lambda$).

## 2. RWG basis functions

For each **interior edge** $e$ of length $l$ shared by triangles $T^+$ and $T^-$:

$$\mathbf f_e(\mathbf r)=\begin{cases}
\dfrac{l}{2A^+}\,(\mathbf r-\mathbf v^+) & \mathbf r\in T^+\\[8pt]
\dfrac{l}{2A^-}\,(\mathbf v^--\mathbf r) & \mathbf r\in T^-\\[8pt]
0&\text{elsewhere}
\end{cases}$$

where $\mathbf v^\pm$ is the vertex of $T^\pm$ opposite the edge.

![RWG basis function: vector field and divergence](Images/DiscretisationRwg.svg)

*(a) The RWG function sampled on its two triangles (arrows computed with the same formula as the code). In $T^+$ the current flows radially away from the free vertex $\mathbf v^+$; in $T^-$ it flows radially toward $\mathbf v^-$. Arrow length grows linearly with distance from the free vertex. Across the shared edge (red) the normal component is continuous and equal to 1. Along the two other edges of each triangle the field is parallel to the edge, so no current leaks out. (b) The surface divergence is constant on each triangle: a uniform positive charge on $T^+$ (the source) and a uniform negative charge on $T^-$ (the sink), with equal and opposite totals.*

Think of an RWG function as a **small dipole of current crossing one edge**: charge $+l$ spread over $T^+$, flowing through the edge, and arriving as charge $-l$ spread over $T^-$. A sum of such dipoles can represent any current whose normal component is continuous across edges, which is exactly the class of physically meaningful surface currents. The code implements this uniformly as $\mathbf f=\sigma\,\dfrac{l}{2A}(\mathbf r-\mathbf v_a)$ with sign $\sigma=+1$ on $T^+$, $-1$ on $T^-$, and $a$ the opposite-vertex index.

Properties (prove them: Exercise 1.6):

1. **Normal continuity.** On the shared edge $\mathbf f\cdot\hat n_{\rm edge}=1$ going from $T^+$ to $T^-$; across the other two edges of each triangle the normal component is zero. So there are no spurious line charges.
2. **Divergence.** $\nabla_s\!\cdot\mathbf f=+l/A^+$ on $T^+$ and $-l/A^-$ on $T^-$ (constant per triangle), with zero net charge.
3. **Meaning of the coefficient.** $c_e$ is a current *density* normal to the edge (A/m). The total current crossing the edge is
$$I_e=c_e\,l .$$
This is the factor I forgot in my first delta-gap implementation (see Validation).
4. **Support** is two triangles, so each triangle belongs to at most 3 basis functions. `perTri[t]` stores $(\text{basis index},\ \text{local vertex }a,\ \sigma)$ for each.

![Which edges get a basis function](Images/DiscretisationBasisOnMesh.svg)

*Left: on the 3 × 2 `rectGrid`, the 13 interior edges (blue, numbered in the order `RwgBasis` creates them) each get one function; the 10 boundary edges (grey) get none. Right: the support of basis 5, and the `perTri` list of its $T^+$, which shows that each triangle takes part in up to three basis functions, one per edge.*

Boundary edges (one owner) get **no** basis function, which gives zero normal current at a free edge: the correct physics for an open PEC sheet or a plate edge.

### Local vertex convention

Local vertex $k$ of triangle `tri` is the vertex **opposite** the edge `(tri[(k+1)%3], tri[(k+2)%3])`. Edge keys are sorted node pairs; each key collects `(triangle, k)` owners.

## 3. Galerkin testing

Expand $\mathbf J\approx\sum_n c_n\mathbf f_n$ and test with $\mathbf f_m$. The EFIE becomes $\sum_n Z_{mn}c_n=V_m$.

"Testing" means: we cannot make $\hat n\times\mathbf E=0$ hold at every point with finitely many unknowns, so we require instead that the residual field has zero weighted average $\int\mathbf f_m\cdot\mathbf E\,dS=0$ against each of the $N$ basis functions. That gives $N$ equations for $N$ unknowns. Using the same functions for testing as for expansion (Galerkin) makes the exact $Z$ symmetric (the computed one up to quadrature error, see Physics §5), and it lets the integration by parts of Physics §5 move one derivative onto the test function, so no derivative of $G$ is needed in $Z$ or $Y$.

For one triangle pair $(p,q)$ and local vertices $(a,b)$ define three **local integrals**, the only expensive quantities:

$$V^{\rm loc}_{pq,ab}=\int_{T_p}\!\int_{T_q}(\mathbf r-\mathbf v_a)\cdot(\mathbf r'-\mathbf v_b)\,G\,dS'dS,\qquad
S^{\rm loc}_{pq}=\int_{T_p}\!\int_{T_q}G\,dS'dS,$$

$$K^{\rm loc}_{pq,ab}=\int_{T_p}\!\int_{T_q}(\mathbf r-\mathbf v_a)\cdot\big[g_k(R)\,\mathbf R\times(\mathbf r'-\mathbf v_b)\big]\,dS'dS,\qquad\mathbf R=\mathbf r-\mathbf r'.$$

For basis function $m$ (triangle $p$ on side $s$, local vertex $a$, sign $\sigma_s$) and $n$ (triangle $q$ on side $t$, local vertex $b$, sign $\sigma_t$):

$$Z_{mn}=\sum_{s,t}\frac{\sigma_s\sigma_t\,l_m l_n}{A_pA_q}\Big[\frac{j\omega\mu}{4}V^{\rm loc}_{pq,ab}-\frac{j}{\omega\varepsilon}S^{\rm loc}_{pq}\Big],\qquad
K_{mn}=\sum_{s,t}\frac{\sigma_s\sigma_t\,l_m l_n}{A_pA_q}\cdot\frac14K^{\rm loc}_{pq,ab}.$$

The factor $\tfrac14$ comes from $\frac{1}{2A_p}\cdot\frac{1}{2A_q}$ of the two vector bases. The scalar term has $\frac{l}{A_p}\cdot\frac{l}{A_q}$ from the two divergences, hence no $\tfrac14$. $Y$ is $Z$ with $\mu\leftrightarrow\varepsilon$.

![Assembly: triangle-pair integrals scattered into the matrix](Images/DiscretisationAssembly.svg)

*A triangle pair $(p,q)$ contributes to every basis pair $(m,n)$ with $m$ living on $T_p$ and $n$ living on $T_q$: up to $3\times3=9$ matrix entries. Only the local vertex indices $a,b$ and the signs $\sigma$ differ between those nine contributions, so the double integrals are computed once per pair and reused.*

**Design consequence.** The code computes $V^{\rm loc},S^{\rm loc},K^{\rm loc}$ on triangle pairs ($T^2$ entries, independent of the basis), then **scatters** them into the $N\times N$ matrix. Each pair is integrated once, not once per basis pair. This is `assemble(...)` (vectorised fancy indexing in Python, parallel over rows in Rust).

## 4. Junction edges (three owners)

When a probe meets a plate, the edge along the junction is shared by 3 triangles (two in the plate, one in the probe). A single RWG cannot represent a current that splits into two. The code creates **two** functions:

$$\text{owners}=[T_0,T_1,T_2]\ \longrightarrow\ \text{basis}(T_0\!\to\!T_1),\ \text{basis}(T_0\!\to\!T_2).$$

![Junction edge with three owners](Images/DiscretisationJunction.svg)

*A probe strip (green) welded onto a plate (orange). The red junction edge has three owner triangles. `RwgBasis` creates one function from the left plate triangle $T_0$ into the right plate triangle, and one from $T_0$ up into the probe. Any combination of the two can split the current that arrives from $T_0$ between the plate and the probe.*

Both have $T_0$ as $T^+$ and the same edge geometry. Flux conservation holds automatically (current entering through $T_0$ leaves through $T_1$ and $T_2$), and the number of independent junction functions is $\text{owners}-1=2$, the standard Kirchhoff count.

Edges with **more than 3** owners are ignored (not needed here).

## 5. Unknown ordering

| System | Unknown vector |
|---|---|
| EFIE (PEC only) | $[c_1\ \dots\ c_N]$ |
| PMCHWT (dielectric) | $[\mathbf J_1\dots\mathbf J_N,\ \mathbf M_1\dots\mathbf M_N]$ (same RWG for $\mathbf J$ and $\mathbf M$) |
| Coupled | $[\mathbf J$ on all $N$ edges, $\mathbf M$ on the $N_L$ lens edges$]$; an edge is a lens edge if its $T^+$ is a lens triangle |

Block matrices follow Physics §6 and §8.

## 6. Excitation vectors

* **Plane wave:** $V_m=\int\mathbf f_m\cdot\mathbf E^{\rm inc}dS$, by quadrature on the two triangles of $m$:
$$V_m=\sum_{\text{sides}}\sigma\,\frac{l}{2A}\sum_{q}w_qA\,(\mathbf r_q-\mathbf v_a)\cdot\mathbf e_0\;e^{-jk\hat k\cdot\mathbf r_q}.$$
The $\mathbf H$ row uses $\mathbf H^{\rm inc}=(\hat k\times\mathbf e_0)/\eta_0$ in place of $\mathbf e_0$.
* **Delta gap:** $V_m=s_mVl_m$ on gap edges, zero elsewhere.

## 7. Mesh density rules of thumb

* At least 10 edges per wavelength in each medium; in the dielectric $\lambda_d=\lambda_0/\sqrt{\varepsilon_r\mu_r}$.
* The 3–5 % errors seen on a 480-unknown sphere ($ka=1$) are *discretisation* error, not bugs: see the convergence tables in Validation.
* Thin features (a probe, a substrate edge) need cell sizes matched to the feature, not only to $\lambda$.
