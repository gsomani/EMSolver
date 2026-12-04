//! Delta-gap voltage feed and input impedance.
use crate::Mesh::Mesh;
use crate::Rwg::RwgBasis;
use num_complex::Complex64 as C;

/// Basis edges lying on the line x = xGap and running along y.
/// Returns (indices, signs); sign = +1 if the reference current (T+ -> T-) points along +x.
pub fn findGapEdges(mesh: &Mesh, basis: &RwgBasis, xGap: f64, tol: f64) -> (Vec<usize>, Vec<f64>) {
    let (mut idx, mut signs) = (Vec::new(), Vec::new());
    for n in 0..basis.count {
        let (tp, tm) = (basis.triPlus[n], basis.triMinus[n]);
        let shared: Vec<usize> = mesh.tris[tp].iter().filter(|v| mesh.tris[tm].contains(v)).copied().collect();
        if shared.len() != 2 { continue; }
        let (p0, p1) = (mesh.nodes[shared[0]], mesh.nodes[shared[1]]);
        if (p0[0] - xGap).abs() < tol && (p1[0] - xGap).abs() < tol && (p0[1] - p1[1]).abs() > tol {
            idx.push(n);
            signs.push(if mesh.centroids[tm][0] - mesh.centroids[tp][0] > 0.0 { 1.0 } else { -1.0 });
        }
    }
    (idx, signs)
}

/// Right-hand side for a delta-gap: int f.E = V * l (normal component of f is 1 on its edge).
pub fn deltaGapRhs(basis: &RwgBasis, gapIdx: &[usize], gapSigns: &[f64], voltage: f64) -> Vec<C> {
    let mut rhs = vec![C::new(0.0, 0.0); basis.count];
    for (i, &m) in gapIdx.iter().enumerate() {
        rhs[m] = C::new(gapSigns[i] * voltage * basis.length[m], 0.0);
    }
    rhs
}

/// (Zin, current): coefficient x edge length = current crossing the edge.
pub fn inputImpedance(coeffs: &[C], basis: &RwgBasis, gapIdx: &[usize], gapSigns: &[f64], voltage: f64) -> (C, C) {
    let mut current = C::new(0.0, 0.0);
    for (i, &m) in gapIdx.iter().enumerate() {
        current += coeffs[m] * (gapSigns[i] * basis.length[m]);
    }
    (C::new(voltage, 0.0) / current, current)
}
