//! Coupled PEC (EFIE) + homogeneous dielectric (PMCHWT) system on one RWG mesh; port of Python/Bem/Coupled.py.
//! Unknowns: J on every edge, then M on dielectric edges. PEC and dielectric bodies must not share nodes.
use crate::Efie::*;
use crate::Mesh::Mesh;
use crate::Pmchwt::*;
use crate::Quadrature::*;
use crate::Rwg::RwgBasis;
use crate::Vec3::*;
use nalgebra::DMatrix;
use num_complex::Complex64 as C;
use rayon::prelude::*;
use std::f64::consts::PI;

/// Returns the system matrix and the list L of dielectric edge indices.
pub fn fillCoupled(mesh: &Mesh, basis: &RwgBasis, freq: f64, epsR: f64, lensTri: &[bool]) -> (DMatrix<C>, Vec<usize>) {
    let w = 2.0 * PI * freq;
    let (k0, k1) = (w * (MU0 * EPS0).sqrt(), w * (MU0 * EPS0 * epsR).sqrt());
    let nTri = mesh.tris.len();
    let table = |k: f64, restrictToLens: bool| -> Vec<PairAll> {
        (0..nTri * nTri).into_par_iter().map(|i| {
            let (p, q) = (i / nTri, i % nTri);
            let bothLens = lensTri[p] && lensTri[q];
            let bothPec = !lensTri[p] && !lensTri[q];
            if restrictToLens {
                // medium 1 is only needed on lens-lens pairs
                if bothLens { pairAllOpt(mesh, p, q, k, true) } else {
                    PairAll { v: [[C::new(0.0, 0.0); 3]; 3], s: C::new(0.0, 0.0), k: [[C::new(0.0, 0.0); 3]; 3] }
                }
            } else {
                pairAllOpt(mesh, p, q, k, !bothPec)
            }
        }).collect()
    };
    let t0 = table(k0, false);
    let t1 = table(k1, true);
    let n = basis.count;
    let lens: Vec<usize> = (0..n).filter(|&m| lensTri[basis.triPlus[m]]).collect();
    let nL = lens.len();
    let (aV0, aS0, aK0) = (
        assemble(mesh, basis, |p, q, a, b| t0[p * nTri + q].v[a][b]),
        assemble(mesh, basis, |p, q, _, _| t0[p * nTri + q].s),
        assemble(mesh, basis, |p, q, a, b| t0[p * nTri + q].k[a][b]),
    );
    let (aV1, aS1, aK1) = (
        assemble(mesh, basis, |p, q, a, b| t1[p * nTri + q].v[a][b]),
        assemble(mesh, basis, |p, q, _, _| t1[p * nTri + q].s),
        assemble(mesh, basis, |p, q, a, b| t1[p * nTri + q].k[a][b]),
    );
    let z0 = |i: usize, j: usize| aV0[(i, j)] * C::new(0.0, w * MU0 / 4.0) + aS0[(i, j)] * C::new(0.0, -1.0 / (w * EPS0));
    let y0 = |i: usize, j: usize| aV0[(i, j)] * C::new(0.0, w * EPS0 / 4.0) + aS0[(i, j)] * C::new(0.0, -1.0 / (w * MU0));
    let z1 = |i: usize, j: usize| aV1[(i, j)] * C::new(0.0, w * MU0 / 4.0) + aS1[(i, j)] * C::new(0.0, -1.0 / (w * EPS0 * epsR));
    let y1 = |i: usize, j: usize| aV1[(i, j)] * C::new(0.0, w * EPS0 * epsR / 4.0) + aS1[(i, j)] * C::new(0.0, -1.0 / (w * MU0));
    let mut a = DMatrix::<C>::zeros(n + nL, n + nL);
    for i in 0..n {
        for j in 0..n { a[(i, j)] = z0(i, j); }
        for (jj, &lj) in lens.iter().enumerate() { a[(i, n + jj)] = aK0[(i, lj)] * 0.25; }
    }
    for (ii, &li) in lens.iter().enumerate() {
        for (jj, &lj) in lens.iter().enumerate() {
            a[(li, lj)] += z1(li, lj);
            a[(li, n + jj)] += aK1[(li, lj)] * 0.25;
            a[(n + ii, lj)] -= aK1[(li, lj)] * 0.25;
            a[(n + ii, n + jj)] = y0(li, lj) + y1(li, lj);
        }
        for j in 0..n { a[(n + ii, j)] -= aK0[(li, j)] * 0.25; }
    }
    (a, lens)
}

/// Surface current density (T,7,3) at triangle quadrature points from RWG coefficients.
pub fn currentsAtQuad(mesh: &Mesh, basis: &RwgBasis, coeffs: &[C]) -> Vec<[[C; 3]; 7]> {
    let mut out = vec![[[C::new(0.0, 0.0); 3]; 7]; mesh.tris.len()];
    for m in 0..basis.count {
        for &(t, loc, sg) in &[(basis.triPlus[m], basis.vertPlus[m], 1.0), (basis.triMinus[m], basis.vertMinus[m], -1.0)] {
            let v = mesh.triVerts(t);
            let pts = triPoints(&v);
            let sc = coeffs[m] * (sg * basis.length[m] / (2.0 * mesh.areas[t]));
            for q in 0..7 {
                let rho = sub(pts[q], v[loc]);
                for c in 0..3 { out[t][q][c] += sc * rho[c]; }
            }
        }
    }
    out
}

/// r*E_far for many directions; `coeffM` may be empty (PEC only).
pub fn farFieldGrid(mesh: &Mesh, basis: &RwgBasis, coeffJ: &[C], coeffM: &[C], freq: f64, dirs: &[V3]) -> Vec<[C; 3]> {
    let k = 2.0 * PI * freq / C0;
    let jq = currentsAtQuad(mesh, basis, coeffJ);
    let mq = if coeffM.is_empty() { None } else { Some(currentsAtQuad(mesh, basis, coeffM)) };
    let pts: Vec<[V3; 7]> = (0..mesh.tris.len()).map(|t| triPoints(&mesh.triVerts(t))).collect();
    dirs.par_iter().map(|&d| {
        let mut nJ = [C::new(0.0, 0.0); 3];
        let mut lM = [C::new(0.0, 0.0); 3];
        for t in 0..mesh.tris.len() {
            for q in 0..7 {
                let arg = k * dot(pts[t][q], d);
                let ph = C::new(arg.cos(), arg.sin()) * (TRI_WEIGHTS[q] * mesh.areas[t]);
                for c in 0..3 {
                    nJ[c] += ph * jq[t][q][c];
                    if let Some(m) = &mq { lM[c] += ph * m[t][q][c]; }
                }
            }
        }
        let nr = nJ[0] * d[0] + nJ[1] * d[1] + nJ[2] * d[2];
        let rxl = [
            lM[2] * d[1] - lM[1] * d[2],
            lM[0] * d[2] - lM[2] * d[0],
            lM[1] * d[0] - lM[0] * d[1],
        ]; // d x lM
        let pref = C::new(0.0, -k / (4.0 * PI));
        [0, 1, 2].map(|c| pref * ((nJ[c] - nr * d[c]) * ETA0 - rxl[c]))
    }).collect()
}

/// Gauss-Legendre nodes and weights on [-1, 1].
fn gaussLegendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut x, mut w) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p1, mut p2) = (1.0, 0.0);
            for j in 0..n {
                let p3 = p2;
                p2 = p1;
                p1 = ((2 * j + 1) as f64 * z * p2 - j as f64 * p3) / (j + 1) as f64;
            }
            dp = n as f64 * (z * p1 - p2) / (z * z - 1.0);
            let dz = p1 / dp;
            z -= dz;
            if dz.abs() < 1e-15 { break; }
        }
        x[i] = z;
        w[i] = 2.0 / ((1.0 - z * z) * dp * dp);
    }
    (x, w)
}

/// Total radiated power by integrating |rE|^2/(2 eta) over the sphere.
pub fn radiatedPower(mesh: &Mesh, basis: &RwgBasis, coeffJ: &[C], coeffM: &[C], freq: f64, nTheta: usize, nPhi: usize) -> f64 {
    let (x, wx) = gaussLegendre(nTheta);
    let mut dirs = Vec::new();
    let mut wgt = Vec::new();
    for i in 0..nTheta {
        let st = (1.0 - x[i] * x[i]).sqrt();
        for j in 0..nPhi {
            let ph = 2.0 * PI * j as f64 / nPhi as f64;
            dirs.push([st * ph.cos(), st * ph.sin(), x[i]]);
            wgt.push(wx[i] * 2.0 * PI / nPhi as f64);
        }
    }
    let e = farFieldGrid(mesh, basis, coeffJ, coeffM, freq, &dirs);
    e.iter().zip(&wgt).map(|(f, w)| f.iter().map(|c| c.norm_sqr()).sum::<f64>() / (2.0 * ETA0) * w).sum()
}
