#![allow(non_snake_case)]
//! Rust counterpart of Python/Validation/AirPatchLens.py. Usage: AirPatchLens [freqMHz]
//! Air-substrate probe-fed patch over a finite ground plate with a separate dielectric sphere lens.
use nalgebra::DVector;
use num_complex::Complex64 as C;
use std::f64::consts::PI;
use std::time::Instant;
use EmSolver::{Coupled::*, Efie::*, Mesh::*, Rwg::RwgBasis};

const H: f64 = 0.05;
const X0: f64 = -0.1;

fn buildMesh(withLens: bool) -> (Mesh, Vec<bool>) {
    let patch = rectGrid([-0.2, -0.15, H], [0.4, 0.0, 0.0], [0.0, 0.3, 0.0], 8, 6);
    let ground = rectGrid([-0.25, -0.2, 0.0], [0.5, 0.0, 0.0], [0.0, 0.4, 0.0], 10, 8);
    let probe = rectGrid([X0, 0.0, 0.0], [0.0, 0.0, H], [0.0, 0.05, 0.0], 2, 1);
    let mut parts = vec![patch, ground, probe];
    if withLens {
        parts.push(translate(&icoSphere(0.3, 1), [0.0, 0.0, H + 0.1 + 0.3]));
    }
    let (mesh, owner) = mergeMeshes(&parts, 1e-9);
    let lens = owner.iter().map(|&o| o == 3).collect();
    (mesh, lens)
}

fn gapEdges(mesh: &Mesh, basis: &RwgBasis) -> (Vec<usize>, Vec<f64>) {
    let (mut idx, mut sg) = (Vec::new(), Vec::new());
    for n in 0..basis.count {
        let (tp, tm) = (basis.triPlus[n], basis.triMinus[n]);
        let shared: Vec<usize> = mesh.tris[tp].iter().filter(|v| mesh.tris[tm].contains(v)).copied().collect();
        if shared.len() != 2 { continue; }
        let (p0, p1) = (mesh.nodes[shared[0]], mesh.nodes[shared[1]]);
        if (p0[2] - H / 2.0).abs() < 1e-9 && (p1[2] - H / 2.0).abs() < 1e-9 && (p0[0] - X0).abs() < 1e-9 && (p1[0] - X0).abs() < 1e-9 {
            idx.push(n);
            sg.push(if mesh.centroids[tm][2] > mesh.centroids[tp][2] { 1.0 } else { -1.0 });
        }
    }
    (idx, sg)
}

fn run(epsR: f64, withLens: bool, freq: f64) {
    let t0 = Instant::now();
    let (mesh, lensTri) = buildMesh(withLens);
    let basis = RwgBasis::new(&mesh);
    let (a, lens) = fillCoupled(&mesh, &basis, freq, epsR, &lensTri);
    let tFill = t0.elapsed().as_secs_f64();
    let n = basis.count;
    let (gi, gs) = gapEdges(&mesh, &basis);
    let mut rhs = vec![C::new(0.0, 0.0); a.nrows()];
    for (i, &m) in gi.iter().enumerate() { rhs[m] = C::new(gs[i] * basis.length[m], 0.0); }
    let x = a.lu().solve(&DVector::from_vec(rhs)).expect("singular");
    let mut current = C::new(0.0, 0.0);
    for (i, &m) in gi.iter().enumerate() { current += x[m] * (gs[i] * basis.length[m]); }
    let zin = C::new(1.0, 0.0) / current;
    let pin = 0.5 * current.re;
    let cj = &x.as_slice()[..n];
    let mut mFull = Vec::new();
    if !lens.is_empty() {
        mFull = vec![C::new(0.0, 0.0); n];
        for (jj, &l) in lens.iter().enumerate() { mFull[l] = x[n + jj]; }
    }
    let prad = radiatedPower(&mesh, &basis, cj, &mFull, freq, 24, 48);
    let e = farFieldGrid(&mesh, &basis, cj, &mFull, freq, &[[0.0, 0.0, 1.0]]);
    let gz = 4.0 * PI * e[0].iter().map(|c| c.norm_sqr()).sum::<f64>() / (2.0 * ETA0) / pin;
    println!("f={:.0}MHz epsR={:<4} lens={:<5} tris={} N={} Zin={:.2}{:+.2}j  Prad/Pin={:.3}  gain(+z)={:.2} dBi  (fill {:.2}s, total {:.2}s)",
             freq / 1e6, epsR, withLens, mesh.tris.len(), n, zin.re, zin.im, prad / pin, 10.0 * gz.log10(), tFill, t0.elapsed().as_secs_f64());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let freq = args.get(1).map_or(300e6, |s| s.parse::<f64>().unwrap() * 1e6);
    run(1.0, false, freq);
    run(1.0, true, freq);
    run(2.5, true, freq);
}
