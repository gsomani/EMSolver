#![allow(non_snake_case)]
//! Rust counterpart of Python/Validation/DielectricSphereRcs.py. Usage: DielectricSphereRcs [ka] [epsR] [subdiv...]
use nalgebra::DVector;
use std::f64::consts::PI;
use std::time::Instant;
use EmSolver::{Efie::*, FarField::rcs, Mesh::icoSphere, Pmchwt::*, Rwg::RwgBasis};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let ka: f64 = args.get(1).map_or(1.0, |s| s.parse().unwrap());
    let epsR: f64 = args.get(2).map_or(4.0, |s| s.parse().unwrap());
    let subs: Vec<usize> = if args.len() > 3 { args[3..].iter().map(|s| s.parse().unwrap()).collect() } else { vec![1, 2] };
    let freq = ka * C0 / (2.0 * PI);
    let reference = mieMonostatic(ka, epsR.sqrt());
    let kHat = [0.0, 0.0, 1.0];
    let eInc = [1.0, 0.0, 0.0];
    let hInc = [0.0, 1.0 / ETA0, 0.0]; // kHat x eInc / eta
    for sub in subs {
        let t0 = Instant::now();
        let mesh = icoSphere(1.0, sub);
        let basis = RwgBasis::new(&mesh);
        let a = fillPmchwt(&mesh, &basis, freq, epsR, 1.0);
        let tFill = t0.elapsed().as_secs_f64();
        let n = basis.count;
        let mut rhs = planeWaveRhs(&mesh, &basis, freq, eInc, kHat);
        rhs.extend(planeWaveRhs(&mesh, &basis, freq, hInc, kHat));
        let x = a.lu().solve(&DVector::from_vec(rhs)).expect("singular");
        let rHat = [0.0, 0.0, -1.0];
        let sigma = rcs(&farFieldAmplitudeJM(&mesh, &basis, &x.as_slice()[..n], &x.as_slice()[n..], freq, rHat), 1.0);
        println!("subdiv={} N={}: sigma/(pi a^2) = {:.4}   Mie = {:.4}  (fill {:.2}s, total {:.2}s)",
                 sub, n, sigma / PI, reference, tFill, t0.elapsed().as_secs_f64());
    }
}
