#![allow(non_snake_case)]
//! Rust counterpart of Python/Validation/PecSphereRcs.py. Usage: PecSphereRcs [ka] [subdiv...]
use nalgebra::DVector;
use std::f64::consts::PI;
use std::time::Instant;
use EmSolver::{Efie::*, FarField::*, Mesh::icoSphere, Rwg::RwgBasis};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let ka: f64 = args.get(1).map_or(1.0, |s| s.parse().unwrap());
    let subs: Vec<usize> = if args.len() > 2 { args[2..].iter().map(|s| s.parse().unwrap()).collect() } else { vec![1, 2] };
    let freq = ka * C0 / (2.0 * PI);
    for sub in subs {
        let t0 = Instant::now();
        let mesh = icoSphere(1.0, sub);
        let basis = RwgBasis::new(&mesh);
        let z = fillZ(&mesh, &basis, freq, 1.0);
        let tFill = t0.elapsed().as_secs_f64();
        let kHat = [0.0, 0.0, -1.0];
        let rhs = planeWaveRhs(&mesh, &basis, freq, [1.0, 0.0, 0.0], kHat);
        let coeffs = z.lu().solve(&DVector::from_vec(rhs)).expect("singular matrix");
        let rHat = [0.0, 0.0, 1.0];
        let sigma = rcs(&farFieldAmplitude(&mesh, &basis, coeffs.as_slice(), freq, rHat), 1.0);
        println!("subdiv={} N={}: sigma/(pi a^2) = {:.4}  (fill {:.2}s, total {:.2}s)",
                 sub, basis.count, sigma / PI, tFill, t0.elapsed().as_secs_f64());
    }
}
