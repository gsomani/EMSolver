#![allow(non_snake_case)]
//! Rust counterpart of Python/Validation/PlateDipole.py (free-space strip dipole, 300 MHz).
use nalgebra::DVector;
use std::f64::consts::PI;
use EmSolver::{Efie::*, FarField::*, Feed::*, Mesh::rectPlate, Rwg::RwgBasis};

fn main() {
    let freq = 300e6;
    let lam = C0 / freq;
    for lenFrac in [0.45, 0.47, 0.49] {
        let mesh = rectPlate(lenFrac * lam, 0.02 * lam, 20, 1, [0.0; 3]);
        let basis = RwgBasis::new(&mesh);
        let z = fillZ(&mesh, &basis, freq, 1.0);
        let (gapIdx, gapSigns) = findGapEdges(&mesh, &basis, 0.0, 1e-9);
        let rhs = deltaGapRhs(&basis, &gapIdx, &gapSigns, 1.0);
        let coeffs = z.lu().solve(&DVector::from_vec(rhs)).expect("singular");
        let (zin, current) = inputImpedance(coeffs.as_slice(), &basis, &gapIdx, &gapSigns, 1.0);
        let power = 0.5 * current.re;
        let mut maxGain = 0.0f64;
        for i in 0..19 {
            let t = PI * i as f64 / 18.0;
            let amp = farFieldAmplitude(&mesh, &basis, coeffs.as_slice(), freq, [t.sin(), 0.0, t.cos()]);
            maxGain = maxGain.max(gain(&amp, power));
        }
        println!("L={:.2} lambda  N={}  Zin={:.1}{:+.1}j ohm  gain(max over xz-cut)={:.2} dBi",
                 lenFrac, basis.count, zin.re, zin.im, 10.0 * maxGain.log10());
    }
}
