//! Far field, RCS and gain from RWG surface-current coefficients.
use crate::Efie::*;
use crate::Mesh::Mesh;
use crate::Quadrature::*;
use crate::Rwg::RwgBasis;
use crate::Vec3::*;
use num_complex::Complex64 as C;
use std::f64::consts::PI;

/// r*E_far (V) for unit direction rHat.
pub fn farFieldAmplitude(mesh: &Mesh, basis: &RwgBasis, coeffs: &[C], freq: f64, rHat: V3) -> [C; 3] {
    let w = 2.0 * PI * freq;
    let k = w / C0;
    let mut n = [C::new(0.0, 0.0); 3];
    for t in 0..mesh.tris.len() {
        let v = mesh.triVerts(t);
        let pts = triPoints(&v);
        for &(m, a, s) in &basis.perTri[t] {
            for q in 0..7 {
                let arg = k * dot(pts[q], rHat);
                let ph = C::new(arg.cos(), arg.sin()) * (TRI_WEIGHTS[q] * mesh.areas[t]) * coeffs[m];
                let f = scale(sub(pts[q], v[a]), s * basis.length[m] / (2.0 * mesh.areas[t]));
                for c in 0..3 { n[c] += ph * f[c]; }
            }
        }
    }
    let nr = n[0] * rHat[0] + n[1] * rHat[1] + n[2] * rHat[2];
    let pref = C::new(0.0, -w * MU0 / (4.0 * PI));
    [0, 1, 2].map(|c| pref * (n[c] - nr * rHat[c]))
}

pub fn rcs(farAmp: &[C; 3], eIncMag: f64) -> f64 {
    4.0 * PI * farAmp.iter().map(|c| c.norm_sqr()).sum::<f64>() / (eIncMag * eIncMag)
}

/// Gain (linear) = 4 pi U / P_in, U = |rE|^2 / (2 eta).
pub fn gain(farAmp: &[C; 3], inputPower: f64) -> f64 {
    4.0 * PI * farAmp.iter().map(|c| c.norm_sqr()).sum::<f64>() / (2.0 * ETA0) / inputPower
}
