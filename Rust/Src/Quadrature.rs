//! Radon 7-point degree-5 triangle rule (barycentric coordinates, weights sum to 1).

const A2: f64 = 0.101286507323456;
const B2: f64 = 0.797426985353087;
const A3: f64 = 0.470142064105115;
const B3: f64 = 0.059715871789770;
const W2: f64 = 0.125939180544827;
const W3: f64 = 0.132394152788506;

pub const TRI_BARY: [[f64; 3]; 7] = [
    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    [A2, A2, B2], [A2, B2, A2], [B2, A2, A2],
    [A3, A3, B3], [A3, B3, A3], [B3, A3, A3],
];
pub const TRI_WEIGHTS: [f64; 7] = [0.225, W2, W2, W2, W3, W3, W3];

use crate::Vec3::V3;

/// Physical quadrature points for a triangle with vertices `v`.
pub fn triPoints(v: &[V3; 3]) -> [V3; 7] {
    let mut out = [[0.0; 3]; 7];
    for (i, b) in TRI_BARY.iter().enumerate() {
        for d in 0..3 {
            out[i][d] = b[0] * v[0][d] + b[1] * v[1][d] + b[2] * v[2][d];
        }
    }
    out
}
