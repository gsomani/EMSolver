//! PEC EFIE impedance matrix with RWG basis (Galerkin), e^{+j w t} convention.
//! Mirrors Python/Bem/Efie.py: singularity extraction for near pairs (Wilton et al. 1984).
use crate::Mesh::Mesh;
use crate::Quadrature::*;
use crate::Rwg::RwgBasis;
use crate::Vec3::*;
use nalgebra::DMatrix;
use num_complex::Complex64 as C;
use rayon::prelude::*;
use std::f64::consts::PI;

pub const C0: f64 = 299792458.0;
pub const MU0: f64 = 4e-7 * PI;
pub const EPS0: f64 = 1.0 / (MU0 * C0 * C0);
pub const ETA0: f64 = MU0 * C0;

fn expMinusJ(x: f64) -> C { C::new(x.cos(), -x.sin()) }

fn logSafe(rpl: f64, lp: f64, rm: f64, lm: f64) -> f64 {
    if lp < 0.0 && lm < 0.0 {
        return ((rm - lm) / (rpl - lp)).ln();
    }
    let num = if lp < 0.0 { rpl - lp } else { rpl + lp };
    let den = if lm < 0.0 { rm - lm } else { rm + lm };
    if num > 0.0 && den > 0.0 { (num / den).ln() } else { 0.0 }
}

/// (int 1/R dS', int (r'-r)/R dS') over a triangle for observation point r.
pub fn analyticPotentials(r: V3, verts: &[V3; 3], normal: V3) -> (f64, V3) {
    let d = dot(sub(r, verts[0]), normal);
    let rp = sub(r, scale(normal, d));
    let mut i1 = 0.0;
    let mut ivec = [0.0; 3];
    for k in 0..3 {
        let (a, b) = (verts[k], verts[(k + 1) % 3]);
        let edge = sub(b, a);
        let le = norm(edge);
        let t = scale(edge, 1.0 / le);
        let u = cross(t, normal);
        let p0 = dot(sub(a, rp), u);
        let lm = dot(sub(a, rp), t);
        let lp = dot(sub(b, rp), t);
        let rm = norm(sub(r, a));
        let rpl = norm(sub(r, b));
        let r0sq = p0 * p0 + d * d;
        let ad = d.abs();
        let logTerm = if (rpl + lp) > 1e-300 && (rm + lm) > 1e-300 {
            ((rpl + lp) / (rm + lm)).ln()
        } else {
            logSafe(rpl, lp, rm, lm)
        };
        i1 += p0 * logTerm;
        if ad > 1e-14 * le {
            i1 -= ad * ((p0 * lp).atan2(r0sq + ad * rpl) - (p0 * lm).atan2(r0sq + ad * rm));
        }
        ivec = add(ivec, scale(u, 0.5 * (r0sq * logTerm + lp * rpl - lm * rm)));
    }
    ivec = sub(ivec, scale(normal, d * i1));
    (i1, ivec)
}

/// (exp(-jkR) - 1)/(4 pi R), finite at R = 0.
fn smoothKernel(r: f64, k: f64) -> C {
    if r < 1e-12 {
        C::new(0.0, -k / (4.0 * PI))
    } else {
        (expMinusJ(k * r) - C::new(1.0, 0.0)) / (4.0 * PI * r)
    }
}

#[derive(Clone, Copy)]
pub struct PairLocal {
    pub v: [[C; 3]; 3],
    pub s: C,
}

/// Local integrals over triangle pair (p observation, q source):
/// V[a][b] = int int (r-v_a).(r'-v_b) G,  S = int int G  (G includes 1/4pi).
pub fn pairLocal(mesh: &Mesh, p: usize, q: usize, k: f64, near: bool) -> PairLocal {
    let (vp, vq) = (mesh.triVerts(p), mesh.triVerts(q));
    let (rp, rq) = (triPoints(&vp), triPoints(&vq));
    let (ap, aq) = (mesh.areas[p], mesh.areas[q]);
    let zero = C::new(0.0, 0.0);
    let mut out = PairLocal { v: [[zero; 3]; 3], s: zero };
    if !near {
        for i in 0..7 {
            for j in 0..7 {
                let rr = norm(sub(rp[i], rq[j]));
                let w = expMinusJ(k * rr) / (4.0 * PI * rr) * (TRI_WEIGHTS[i] * ap * TRI_WEIGHTS[j] * aq);
                out.s += w;
                for a in 0..3 {
                    let da = sub(rp[i], vp[a]);
                    for b in 0..3 {
                        out.v[a][b] += w * dot(da, sub(rq[j], vq[b]));
                    }
                }
            }
        }
        return out;
    }
    let nq = mesh.normals[q];
    for i in 0..7 {
        let r = rp[i];
        let wi = TRI_WEIGHTS[i] * ap;
        let gs: Vec<C> = (0..7).map(|j| smoothKernel(norm(sub(r, rq[j])), k)).collect();
        let (i1, ivec) = analyticPotentials(r, &vq, nq);
        let mut scal = C::new(i1 / (4.0 * PI), 0.0);
        for j in 0..7 {
            scal += gs[j] * (TRI_WEIGHTS[j] * aq);
        }
        out.s += scal * wi;
        for b in 0..3 {
            let mut vecB = [zero; 3];
            for j in 0..7 {
                let w = gs[j] * (TRI_WEIGHTS[j] * aq);
                let d = sub(rq[j], vq[b]);
                for c in 0..3 { vecB[c] += w * d[c]; }
            }
            let extra = scale(add(ivec, scale(sub(r, vq[b]), i1)), 1.0 / (4.0 * PI));
            for c in 0..3 { vecB[c] += extra[c]; }
            for a in 0..3 {
                let da = sub(r, vp[a]);
                out.v[a][b] += (vecB[0] * da[0] + vecB[1] * da[1] + vecB[2] * da[2]) * wi;
            }
        }
    }
    out
}

/// Dense EFIE matrix. Pair (p,q) is "near" if p==q or centroid distance < 3*nearFactor*(h_p+h_q), h = sqrt(area).
pub fn fillZ(mesh: &Mesh, basis: &RwgBasis, freq: f64, nearFactor: f64) -> DMatrix<C> {
    let w = 2.0 * PI * freq;
    let k = w / C0;
    let nTri = mesh.tris.len();
    let radii: Vec<f64> = mesh.areas.iter().map(|a| a.sqrt()).collect();
    let local: Vec<Vec<PairLocal>> = (0..nTri)
        .into_par_iter()
        .map(|p| {
            (0..nTri)
                .map(|q| {
                    let d = norm(sub(mesh.centroids[p], mesh.centroids[q]));
                    let near = p == q || d < 3.0 * nearFactor * (radii[p] + radii[q]);
                    pairLocal(mesh, p, q, k, near)
                })
                .collect()
        })
        .collect();
    let n = basis.count;
    let cv = C::new(0.0, w * MU0 / 4.0);
    let cs = C::new(0.0, -1.0 / (w * EPS0));
    let rows: Vec<Vec<C>> = (0..n)
        .into_par_iter()
        .map(|m| {
            let mut row = vec![C::new(0.0, 0.0); n];
            let sidesM = [(basis.triPlus[m], basis.vertPlus[m], 1.0), (basis.triMinus[m], basis.vertMinus[m], -1.0)];
            for nn in 0..n {
                let sidesN = [(basis.triPlus[nn], basis.vertPlus[nn], 1.0), (basis.triMinus[nn], basis.vertMinus[nn], -1.0)];
                let mut acc = C::new(0.0, 0.0);
                for &(p, a, sm) in &sidesM {
                    for &(q, b, sn) in &sidesN {
                        let c = sm * sn * basis.length[m] * basis.length[nn] / (mesh.areas[p] * mesh.areas[q]);
                        let l = &local[p][q];
                        acc += (cv * l.v[a][b] + cs * l.s) * c;
                    }
                }
                row[nn] = acc;
            }
            row
        })
        .collect();
    DMatrix::from_fn(n, n, |i, j| rows[i][j])
}

/// V_m = int f_m . E_inc dS for E_inc = eInc * exp(-j k kHat.r).
pub fn planeWaveRhs(mesh: &Mesh, basis: &RwgBasis, freq: f64, eInc: V3, kHat: V3) -> Vec<C> {
    let k = 2.0 * PI * freq / C0;
    let mut rhs = vec![C::new(0.0, 0.0); basis.count];
    for t in 0..mesh.tris.len() {
        let v = mesh.triVerts(t);
        let pts = triPoints(&v);
        for &(m, a, s) in &basis.perTri[t] {
            let mut acc = C::new(0.0, 0.0);
            for q in 0..7 {
                let ph = expMinusJ(k * dot(pts[q], kHat)) * (TRI_WEIGHTS[q] * mesh.areas[t]);
                let f = scale(sub(pts[q], v[a]), s * basis.length[m] / (2.0 * mesh.areas[t]));
                acc += ph * dot(f, eInc);
            }
            rhs[m] += acc;
        }
    }
    rhs
}
