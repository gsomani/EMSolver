//! PMCHWT formulation for a homogeneous dielectric body (e^{+j w t}); port of Python/Bem/Pmchwt.py.
//!
//! Unknowns J = n x H, M = -n x E (n outward), both in RWG:
//!     [ Z0+Z1    K0+K1 ] [J]   [ <f,E_inc> ]
//!     [-(K0+K1)  Y0+Y1 ] [M] = [ <f,H_inc> ]
use crate::Efie::*;
use crate::Mesh::Mesh;
use crate::Quadrature::*;
use crate::Rwg::RwgBasis;
use crate::Vec3::*;
use nalgebra::DMatrix;
use num_complex::Complex64 as C;
use rayon::prelude::*;
use std::f64::consts::PI;

type M33 = [[C; 3]; 3];

#[derive(Clone, Copy)]
pub struct PairAll {
    pub v: M33,
    pub s: C,
    pub k: M33,
}

fn zero33() -> M33 { [[C::new(0.0, 0.0); 3]; 3] }

/// grad G = gradKernel * (r - r').
fn gradKernel(r: f64, k: f64) -> C {
    -(C::new(1.0, k * r)) * C::new((k * r).cos(), -(k * r).sin()) / (4.0 * PI * r * r * r)
}

/// K local integral for a near, non-identical pair: adaptive subdivision of the source triangle.
pub fn nearK(mesh: &Mesh, p: usize, q: usize, k: f64, maxDepth: usize) -> M33 {
    let mut kloc = zero33();
    if p == q {
        return kloc; // planar triangle: R x f is normal to the surface -> 0 against tangential f_m
    }
    let (vp, vq) = (mesh.triVerts(p), mesh.triVerts(q));
    let rp = triPoints(&vp);
    for i in 0..7 {
        let r = rp[i];
        let wp = TRI_WEIGHTS[i] * mesh.areas[p];
        let mut vecs = [[C::new(0.0, 0.0); 3]; 3]; // vecs[b] = int gk (R x (r' - v_b))
        let mut stack: Vec<([V3; 3], usize)> = vec![(vq, 0)];
        while let Some((s, depth)) = stack.pop() {
            let cen = scale(add(add(s[0], s[1]), s[2]), 1.0 / 3.0);
            let size = norm(sub(s[1], s[0])).max(norm(sub(s[2], s[1]))).max(norm(sub(s[0], s[2])));
            if size > 0.5 * norm(sub(r, cen)) && depth < maxDepth {
                let m01 = scale(add(s[0], s[1]), 0.5);
                let m12 = scale(add(s[1], s[2]), 0.5);
                let m20 = scale(add(s[2], s[0]), 0.5);
                stack.push(([s[0], m01, m20], depth + 1));
                stack.push(([m01, s[1], m12], depth + 1));
                stack.push(([m20, m12, s[2]], depth + 1));
                stack.push(([m01, m12, m20], depth + 1));
                continue;
            }
            let area = 0.5 * norm(cross(sub(s[1], s[0]), sub(s[2], s[0])));
            let x = triPoints(&s);
            for j in 0..7 {
                let rv = sub(r, x[j]);
                let w = gradKernel(norm(rv), k) * (TRI_WEIGHTS[j] * area);
                for b in 0..3 {
                    let c = cross(rv, sub(x[j], vq[b]));
                    for d in 0..3 { vecs[b][d] += w * c[d]; }
                }
            }
        }
        for a in 0..3 {
            let da = sub(r, vp[a]);
            for b in 0..3 {
                kloc[a][b] += (vecs[b][0] * da[0] + vecs[b][1] * da[1] + vecs[b][2] * da[2]) * wp;
            }
        }
    }
    kloc
}

pub fn isNear(mesh: &Mesh, p: usize, q: usize, factor: f64) -> bool {
    let (hp, hq) = (mesh.areas[p].sqrt(), mesh.areas[q].sqrt());
    p == q || norm(sub(mesh.centroids[p], mesh.centroids[q])) < factor * (hp + hq)
}

/// V, S and K local integrals over pair (p, q) in a medium with wavenumber k.
pub fn pairAll(mesh: &Mesh, p: usize, q: usize, k: f64) -> PairAll {
    pairAllOpt(mesh, p, q, k, true)
}

/// As `pairAll`, but with `needK = false` the K integrals are skipped (left zero).
pub fn pairAllOpt(mesh: &Mesh, p: usize, q: usize, k: f64, needK: bool) -> PairAll {
    if isNear(mesh, p, q, 1.5) {
        let l = pairLocal(mesh, p, q, k, true);
        let kk = if needK { nearK(mesh, p, q, k, 7) } else { zero33() };
        return PairAll { v: l.v, s: l.s, k: kk };
    }
    let l = pairLocal(mesh, p, q, k, false);
    let (vp, vq) = (mesh.triVerts(p), mesh.triVerts(q));
    let (rp, rq) = (triPoints(&vp), triPoints(&vq));
    let mut kloc = zero33();
    if !needK {
        return PairAll { v: l.v, s: l.s, k: kloc };
    }
    for i in 0..7 {
        for j in 0..7 {
            let rv = sub(rp[i], rq[j]);
            let w = gradKernel(norm(rv), k) * (TRI_WEIGHTS[i] * mesh.areas[p] * TRI_WEIGHTS[j] * mesh.areas[q]);
            for b in 0..3 {
                let c = cross(rv, sub(rq[j], vq[b]));
                for a in 0..3 {
                    kloc[a][b] += w * dot(sub(rp[i], vp[a]), c);
                }
            }
        }
    }
    PairAll { v: l.v, s: l.s, k: kloc }
}

/// sum over sides s,t of sgn_s sgn_t l_m l_n / (A_p A_q) * loc(p, q, a, b).
pub fn assemble<F: Fn(usize, usize, usize, usize) -> C + Sync>(mesh: &Mesh, basis: &RwgBasis, loc: F) -> DMatrix<C> {
    let n = basis.count;
    let rows: Vec<Vec<C>> = (0..n)
        .into_par_iter()
        .map(|m| {
            let sm = [(basis.triPlus[m], basis.vertPlus[m], 1.0), (basis.triMinus[m], basis.vertMinus[m], -1.0)];
            (0..n)
                .map(|nn| {
                    let sn = [(basis.triPlus[nn], basis.vertPlus[nn], 1.0), (basis.triMinus[nn], basis.vertMinus[nn], -1.0)];
                    let mut acc = C::new(0.0, 0.0);
                    for &(p, a, s1) in &sm {
                        for &(q, b, s2) in &sn {
                            let c = s1 * s2 * basis.length[m] * basis.length[nn] / (mesh.areas[p] * mesh.areas[q]);
                            acc += loc(p, q, a, b) * c;
                        }
                    }
                    acc
                })
                .collect()
        })
        .collect();
    DMatrix::from_fn(n, n, |i, j| rows[i][j])
}

pub fn fillPmchwt(mesh: &Mesh, basis: &RwgBasis, freq: f64, epsR: f64, muR: f64) -> DMatrix<C> {
    let w = 2.0 * PI * freq;
    let media = [(MU0, EPS0), (MU0 * muR, EPS0 * epsR)];
    let nTri = mesh.tris.len();
    let n = basis.count;
    let mut z = DMatrix::<C>::zeros(n, n);
    let mut y = DMatrix::<C>::zeros(n, n);
    let mut kt = DMatrix::<C>::zeros(n, n);
    for &(mu, eps) in &media {
        let k = w * (mu * eps).sqrt();
        let all: Vec<PairAll> = (0..nTri * nTri).into_par_iter().map(|i| pairAll(mesh, i / nTri, i % nTri, k)).collect();
        let aV = assemble(mesh, basis, |p, q, a, b| all[p * nTri + q].v[a][b]);
        let aS = assemble(mesh, basis, |p, q, _, _| all[p * nTri + q].s);
        let aK = assemble(mesh, basis, |p, q, a, b| all[p * nTri + q].k[a][b]);
        z += aV.map(|x| x * C::new(0.0, w * mu / 4.0)) + aS.map(|x| x * C::new(0.0, -1.0 / (w * eps)));
        y += aV.map(|x| x * C::new(0.0, w * eps / 4.0)) + aS.map(|x| x * C::new(0.0, -1.0 / (w * mu)));
        kt += aK.map(|x| x * 0.25);
    }
    DMatrix::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
        (true, true) => z[(i, j)],
        (true, false) => kt[(i, j - n)],
        (false, true) => -kt[(i - n, j)],
        (false, false) => y[(i - n, j - n)],
    })
}

/// r*E_far for electric (J) and magnetic (M) surface currents in free space.
pub fn farFieldAmplitudeJM(mesh: &Mesh, basis: &RwgBasis, coeffJ: &[C], coeffM: &[C], freq: f64, rHat: V3) -> [C; 3] {
    let k = 2.0 * PI * freq / C0;
    let mut nJ = [C::new(0.0, 0.0); 3];
    let mut lM = [C::new(0.0, 0.0); 3];
    for t in 0..mesh.tris.len() {
        let v = mesh.triVerts(t);
        let pts = triPoints(&v);
        for &(m, a, s) in &basis.perTri[t] {
            for q in 0..7 {
                let arg = k * dot(pts[q], rHat);
                let ph = C::new(arg.cos(), arg.sin()) * (TRI_WEIGHTS[q] * mesh.areas[t]);
                let f = scale(sub(pts[q], v[a]), s * basis.length[m] / (2.0 * mesh.areas[t]));
                for c in 0..3 {
                    nJ[c] += ph * coeffJ[m] * f[c];
                    lM[c] += ph * coeffM[m] * f[c];
                }
            }
        }
    }
    let nr = nJ[0] * rHat[0] + nJ[1] * rHat[1] + nJ[2] * rHat[2];
    let nt = [0, 1, 2].map(|c| nJ[c] - nr * rHat[c]);
    let rxl = [
        lM[2] * rHat[1] - lM[1] * rHat[2],
        lM[0] * rHat[2] - lM[2] * rHat[0],
        lM[1] * rHat[0] - lM[0] * rHat[1],
    ]; // rHat x lM
    let pref = C::new(0.0, -k / (4.0 * PI));
    [0, 1, 2].map(|c| pref * (nt[c] * ETA0 - rxl[c]))
}

/// Mie monostatic backscatter efficiency Q_back = sigma/(pi a^2) for a dielectric sphere (real index m, mu_r = 1).
pub fn mieMonostatic(x: f64, m: f64) -> f64 {
    let nmax = (x + 4.0 * x.cbrt() + 2.0) as usize;
    let y = m * x;
    let nmx = (nmax as f64).max(y).ceil() as usize + 16;
    let mut d = vec![0.0f64; nmx + 1];
    for n in (1..=nmx).rev() {
        d[n - 1] = n as f64 / y - 1.0 / (d[n] + n as f64 / y);
    }
    let (mut psi0, mut psi1) = (x.cos(), x.sin()); // psi_{-1}, psi_0
    let (mut chi0, mut chi1) = (-x.sin(), x.cos());
    let mut sum = C::new(0.0, 0.0);
    for n in 1..=nmax {
        let nf = n as f64;
        let psi = (2.0 * nf - 1.0) / x * psi1 - psi0;
        let chi = (2.0 * nf - 1.0) / x * chi1 - chi0;
        let xi = C::new(psi, -chi);
        let xi1 = C::new(psi1, -chi1);
        let aN = ((d[n] / m + nf / x) * psi - psi1) / ((d[n] / m + nf / x) * xi - xi1);
        let bN = ((m * d[n] + nf / x) * psi - psi1) / ((m * d[n] + nf / x) * xi - xi1);
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        sum += (aN - bN) * (sign * (2.0 * nf + 1.0));
        psi0 = psi1; psi1 = psi;
        chi0 = chi1; chi1 = chi;
    }
    sum.norm_sqr() / (x * x)
}
