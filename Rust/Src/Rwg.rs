//! Rao-Wilton-Glisson basis construction (with 3-owner PEC junction edges).
use crate::Mesh::Mesh;
use crate::Vec3::*;
use std::collections::BTreeMap;

pub struct RwgBasis {
    pub triPlus: Vec<usize>,
    pub triMinus: Vec<usize>,
    pub vertPlus: Vec<usize>,
    pub vertMinus: Vec<usize>,
    pub length: Vec<f64>,
    pub count: usize,
    /// per triangle: (basis index, local vertex opposite the shared edge, sign)
    pub perTri: Vec<Vec<(usize, usize, f64)>>,
}

impl RwgBasis {
    pub fn new(mesh: &Mesh) -> RwgBasis {
        let mut edgeMap: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
        for (t, tri) in mesh.tris.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (tri[(k + 1) % 3], tri[(k + 2) % 3]);
                edgeMap.entry((a.min(b), a.max(b))).or_default().push((t, k));
            }
        }
        let mut basis = RwgBasis {
            triPlus: vec![], triMinus: vec![], vertPlus: vec![], vertMinus: vec![],
            length: vec![], count: 0, perTri: vec![vec![]; mesh.tris.len()],
        };
        for (&(a, b), owners) in &edgeMap {
            if owners.len() == 2 || owners.len() == 3 {
                let (t1, k1) = owners[0];
                for &(t2, k2) in &owners[1..] {
                    basis.triPlus.push(t1);
                    basis.vertPlus.push(k1);
                    basis.triMinus.push(t2);
                    basis.vertMinus.push(k2);
                    basis.length.push(norm(sub(mesh.nodes[a], mesh.nodes[b])));
                }
            }
        }
        basis.count = basis.length.len();
        for n in 0..basis.count {
            basis.perTri[basis.triPlus[n]].push((n, basis.vertPlus[n], 1.0));
            basis.perTri[basis.triMinus[n]].push((n, basis.vertMinus[n], -1.0));
        }
        basis
    }
}
