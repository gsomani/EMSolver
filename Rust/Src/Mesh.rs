//! Triangle surface mesh and generators.
use crate::Vec3::*;
use std::collections::HashMap;

pub struct Mesh {
    pub nodes: Vec<V3>,
    pub tris: Vec<[usize; 3]>,
    pub areas: Vec<f64>,
    pub normals: Vec<V3>,
    pub centroids: Vec<V3>,
}

impl Mesh {
    pub fn new(nodes: Vec<V3>, tris: Vec<[usize; 3]>) -> Mesh {
        let mut areas = Vec::new();
        let mut normals = Vec::new();
        let mut centroids = Vec::new();
        for t in &tris {
            let (a, b, c) = (nodes[t[0]], nodes[t[1]], nodes[t[2]]);
            let cr = cross(sub(b, a), sub(c, a));
            let twiceArea = norm(cr);
            areas.push(0.5 * twiceArea);
            normals.push(scale(cr, 1.0 / twiceArea));
            centroids.push(scale(add(add(a, b), c), 1.0 / 3.0));
        }
        Mesh { nodes, tris, areas, normals, centroids }
    }

    pub fn triVerts(&self, t: usize) -> [V3; 3] {
        let i = self.tris[t];
        [self.nodes[i[0]], self.nodes[i[1]], self.nodes[i[2]]]
    }
}

/// Icosphere centred at the origin with outward-facing (CCW) triangles.
pub fn icoSphere(radius: f64, subdivisions: usize) -> Mesh {
    let p = (1.0 + 5f64.sqrt()) / 2.0;
    let raw: [V3; 12] = [
        [-1.0, p, 0.0], [1.0, p, 0.0], [-1.0, -p, 0.0], [1.0, -p, 0.0],
        [0.0, -1.0, p], [0.0, 1.0, p], [0.0, -1.0, -p], [0.0, 1.0, -p],
        [p, 0.0, -1.0], [p, 0.0, 1.0], [-p, 0.0, -1.0], [-p, 0.0, 1.0],
    ];
    let mut nodes: Vec<V3> = raw.iter().map(|&v| scale(v, 1.0 / norm(v))).collect();
    let mut tris: Vec<[usize; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
        [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
        [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    for _ in 0..subdivisions {
        let mut cache: HashMap<(usize, usize), usize> = HashMap::new();
        let mut newTris = Vec::new();
        let mut mid = |a: usize, b: usize, nodes: &mut Vec<V3>| -> usize {
            let key = (a.min(b), a.max(b));
            *cache.entry(key).or_insert_with(|| {
                let m = add(nodes[a], nodes[b]);
                nodes.push(scale(m, 1.0 / norm(m)));
                nodes.len() - 1
            })
        };
        for t in &tris {
            let (a, b, c) = (t[0], t[1], t[2]);
            let (ab, bc, ca) = (mid(a, b, &mut nodes), mid(b, c, &mut nodes), mid(c, a, &mut nodes));
            newTris.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        tris = newTris;
    }
    Mesh::new(nodes.iter().map(|&v| scale(v, radius)).collect(), tris)
}

/// Rectangle spanned by edgeU, edgeV from origin: nu*nv cells, 2 triangles per cell.
pub fn rectGrid(origin: V3, edgeU: V3, edgeV: V3, nu: usize, nv: usize) -> Mesh {
    let mut nodes = Vec::new();
    for j in 0..=nv {
        for i in 0..=nu {
            nodes.push(add(origin, add(scale(edgeU, i as f64 / nu as f64), scale(edgeV, j as f64 / nv as f64))));
        }
    }
    let idx = |i: usize, j: usize| j * (nu + 1) + i;
    let mut tris = Vec::new();
    for j in 0..nv {
        for i in 0..nu {
            let (a, b, c, d) = (idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1));
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    Mesh::new(nodes, tris)
}

/// Flat rectangle in the xy-plane (normal +z) centred at `center`.
pub fn rectPlate(lengthX: f64, widthY: f64, nx: usize, ny: usize, center: V3) -> Mesh {
    let origin = add(center, [-lengthX / 2.0, -widthY / 2.0, 0.0]);
    rectGrid(origin, [lengthX, 0.0, 0.0], [0.0, widthY, 0.0], nx, ny)
}

pub fn translate(mesh: &Mesh, offset: V3) -> Mesh {
    Mesh::new(mesh.nodes.iter().map(|&n| add(n, offset)).collect(), mesh.tris.clone())
}

/// Concatenate meshes, welding coincident nodes. Returns the merged mesh and, per triangle,
/// the index of the source mesh.
pub fn mergeMeshes(meshes: &[Mesh], tol: f64) -> (Mesh, Vec<usize>) {
    let mut nodes: Vec<V3> = Vec::new();
    let mut keyToIdx: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut tris = Vec::new();
    let mut owner = Vec::new();
    for (mi, m) in meshes.iter().enumerate() {
        let remap: Vec<usize> = m.nodes.iter().map(|x| {
            let key = ((x[0] / tol).round() as i64, (x[1] / tol).round() as i64, (x[2] / tol).round() as i64);
            *keyToIdx.entry(key).or_insert_with(|| { nodes.push(*x); nodes.len() - 1 })
        }).collect();
        for t in &m.tris {
            tris.push([remap[t[0]], remap[t[1]], remap[t[2]]]);
            owner.push(mi);
        }
    }
    (Mesh::new(nodes, tris), owner)
}
