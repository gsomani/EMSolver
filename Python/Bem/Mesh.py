"""Triangle surface mesh and simple generators."""
import numpy as np


class Mesh:
    def __init__(self, nodes, tris):
        self.nodes = np.asarray(nodes, dtype=float)
        self.tris = np.asarray(tris, dtype=int)
        v = self.nodes[self.tris]
        cross = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        self.areas = 0.5 * np.linalg.norm(cross, axis=1)
        self.normals = cross / (2 * self.areas[:, None])
        self.centroids = v.mean(axis=1)

    def triVerts(self, t):
        return self.nodes[self.tris[t]]


def icoSphere(radius=1.0, subdivisions=1):
    """Icosphere centered at origin."""
    p = (1 + np.sqrt(5)) / 2
    nodes = [(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p),
             (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]
    nodes = [np.array(n, float) / np.linalg.norm(n) for n in nodes]
    tris = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
            (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
            (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(subdivisions):
        cache, newTris = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = nodes[a] + nodes[b]
                nodes.append(m / np.linalg.norm(m))
                cache[key] = len(nodes) - 1
            return cache[key]

        for a, b, c in tris:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            newTris += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        tris = newTris
    return Mesh(radius * np.array(nodes), np.array(tris))


def rectPlate(lengthX, widthY, nx, ny, center=(0.0, 0.0, 0.0)):
    """Flat rectangle in the xy-plane (normal +z), nx*ny cells, 2 triangles per cell (CCW)."""
    xs = np.linspace(-lengthX / 2, lengthX / 2, nx + 1)
    ys = np.linspace(-widthY / 2, widthY / 2, ny + 1)
    nodes = np.array([[x, y, 0.0] for y in ys for x in xs]) + np.array(center)
    idx = lambda i, j: j * (nx + 1) + i
    tris = []
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tris += [(a, b, c), (a, c, d)]
    return Mesh(nodes, np.array(tris))


def rectGrid(origin, edgeU, edgeV, nu, nv):
    """Rectangle spanned by edgeU, edgeV from origin, nu*nv cells, 2 triangles per cell."""
    origin, edgeU, edgeV = (np.asarray(x, float) for x in (origin, edgeU, edgeV))
    nodes = np.array([origin + edgeU * i / nu + edgeV * j / nv for j in range(nv + 1) for i in range(nu + 1)])
    idx = lambda i, j: j * (nu + 1) + i
    tris = []
    for j in range(nv):
        for i in range(nu):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tris += [(a, b, c), (a, c, d)]
    return Mesh(nodes, np.array(tris))


def translate(mesh, offset):
    return Mesh(mesh.nodes + np.asarray(offset, float), mesh.tris)


def mergeMeshes(meshes, tol=1e-9):
    """Concatenate meshes, welding coincident nodes. Returns (mesh, triOwner) with the
    index of the source mesh for every triangle."""
    nodes, key2idx, tris, owner = [], {}, [], []
    for mi, m in enumerate(meshes):
        remap = []
        for x in m.nodes:
            key = tuple(np.round(x / tol).astype(np.int64))
            if key not in key2idx:
                key2idx[key] = len(nodes)
                nodes.append(x)
            remap.append(key2idx[key])
        tris += [[remap[i] for i in t] for t in m.tris]
        owner += [mi] * len(m.tris)
    return Mesh(np.array(nodes), np.array(tris)), np.array(owner)
