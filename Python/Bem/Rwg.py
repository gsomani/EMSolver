"""Rao-Wilton-Glisson basis function construction."""
import numpy as np


class RwgBasis:
    """Arrays over N interior edges.

    triPlus/triMinus : triangle indices (T+, T-)
    vertPlus/vertMinus : local vertex index (0..2) opposite the shared edge in T+/T-
    length : edge lengths
    """

    def __init__(self, mesh):
        edgeMap = {}
        for t, tri in enumerate(mesh.tris):
            for k in range(3):
                a, b = tri[(k + 1) % 3], tri[(k + 2) % 3]  # edge opposite local vertex k
                edgeMap.setdefault((min(a, b), max(a, b)), []).append((t, k))
        tp, tm, vp, vm, ln = [], [], [], [], []
        for (a, b), owners in edgeMap.items():
            # 2 owners: ordinary RWG. 3 owners (PEC junction, e.g. probe meeting a plate):
            # two functions sharing the first owner, which conserves current at the junction.
            if len(owners) in (2, 3):
                (t1, k1) = owners[0]
                for (t2, k2) in owners[1:]:
                    tp.append(t1); vp.append(k1); tm.append(t2); vm.append(k2)
                    ln.append(np.linalg.norm(mesh.nodes[a] - mesh.nodes[b]))
        self.triPlus, self.triMinus = np.array(tp), np.array(tm)
        self.vertPlus, self.vertMinus = np.array(vp), np.array(vm)
        self.length = np.array(ln)
        self.count = len(ln)
        # per-triangle list of (basis index, local vertex, sign)
        self.perTri = [[] for _ in range(len(mesh.tris))]
        for n in range(self.count):
            self.perTri[self.triPlus[n]].append((n, self.vertPlus[n], +1.0))
            self.perTri[self.triMinus[n]].append((n, self.vertMinus[n], -1.0))
