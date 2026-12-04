"""Triangle quadrature rules (barycentric coordinates, weights sum to 1)."""
import numpy as np

_S15 = np.sqrt(15.0)
_A2, _B2 = (6 - _S15) / 21, (9 + 2 * _S15) / 21
_A3, _B3 = (6 + _S15) / 21, (9 - 2 * _S15) / 21

# Radon 7-point rule, degree 5
TRI_BARY = np.array([
    [1 / 3, 1 / 3, 1 / 3],
    [_A2, _A2, _B2], [_A2, _B2, _A2], [_B2, _A2, _A2],
    [_A3, _A3, _B3], [_A3, _B3, _A3], [_B3, _A3, _A3],
])
TRI_WEIGHTS = np.array([0.225] + [(155 - _S15) / 1200] * 3 + [(155 + _S15) / 1200] * 3)


def triPoints(verts):
    """Physical quadrature points (7,3) for a triangle with vertices (3,3)."""
    return TRI_BARY @ verts
