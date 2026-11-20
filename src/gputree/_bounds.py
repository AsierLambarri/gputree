"""Conservative Euclidean comparisons for subtree boxes and point distances."""

from math import inf, sqrt

from numba import cuda, float64


@cuda.jit(device=True, inline=True)
def _compare_euclidean_sq(squared, limit, limit_sq):
    # Return zero when the scaled point-distance fallback may be required.
    if 1e-300 <= squared < inf:
        if 1e-300 <= limit_sq < inf:
            if squared > limit_sq * (1.0 + 1e-15):
                return 1
            if squared < limit_sq * (1.0 - 1e-15):
                return -1
        return 1 if sqrt(squared) > limit else -1
    return 0


@cuda.jit(device=True, inline=True)
def _classify_box(lower, upper, node, point, limit, limit_sq, accept, dimensions=0):
    # Return -1 to reject, 1 to accept, or 0 to inspect the subtree.
    minimum = maximum = 0.0
    for axis in range(dimensions or point.size):
        a = float64(point[axis]) - float64(lower[node, axis])
        b = float64(upper[node, axis]) - float64(point[axis])
        near = max(0.0, -a, -b)
        minimum += near * near
        if accept:
            far = max(abs(a), abs(b))
            maximum += far * far
    if _compare_euclidean_sq(minimum, limit, limit_sq) > 0:
        return -1
    # Leave margin for points whose distance uses the scaled underflow path.
    if accept and maximum >= 1e-290 and _compare_euclidean_sq(maximum, limit, limit_sq) < 0:
        return 1
    return 0
