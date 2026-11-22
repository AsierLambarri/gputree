"""Exact distances and conservative screening thresholds.

gputree answers every query exactly. A distance that decides a result is
computed by :func:`distance` in float64 with fused multiply-adds on both the
CPU and the GPU, so the GPU searches and the device functions compiled for the
CPU agree to the last bit. (Left alone, NVVM fuses some operations and LLVM on
the CPU fuses none.)

Cheaper comparisons in the coordinate precision only *screen* candidates.
A screen may keep a candidate that the exact test rejects, but it never
rejects one that the exact test accepts.

The screening thresholds follow the usual error analysis of a sum of ``m``
squared differences. Each rounded difference, square and partial sum adds
at most one unit roundoff ``u``. The computed sum therefore lies within a
factor ``(1 + u) ** (m + 2)`` of the exact value, plus at most half a
subnormal step per term when results underflow. The thresholds use twice
that relative slack and a whole subnormal step per term, which also covers
rounding the threshold itself. Nothing here assumes a nonzero limit, so a
zero radius or a zero k-NN cutoff still prunes.
"""

import math

from llvmlite import ir
from numba import float32, float64, types
from numba.core.extending import intrinsic, overload
from numba.cuda import libdevice
from numba.cuda.libdevice import double_as_longlong

from ._jit import jitable

FLOAT32_ROUNDOFF = 2.0**-24
FLOAT64_ROUNDOFF = 2.0**-53
FLOAT32_SUBNORMAL = 2.0**-149
FLOAT64_SUBNORMAL = 5e-324


def fused_multiply_add(a, b, c):
    """Return ``a * b + c`` rounded once, on every target."""
    return a * b + c


@intrinsic
def _llvm_fma(typing_context, a, b, c):
    """Lower ``a * b + c`` to the LLVM fused multiply-add intrinsic."""
    signature = types.float64(types.float64, types.float64, types.float64)

    def codegen(context, builder, signature, arguments):
        """Emit the ``llvm.fma`` call."""
        function = builder.module.declare_intrinsic("llvm.fma", [ir.DoubleType()] * 3)
        return builder.call(function, arguments)

    return signature, codegen


@overload(fused_multiply_add, target="cpu")
def _fused_multiply_add_cpu(a, b, c):
    """Fused multiply-add on the CPU."""
    return lambda a, b, c: _llvm_fma(float64(a), float64(b), float64(c))


@overload(fused_multiply_add, target="cuda")
def _fused_multiply_add_cuda(a, b, c):
    """Fused multiply-add on the GPU."""
    return lambda a, b, c: libdevice.fma(float64(a), float64(b), float64(c))


def fused_multiply_add_in_type(a, b, c):
    """Return ``a * b + c`` rounded once in the type of ``c``, float32 or float64."""
    return a * b + c


@intrinsic
def _llvm_fma_in_type(typing_context, a, b, c):
    """Lower ``a * b + c`` to the LLVM fused multiply-add of ``c``'s type."""
    signature = c(c, c, c)

    def codegen(context, builder, signature, arguments):
        """Emit the ``llvm.fma`` call."""
        value_type = context.get_value_type(signature.return_type)
        function = builder.module.declare_intrinsic("llvm.fma", [value_type] * 3)
        return builder.call(function, arguments)

    return signature, codegen


@overload(fused_multiply_add_in_type, target="cpu")
def _fused_multiply_add_in_type_cpu(a, b, c):
    """Fused multiply-add in float32 or float64 on the CPU."""
    kind = float32 if c == types.float32 else float64
    return lambda a, b, c: _llvm_fma_in_type(kind(a), kind(b), kind(c))


@overload(fused_multiply_add_in_type, target="cuda")
def _fused_multiply_add_in_type_cuda(a, b, c):
    """Fused multiply-add in float32 or float64 on the GPU."""
    if c == types.float32:
        return lambda a, b, c: libdevice.fmaf(float32(a), float32(b), float32(c))
    return lambda a, b, c: libdevice.fma(float64(a), float64(b), float64(c))


def order_key(distance):
    """Return an int64 that orders like the nonnegative float64 ``distance``.

    Comparing these keys uses integer instructions, which run at full rate on
    GPUs whose float64 units are slow, and gives exactly the same order.
    """
    return distance


@intrinsic
def _bits(typing_context, value):
    """Reinterpret a float64 as an int64."""
    signature = types.int64(types.float64)

    def codegen(context, builder, signature, arguments):
        """Emit the bit cast."""
        return builder.bitcast(arguments[0], ir.IntType(64))

    return signature, codegen


@overload(order_key, target="cpu")
def _order_key_cpu(distance):
    """Bit cast on the CPU."""
    return lambda distance: _bits(float64(distance))


@overload(order_key, target="cuda")
def _order_key_cuda(distance):
    """Bit cast on the GPU."""
    return lambda distance: double_as_longlong(float64(distance))


def _single_precision(points, point):
    """Return True when both arrays are float32."""
    return points.dtype == types.float32 and point.dtype == types.float32


def narrow(points, point, value):
    """Convert ``value`` to the precision that screens ``point`` against ``points``.

    Screens run in float32 when both arrays are float32 and in float64
    otherwise. Mixing precisions in float32 would round query coordinates
    and break the relative error bound.
    """
    return value


def roundoff(points, point):
    """Return the unit roundoff of the screening precision."""
    return FLOAT64_ROUNDOFF


def smallest_subnormal(points, point):
    """Return the smallest positive subnormal of the screening precision."""
    return FLOAT64_SUBNORMAL


@overload(narrow, target="generic")
def _narrow(points, point, value):
    """Pick the conversion to the screening precision."""
    if _single_precision(points, point):
        return lambda points, point, value: float32(value)
    return lambda points, point, value: float64(value)


@overload(roundoff, target="generic")
def _roundoff(points, point):
    """Pick the unit roundoff of the screening precision."""
    unit = FLOAT32_ROUNDOFF if _single_precision(points, point) else FLOAT64_ROUNDOFF
    return lambda points, point: unit


@overload(smallest_subnormal, target="generic")
def _smallest_subnormal(points, point):
    """Pick the smallest subnormal of the screening precision."""
    step = FLOAT32_SUBNORMAL if _single_precision(points, point) else FLOAT64_SUBNORMAL
    return lambda points, point: step


@jitable
def squared_distance(points, row, point):
    """Return the exact squared Euclidean distance as a float64."""
    total = 0.0
    for axis in range(points.shape[1]):
        delta = float64(points[row, axis]) - float64(point[axis])
        total = fused_multiply_add(delta, delta, total)
    return total


@jitable
def coordinate_squared_distance(points, row, point, dimensions):
    """Return the squared Euclidean distance in the coordinate precision.

    The batched searches rank points by this value, as numba-kdtree and
    cudaKDTree do: float32 trees are searched in float32. Every axis adds its
    squared difference with one fused multiply-add, in axis order, so the
    value is the same on the CPU and the GPU and a CPU reference reproduces
    the searches exactly.
    """
    total = narrow(points, point, 0.0)
    for axis in range(dimensions):
        delta = point[axis] - points[row, axis]
        total = fused_multiply_add_in_type(delta, delta, total)
    return total


@jitable
def distance(points, row, point, p):
    """Return the exact Minkowski ``p`` distance from ``points[row]`` to ``point``.

    Euclidean distances in the normal range take one square root of
    :func:`squared_distance`. Other norms, and Euclidean distances that would
    underflow or overflow, are scaled by the largest coordinate difference.
    """
    if p == 2.0:
        squared = squared_distance(points, row, point)
        if 1e-300 <= squared < math.inf:
            return math.sqrt(squared)

    largest = 0.0
    total = 0.0
    for axis in range(points.shape[1]):
        delta = abs(float64(points[row, axis]) - float64(point[axis]))
        largest = max(largest, delta)
        total += delta
    if p == 1.0:
        return total
    if p == math.inf or largest == 0.0 or largest == math.inf:
        return largest

    total = 0.0
    for axis in range(points.shape[1]):
        scaled = abs(float64(points[row, axis]) - float64(point[axis])) / largest
        if p == 2.0:
            total = fused_multiply_add(scaled, scaled, total)
        else:
            total += scaled**p
    if p == 2.0:
        return largest * math.sqrt(total)
    return largest * total ** (1.0 / p)


@jitable
def screened_offset(points, row, point, axis):
    """Return ``point[axis] - points[row, axis]`` in the screening precision.

    The sign is exact: a rounded difference of two different values is never
    zero and never changes sign.
    """
    return narrow(points, point, point[axis]) - narrow(points, point, points[row, axis])


@jitable
def screened_squared_distance(points, row, point):
    """Return an approximate squared Euclidean distance in the screening precision."""
    total = narrow(points, point, 0.0)
    for axis in range(points.shape[1]):
        delta = screened_offset(points, row, point, axis)
        total += delta * delta
    return total


@jitable
def plane_threshold(points, point, limit):
    """Return the screened split-plane offset beyond which a subtree is too far.

    A subtree whose screened offset exceeds this value is farther than ``limit``.
    """
    unit = roundoff(points, point)
    bound = float64(limit) * (1.0 + 4.0 * unit) + 2.0 * smallest_subnormal(
        points, point
    )
    return narrow(points, point, bound)


@jitable
def screened_norm(points, row, point, p):
    """Return a screened lower bound of the ``p`` distance, for ``p != 2``.

    The sum of absolute differences for ``p = 1``, their maximum otherwise
    (no Minkowski distance is smaller than the largest difference).
    """
    total = narrow(points, point, 0.0)
    for axis in range(points.shape[1]):
        delta = abs(screened_offset(points, row, point, axis))
        if p == 1.0:
            total += delta
        else:
            total = max(total, delta)
    return total


@jitable
def norm_thresholds(points, point, limit, p):
    """Return the outer and inner thresholds of :func:`screened_norm` for ``limit``.

    A point whose screened norm exceeds the outer threshold is farther than
    ``limit``; one below the inner threshold is within it. The inner one only
    exists for ``p = 1`` and ``p = inf`` (for which it is ``-1`` otherwise).
    """
    dimensions = points.shape[1]
    unit = roundoff(points, point)
    tiny = smallest_subnormal(points, point)
    terms = dimensions + 2 if p == 1.0 else 2
    outer = float64(limit) * (1.0 + 2.0 * terms * unit) + terms * tiny
    inner = float64(limit) * (1.0 - 2.0 * terms * unit) - terms * tiny
    if p != 1.0 and p != math.inf:
        inner = -1.0
    return narrow(points, point, outer), narrow(points, point, inner)


@jitable
def outer_threshold(points, point, limit):
    """Return the screened squared distance above which a point is too far.

    A point whose screened squared distance exceeds this value is farther than
    ``limit``.
    """
    dimensions = points.shape[1]
    unit = roundoff(points, point)
    bound = float64(limit) * float64(limit) * (1.0 + 2.0 * (dimensions + 4) * unit)
    return narrow(
        points, point, bound + (dimensions + 2) * smallest_subnormal(points, point)
    )


@jitable
def inner_threshold(points, point, limit):
    """Return the screened squared distance below which a point is within ``limit``."""
    dimensions = points.shape[1]
    unit = roundoff(points, point)
    bound = float64(limit) * float64(limit) * (1.0 - 2.0 * (dimensions + 4) * unit)
    return narrow(
        points, point, bound - (dimensions + 2) * smallest_subnormal(points, point)
    )
