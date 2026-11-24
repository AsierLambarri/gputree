"""The squared distance of the searches, computed alike on the CPU and the GPU.

The searches rank points by :func:`coordinate_squared_distance`, as
numba-kdtree and cudaKDTree do: float32 trees are searched in float32. Every
axis adds its squared difference with one fused multiply-add, in axis order
(:func:`fused_multiply_add_in_type`), so the value is the same on the CPU and
the GPU. (Left alone, NVVM fuses some operations and LLVM on the CPU fuses
none.) The tests compile it for the CPU to reproduce the searches exactly.
"""

from numba import float32, float64, types
from numba.core.extending import intrinsic, overload
from numba.cuda import libdevice

from ._jit import jitable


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


def _single_precision(points, point):
    """Return True when both arrays are float32."""
    return points.dtype == types.float32 and point.dtype == types.float32


def narrow(points, point, value):
    """Convert ``value`` to the precision of ``point`` against ``points``.

    Distances run in float32 when both arrays are float32 and in float64
    otherwise. Mixing precisions in float32 would round query coordinates.
    """
    return value


@overload(narrow, target="generic")
def _narrow(points, point, value):
    """Pick the conversion to the distance precision."""
    if _single_precision(points, point):
        return lambda points, point, value: float32(value)
    return lambda points, point, value: float64(value)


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
