"""The squared distance of the searches, computed alike on the CPU and the GPU.

The searches rank points by :func:`coordinate_squared_distance`, as
numba-kdtree and cudaKDTree do: float32 trees are searched in float32. Every
axis adds its squared difference with one fused multiply-add, in axis order
(:func:`fused_multiply_add_in_type`), so the value is the same on the CPU and
the GPU. (Left alone, NVVM fuses some operations and LLVM on the CPU fuses
none.) The tests compile it for the CPU to reproduce the searches exactly.
"""

from ._jit import jitable, register_cpu_hook, register_cuda_hook


def fused_multiply_add_in_type(a, b, c):
    """Return ``a * b + c`` rounded once in the type of ``c``, float32 or float64."""
    return a * b + c


def narrow(points, point, value):
    """Convert ``value`` to the precision of ``point`` against ``points``.

    Distances run in float32 when both arrays are float32 and in float64
    otherwise. Mixing precisions in float32 would round query coordinates.
    """
    return value


def _register_cpu_overloads():
    """Lazily register CPU Numba overloads for FMA and precision narrowing."""
    from numba import float32 as cpu_float32
    from numba import float64 as cpu_float64
    from numba import types as cpu_types
    from numba.core.extending import intrinsic
    from numba.core.extending import overload as cpu_overload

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

    @cpu_overload(fused_multiply_add_in_type, target="cpu")
    def _fused_multiply_add_in_type_cpu(a, b, c):
        """Fused multiply-add in float32 or float64 on the CPU."""
        kind = cpu_float32 if c == cpu_types.float32 else cpu_float64
        return lambda a, b, c: _llvm_fma_in_type(kind(a), kind(b), kind(c))

    @cpu_overload(narrow, target="cpu")
    def _narrow_cpu(points, point, value):
        """Pick the conversion to the distance precision on the CPU."""
        if points.dtype == cpu_types.float32 and point.dtype == cpu_types.float32:
            return lambda points, point, value: cpu_float32(value)
        return lambda points, point, value: cpu_float64(value)


register_cpu_hook(_register_cpu_overloads)


def _register_cuda_overloads(mlir_extending, mlir_types):
    """Lazily register CUDA overloads for FMA and precision narrowing."""
    from numba_cuda_mlir.cuda import libdevice
    from numba_cuda_mlir.types import float32 as gpu_float32
    from numba_cuda_mlir.types import float64 as gpu_float64

    @mlir_extending.overload(
        fused_multiply_add_in_type,
        typing_registry=mlir_extending.typing_registry,
    )
    def _fused_multiply_add_in_type_cuda(a, b, c):
        """Fused multiply-add in float32 or float64 on the GPU."""
        if c == mlir_types.float32:
            return lambda a, b, c: libdevice.fmaf(
                gpu_float32(a), gpu_float32(b), gpu_float32(c)
            )
        return lambda a, b, c: libdevice.fma(
            gpu_float64(a), gpu_float64(b), gpu_float64(c)
        )

    @mlir_extending.overload(
        narrow,
        typing_registry=mlir_extending.typing_registry,
    )
    def _narrow_cuda(points, point, value):
        """Pick the conversion to the distance precision on the GPU."""
        if points.dtype == mlir_types.float32 and point.dtype == mlir_types.float32:
            return lambda points, point, value: gpu_float32(value)
        return lambda points, point, value: gpu_float64(value)


register_cuda_hook(_register_cuda_overloads)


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
