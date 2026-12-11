"""Variable-length result rows: an ``(n,)`` sequence of 1-D arrays without n objects.

:class:`Rows` holds one flat array of values and int64 ``offsets``; row ``i``
is ``values[offsets[i]:offsets[i + 1]]``. A row is created only when it is
read, as a NumPy view, so building rows costs nothing however many queries
there are. Rows do not overlap: writing to one never changes another, and
every row keeps the flat array alive.

Rows can be passed to, used in and returned from ``@numba.njit`` code, where
``rows[i]`` and ``len(rows)`` compile to a slice and a subtraction.
"""

import operator
from collections.abc import Iterator, Sequence
from functools import cache
from itertools import pairwise
from typing import Any, SupportsIndex, overload

import numpy as np
from numba import from_dtype, types
from numba.core import cgutils
from numba.extending import (
    NativeValue,
    box,
    intrinsic,
    make_attribute_wrapper,
    models,
    overload_attribute,
    register_model,
    typeof_impl,
    unbox,
)
from numba.extending import (
    overload as nb_overload,
)
from numpy.typing import ArrayLike, NDArray

from ._validation import OFFSET


class Rows(Sequence["NDArray[Any]"]):
    """An ``(n,)`` sequence of variable-length 1-D NumPy views, one per query.

    Parameters
    ----------
    values : array_like, shape (total,)
        The entries of every row, stored contiguously row after row.
    offsets : array_like of int64, shape (n + 1,)
        Row ``i`` is ``values[offsets[i]:offsets[i + 1]]``.

    Attributes
    ----------
    values : ndarray, shape (total,)
        Flat C-contiguous array holding all row entries.
    offsets : ndarray of int64, shape (n + 1,)
        Row boundaries into ``values``.
    counts : ndarray of int64, shape (n,)
        Length of every row (``np.diff(offsets)``).

    Raises
    ------
    ValueError
        If ``values`` or ``offsets`` is not 1-D, or ``offsets`` is empty.

    Notes
    -----
    The sequence structure (length and row boundaries) is fixed, while each
    ``rows[i]`` returns a writable NumPy view into ``values``: rows do not
    overlap, so modifying one row never affects another. Every view keeps the
    underlying ``values`` buffer alive; call ``rows[i].copy()`` to retain a
    single row independently.

    ``Rows`` can be passed to, indexed in and returned from ``@numba.njit``
    functions, where ``len(rows)``, ``rows[i]`` and ``rows.counts`` compile
    natively.

    Examples
    --------
    >>> import numpy as np
    >>> from gputree import Rows
    >>> rows = Rows(
    ...     np.array([4, 7, 1], dtype=np.int32),
    ...     np.array([0, 2, 2, 3], dtype=np.int32),
    ... )
    >>> len(rows), rows[0], rows[1], rows[-1]
    (3, array([4, 7], dtype=int32), array([], dtype=int32), array([1], dtype=int32))
    """

    __slots__ = ("offsets", "values")

    values: NDArray[Any]
    offsets: NDArray[np.int64]

    def __init__(self, values: ArrayLike, offsets: ArrayLike) -> None:
        """Wrap ``values`` and ``offsets``; see the class docstring."""
        values = np.asarray(values)
        offsets = np.ascontiguousarray(offsets, dtype=OFFSET)
        if values.ndim != 1 or offsets.ndim != 1 or not len(offsets):
            raise ValueError("values and offsets must be 1-D, offsets non-empty")
        self.values = np.ascontiguousarray(values)
        self.offsets = offsets

    def __len__(self) -> int:
        """Return the number of rows."""
        return len(self.offsets) - 1

    @overload
    def __getitem__(self, item: SupportsIndex) -> NDArray[Any]: ...

    @overload
    def __getitem__(self, item: slice) -> "Rows": ...

    def __getitem__(self, item: SupportsIndex | slice) -> "NDArray[Any] | Rows":
        """Return row ``item`` as a view, or a :class:`Rows` of a slice of rows.

        Raises
        ------
        IndexError
            If an integer row index is out of range.
        ValueError
            If a slice specifies a step other than ``1``.
        """
        if isinstance(item, slice):
            start, stop, step = item.indices(len(self))
            if step != 1:
                raise ValueError("Rows supports slices with step 1 only")
            stop = max(start, stop)
            return Rows(self.values, self.offsets[start : stop + 1])
        row = operator.index(item)
        n = len(self)
        if row < 0:
            row += n
        if not 0 <= row < n:
            raise IndexError(f"row {item} is out of range for {n} rows")
        return self.values[self.offsets[row] : self.offsets[row + 1]]

    def __iter__(self) -> Iterator[NDArray[Any]]:
        """Yield every row as a view."""
        values = self.values
        for start, stop in pairwise(self.offsets.tolist()):
            yield values[start:stop]

    @property
    def counts(self) -> NDArray[np.int64]:
        """ndarray of int64, shape (n,): the length of every row."""
        return np.diff(self.offsets)

    def __repr__(self) -> str:
        """Return the number of rows, entries and the dtype."""
        total = int(self.offsets[-1] - self.offsets[0])
        return f"Rows(n={len(self)}, total={total}, dtype={self.values.dtype})"


# Numba support ---------------------------------------------------------------------


class RowsType(types.Type):
    """Numba type of :class:`Rows` whose values have Numba type ``dtype``."""

    def __init__(self, dtype):
        """Create the type for values of Numba type ``dtype``."""
        self.dtype = dtype
        self.values_type = types.Array(dtype, 1, "C")
        self.offsets_type = types.Array(from_dtype(OFFSET), 1, "C")
        super().__init__(name=f"gputree.Rows({dtype})")

    def __reduce__(self):
        """Pickle the type by its dtype so cached ``@njit`` functions reload."""
        return rows_type, (self.dtype,)


@cache
def rows_type(dtype):
    """Return the Numba type of rows with values of Numba type ``dtype``."""
    return RowsType(dtype)


@typeof_impl.register(Rows)
def _typeof_rows(rows, context):
    """Give :class:`Rows` instances their Numba type."""
    return rows_type(from_dtype(rows.values.dtype))


@register_model(RowsType)
class _RowsModel(models.StructModel):
    """Numba data model storing the flat ``values`` and ``offsets`` arrays."""

    def __init__(self, manager, fe_type):
        """Store the values and offsets arrays."""
        members = [("values", fe_type.values_type), ("offsets", fe_type.offsets_type)]
        super().__init__(manager, fe_type, members)


make_attribute_wrapper(RowsType, "values", "values")
make_attribute_wrapper(RowsType, "offsets", "offsets")


@unbox(RowsType)
def _unbox_rows(typ, obj, c):
    """Unbox the values and offsets arrays of a Python :class:`Rows`."""
    rows = cgutils.create_struct_proxy(typ)(c.context, c.builder)
    failed = cgutils.alloca_once_value(c.builder, cgutils.false_bit)
    for name, kind in (("values", typ.values_type), ("offsets", typ.offsets_type)):
        attribute = c.pyapi.object_getattr_string(obj, name)
        with c.builder.if_else(cgutils.is_null(c.builder, attribute)) as (
            missing,
            present,
        ):
            with missing:
                c.builder.store(cgutils.true_bit, failed)
            with present:
                native = c.unbox(kind, attribute)
                c.pyapi.decref(attribute)
                with c.builder.if_then(native.is_error):
                    c.builder.store(cgutils.true_bit, failed)
                setattr(rows, name, native.value)
    return NativeValue(rows._getvalue(), is_error=c.builder.load(failed))


@box(RowsType)
def _box_rows(typ, value, c):
    """Box native rows into a Python :class:`Rows` of the same arrays."""
    rows = cgutils.create_struct_proxy(typ)(c.context, c.builder, value=value)
    values = c.box(typ.values_type, rows.values)
    offsets = c.box(typ.offsets_type, rows.offsets)
    constructor = c.pyapi.unserialize(c.pyapi.serialize_object(Rows))
    result = c.pyapi.call_function_objargs(constructor, (values, offsets))
    for item in (values, offsets, constructor):
        c.pyapi.decref(item)
    return result


@nb_overload(len)
def _len_rows(rows):
    """Compile ``len(rows)``."""
    if isinstance(rows, RowsType):
        return lambda rows: len(rows.offsets) - 1
    return None


@nb_overload(operator.getitem)
def _getitem_rows(rows, item):
    """Compile ``rows[i]`` for an integer ``i``, negative from the end."""
    if not isinstance(rows, RowsType) or not isinstance(item, types.Integer):
        return None

    def implementation(rows, item):
        """Return row ``item`` as a slice of the values."""
        n = len(rows.offsets) - 1
        # As int64: an unsigned index (a prange variable) plus a signed count
        # would be typed float64.
        index = np.int64(item)
        row = index + n if index < 0 else index
        if row < 0 or row >= n:
            raise IndexError("row index out of range")
        return rows.values[rows.offsets[row] : rows.offsets[row + 1]]

    return implementation


@overload_attribute(RowsType, "counts")
def _counts_rows(rows):
    """Compile ``rows.counts``."""
    return lambda rows: rows.offsets[1:] - rows.offsets[:-1]


@intrinsic
def _make_rows(typingctx, values, offsets):
    """Construct a native :class:`Rows` struct in ``@njit`` nopython mode."""
    if (
        not isinstance(values, types.Array)
        or values.ndim != 1
        or values.layout != "C"
        or not isinstance(offsets, types.Array)
        or offsets.ndim != 1
        or offsets.layout != "C"
        or offsets.dtype != from_dtype(OFFSET)
    ):
        return None
    rt = rows_type(values.dtype)
    sig = rt(values, offsets)

    def codegen(context, builder, signature, args):
        vals_arg, offs_arg = args
        vals_ty, offs_ty = signature.args
        context.nrt.incref(builder, vals_ty, vals_arg)
        context.nrt.incref(builder, offs_ty, offs_arg)
        rows = cgutils.create_struct_proxy(rt)(context, builder)
        rows.values = vals_arg
        rows.offsets = offs_arg
        return rows._getvalue()

    return sig, codegen


__all__ = ["Rows", "RowsType", "_make_rows", "rows_type"]
