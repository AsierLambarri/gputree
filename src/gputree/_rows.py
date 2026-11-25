"""Variable-length result rows: an ``(n,)`` sequence of 1-D arrays without n objects.

:class:`Rows` holds one flat array of values and int32 ``offsets``; row ``i``
is ``values[offsets[i]:offsets[i + 1]]``. A row is created only when it is
read, as a NumPy view, so building rows costs nothing however many queries
there are. Rows do not overlap: writing to one never changes another, and
every row keeps the flat array alive.

Rows can be passed to, used in and returned from ``@numba.njit`` code, where
``rows[i]`` and ``len(rows)`` compile to a slice and a subtraction.
"""

import operator
from collections.abc import Sequence

import numpy as np
from numba import from_dtype, types
from numba.core import cgutils
from numba.extending import (
    NativeValue,
    box,
    make_attribute_wrapper,
    models,
    overload,
    overload_attribute,
    register_model,
    typeof_impl,
    unbox,
)

from ._validation import INDEX


class Rows(Sequence):
    """An ``(n,)`` read-only sequence of 1-D arrays, one per query.

    Parameters
    ----------
    values : ndarray, shape (total,)
        The entries of every row, row after row.
    offsets : ndarray of int32, shape (n + 1,)
        Row ``i`` is ``values[offsets[i]:offsets[i + 1]]``.

    Attributes
    ----------
    values, offsets : ndarray
        The flat entries and the row boundaries.

    Examples
    --------
    >>> import numpy as np
    >>> rows = Rows(np.array([4, 7, 1]), np.array([0, 2, 2, 3], dtype=np.int32))
    >>> len(rows), rows[0], rows[1], rows[-1]
    (3, array([4, 7]), array([], dtype=int64), array([1]))
    """

    __slots__ = ("offsets", "values")

    def __init__(self, values, offsets):
        """Wrap ``values`` and ``offsets``; see the class docstring."""
        values = np.asarray(values)
        offsets = np.ascontiguousarray(offsets, dtype=INDEX)
        if values.ndim != 1 or offsets.ndim != 1 or not len(offsets):
            raise ValueError("values and offsets must be 1-D, offsets non-empty")
        self.values = np.ascontiguousarray(values)
        self.offsets = offsets

    def __len__(self):
        """Return the number of rows."""
        return len(self.offsets) - 1

    def __getitem__(self, item):
        """Return row ``item`` as a view, or a :class:`Rows` of a slice of rows."""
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

    def __iter__(self):
        """Yield every row as a view."""
        values = self.values
        bounds = self.offsets.tolist()
        for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
            yield values[start:stop]

    @property
    def counts(self):
        """ndarray of int32, shape (n,): the length of every row."""
        return np.diff(self.offsets)

    def __repr__(self):
        """Return the number of rows, entries and the dtype."""
        return (
            f"Rows(n={len(self)}, total={len(self.values)}, dtype={self.values.dtype})"
        )


# Numba support ---------------------------------------------------------------------


class RowsType(types.Type):
    """Numba type of :class:`Rows` whose values have Numba type ``dtype``."""

    def __init__(self, dtype):
        """Create the type for values of Numba type ``dtype``."""
        self.dtype = dtype
        self.values_type = types.Array(dtype, 1, "C")
        self.offsets_type = types.Array(from_dtype(INDEX), 1, "C")
        super().__init__(name=f"gputree.Rows({dtype})")


_rows_types = {}


def rows_type(dtype):
    """Return the Numba type of rows with values of Numba type ``dtype``."""
    result = _rows_types.get(dtype)
    if result is None:
        result = _rows_types[dtype] = RowsType(dtype)
    return result


@typeof_impl.register(Rows)
def _typeof_rows(rows, context):
    """Give :class:`Rows` instances their Numba type."""
    return rows_type(from_dtype(rows.values.dtype))


@register_model(RowsType)
class _RowsModel(models.StructModel):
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


@overload(len)
def _len_rows(rows):
    """Compile ``len(rows)``."""
    if isinstance(rows, RowsType):
        return lambda rows: len(rows.offsets) - 1
    return None


@overload(operator.getitem)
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


__all__ = ["Rows", "RowsType", "rows_type"]
