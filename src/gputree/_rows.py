"""Variable-length result rows: an ``(n,)`` sequence of 1-D arrays without n objects.

:class:`Rows` holds one flat array of values and int64 ``offsets``; row ``i``
is ``values[offsets[i]:offsets[i + 1]]``. A row is created only when it is
read, as a NumPy view, so building rows costs nothing however many queries
there are. Rows do not overlap: writing to one never changes another, and
every row keeps the flat array alive.

Rows can be passed to, used in and returned from ``@numba.njit`` code, where
``rows[i]`` and ``len(rows)`` compile to a slice and a subtraction. Numba
extensions live in :mod:`gputree._numba_support` so importing :class:`Rows`
never loads ``numba`` or ``llvmlite``.
"""

import operator
from collections.abc import Iterator, Sequence
from itertools import pairwise
from typing import Any, SupportsIndex, overload

import numpy as np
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


def __getattr__(name: str) -> Any:
    """Lazily resolve Numba types moved to :mod:`gputree._numba_support`."""
    if name in ("RowsType", "_make_rows", "rows_type"):
        from . import _numba_support

        return getattr(_numba_support, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["Rows"]
