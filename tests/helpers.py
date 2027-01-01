"""Helpers shared by the tests.

Most tests compare against Polars itself: the same text is written once as UTF-8 and
read with `pl.scan_csv`, and once in another encoding and read with this package.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import polars as pl

from polars_encoding import _scan

DEFAULT_READS = (_scan._FIRST_READ, _scan._MAX_READ)

Op = Callable[[pl.LazyFrame], pl.LazyFrame]

OPS: dict[str, Op] = {
    "all": lambda lf: lf,
    "head": lambda lf: lf.head(3),
    "slice": lambda lf: lf.slice(55, 20),
    "filter": lambda lf: lf.filter(pl.nth(0).is_not_null()).select(pl.last()),
    "head, filter": lambda lf: lf.head(70).filter(pl.nth(-1).is_not_null()),
    "count": lambda lf: lf.select(pl.len()),
    "first column": lambda lf: lf.select(pl.first()),
}
# If a file has errors, the result of the others depends on how far it is read
FULL_READ = {"all": OPS["all"]}


def set_read(size: int | None) -> None:
    """Read `size` bytes at a time, so that files are cut in many places."""
    first, largest = DEFAULT_READS if size is None else (size, size)
    _scan._FIRST_READ, _scan._MAX_READ = first, largest


def attempt(fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except Exception as e:
        return e


def same(want: Any, got: Any) -> bool:
    if isinstance(want, pl.DataFrame) and isinstance(got, pl.DataFrame):
        return want.schema == got.schema and want.equals(got)
    return isinstance(want, Exception) and type(want) is type(got)


def assert_same_as_polars(
    real: Callable[[], pl.LazyFrame],
    ours: Callable[[], pl.LazyFrame],
    *,
    sizes: tuple[int | None, ...],
    ops: dict[str, Op] = OPS,
) -> None:
    for name, op in ops.items():
        want = attempt(lambda op=op: op(real()).collect())
        for size in sizes:
            set_read(size)
            got = attempt(lambda op=op: op(ours()).collect())
            assert same(want, got), f"{name}, {size} bytes\n{want!r}\n{got!r}"


def table(start: int, n: int, *, header: bool = True) -> str:
    """Rows with nulls, and quoted values that contain newlines and quotes."""
    rows = "".join(
        f"ア{i % 3},{i if i % 7 else ''},{i / 2},2000-01-{i % 28 + 1:02d},"
        f'"イ {i}\n、""能"""\n'
        for i in range(start, start + n)
    )
    return ("列1,列2,列3,列4,列5\n" if header else "") + rows
