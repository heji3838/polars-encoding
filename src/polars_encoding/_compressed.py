"""Read and write compressed CSV files, including those inside zip archives."""

from __future__ import annotations

import time
import zipfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, cast

import polars as pl

from polars_encoding._deflate import ParallelDeflate
from polars_encoding._scan import (
    Opener,
    is_compressed,
    open_path,
    register,
    scan_csv_encoding,
)
from polars_encoding._sink import replacing, sink_csv_encoding
from polars_encoding._zip_members import ZipMember, expand_source, find_members

# Options that decide the types. Once decided, they are passed on as `schema`
_TYPING = (
    "schema",
    "schema_overrides",
    "infer_schema",
    "infer_schema_length",
    "infer_schema_files",
)

_FORMATS = {".zip": "zip", ".gz": "gzip", ".zst": "zstd", ".zstd": "zstd"}


@dataclass(frozen=True)
class _CompressedFile:
    """A gzip, zlib or zstd file, for reading it together with zip archives."""

    path: Path

    @property
    def label(self) -> str:
        return self.path.as_posix()

    def __call__(self) -> IO[bytes]:
        return open_path(self.path)


def scan_csv_compressed(
    source: str | Path | Sequence[str | Path],
    *,
    member: str | None = None,
    name_encoding: str | None = None,
    encoding: str = "utf8",
    **options: Any,
) -> pl.LazyFrame:
    """
    Lazily read compressed CSV files, without extracting them first.

    zip, gzip, zlib and zstd are supported. The format is detected from the content of
    the file, not from its name.

    Apart from the parameters below, this takes the same options as
    :func:`scan_csv_encoding`.

    Parameters
    ----------
    source
        The path of a compressed file, a glob pattern, or a list of these.
    member
        For zip archives, the name of the file inside the archive, or a pattern such as
        `"*.csv"`. It is applied to each archive. If omitted, each archive must contain
        exactly one CSV file. Several files are concatenated and must have the same
        columns.
    name_encoding
        For zip archives, the encoding of the file names inside the archive. By default,
        names that are not marked as UTF-8 are read as UTF-8 if possible, and otherwise
        as cp932.
    encoding
        The encoding of the CSV files. See :func:`scan_csv_encoding`.
    options
        Options of :func:`polars.scan_csv`. With `include_file_paths`, the column
        contains the path of the file. For zip archives, the name inside the archive
        follows the path.

    Notes
    -----
    Zip archives that are encrypted, or compressed with another method than the usual
    Deflate, cannot be read.

    zstd requires Python 3.14 or later, unless the files are UTF-8 and are read without
    any zip archives.

    Examples
    --------
    >>> scan_csv_compressed("data.zip", encoding="cp932")  # doctest: +SKIP
    >>> scan_csv_compressed("data_*.csv.gz", encoding="cp932")  # doctest: +SKIP
    >>> scan_csv_compressed("*.zip", member="*.csv")  # doctest: +SKIP
    """
    paths = expand_source(source, options.pop("glob", True))
    zips = {p for p in paths if not is_compressed(p)}
    if not zips:
        for name, value in (("member", member), ("name_encoding", name_encoding)):
            if value is not None:
                msg = f"{name} can only be used with zip archives"
                raise ValueError(msg)
        # Pass the paths, so that UTF-8 files are left to Polars, which is faster
        names = [p.as_posix() for p in paths]
        return scan_csv_encoding(names, encoding=encoding, glob=False, **options)

    files: list[ZipMember | _CompressedFile] = []
    for path in paths:
        if path in zips:
            files += find_members(path, member, name_encoding, use_glob=False)
        else:
            files.append(_CompressedFile(path))
    path_column = options.pop("include_file_paths", None)
    if path_column is None:
        return scan_csv_encoding(list[Opener](files), encoding=encoding, **options)
    return _scan_with_paths(files, path_column, encoding, options)


def _scan_with_paths(
    files: list[ZipMember | _CompressedFile],
    path_column: str,
    encoding: str,
    options: dict[str, Any],
) -> pl.LazyFrame:
    """Read the files one by one and add a column that tells where rows come from."""
    if options.get("with_column_names") is not None:
        msg = "include_file_paths cannot be combined with with_column_names"
        raise ValueError(msg)
    n_rows = options.pop("n_rows", None)
    index_name = options.pop("row_index_name", None)
    index_offset = options.pop("row_index_offset", 0)

    # Infer the types for all files together. Inferring per file and casting later would
    # turn "001" into "1"
    whole = scan_csv_encoding(
        list[Opener](files), encoding=encoding, n_rows=n_rows, **options
    )
    schema = whole.collect_schema()
    if path_column in schema:
        msg = f"the CSV files already have a column named {path_column!r}"
        raise pl.exceptions.DuplicateError(msg)

    rest = {k: v for k, v in options.items() if k not in _TYPING}

    # pl.concat would start reading all files at once, which uses more memory and can
    # hang with many files, so read them one after another
    def read(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        limit: int | None,
        _batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        needed = _needed_columns(list(schema), with_columns, predicate)
        for file in files:
            lf = scan_csv_encoding(file, encoding=encoding, schema=schema, **rest)
            lf = lf.select(needed)
            if limit is not None:
                lf = lf.head(limit)
            for batch in lf.collect_batches(engine="streaming"):
                if limit is not None:  # the limit counts rows before the filter
                    limit -= batch.height
                df = batch.with_columns(pl.lit(file.label).alias(path_column))
                if predicate is not None:
                    df = df.filter(predicate)
                if with_columns is None:
                    yield df
                elif with_columns:
                    yield df.select(with_columns)
                else:  # no columns are needed, for example to count the rows
                    yield pl.DataFrame(height=df.height)
            if limit == 0:
                return

    schema_with_path = pl.Schema({**schema, path_column: pl.String()})
    lf = register(read, schema_with_path, "SCAN_CSV_COMPRESSED")
    if n_rows is not None:
        lf = lf.head(n_rows)
    if index_name is not None:
        lf = lf.with_row_index(index_name, index_offset)
    return lf


def sink_csv_compressed(
    lf: pl.LazyFrame | pl.DataFrame,
    path: str | Path,
    *,
    member: str | None = None,
    compression_level: int | None = None,
    encoding: str = "utf8",
    **options: Any,
) -> None:
    """
    Write a compressed CSV file.

    The extension of `path` decides the format: `.zip`, `.gz` (gzip), or `.zst` or
    `.zstd` (zstd).

    Apart from the parameters below, this takes the same options as
    :func:`sink_csv_encoding`.

    Parameters
    ----------
    lf
        The data to write.
    path
        The path of the compressed file. An existing file is replaced, and a zip archive
        then contains only the new CSV file.
    member
        For zip archives, the name of the file inside the archive. By default, this is
        the name of the archive with the extension `.csv`.
    compression_level
        The level of compression, from 0 to 9 for zip and gzip. Higher levels are slower
        and give smaller files.
    encoding
        The encoding of the CSV file. See :func:`sink_csv_encoding`.
    options
        Options of :meth:`polars.LazyFrame.sink_csv`. `compression` and
        `check_extension` are not supported.

    Notes
    -----
    zstd requires Python 3.14 or later, unless the encoding is UTF-8.

    Examples
    --------
    >>> sink_csv_compressed(lf, "data.zip", encoding="cp932")  # doctest: +SKIP
    >>> sink_csv_compressed(lf, "data.csv.gz", encoding="cp932")  # doctest: +SKIP
    """
    for name in ("compression", "check_extension"):
        if name in options:
            msg = f"{name} is not supported: the extension of the path decides"
            raise ValueError(msg)
    path = Path(path)
    compression = _FORMATS.get(path.suffix.lower())
    if compression is None:
        msg = f"the extension must be .zip, .gz, .zst or .zstd: {path}"
        raise ValueError(msg)
    if compression != "zip":
        if member is not None:
            msg = "member can only be used with zip archives"
            raise ValueError(msg)
        sink_csv_encoding(
            lf,
            path,
            encoding=encoding,
            compression=compression,
            compression_level=compression_level,
            check_extension=False,
            **options,
        )
        return

    if member is None:
        member = path.stem.removesuffix(".csv") + ".csv"
    elif not member or member.endswith(("/", "\\")):
        msg = f"member must be the name of a file, not {member!r}"
        raise ValueError(msg)
    if compression_level is not None and not 0 <= compression_level <= 9:
        msg = f"compression_level must be from 0 to 9, not {compression_level}"
        raise ValueError(msg)
    info = zipfile.ZipInfo(member, time.localtime()[:6])
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16  # permissions when extracted on macOS or Linux
    mkdir, sync = options.pop("mkdir", False), options.pop("sync_on_close", None)
    with (
        replacing(path, mkdir=mkdir, sync=sync is not None) as f,
        zipfile.ZipFile(f, "w") as archive,
        # The size is not known yet, and may be more than 4 GB
        archive.open(info, "w", force_zip64=True) as out,
    ):
        # Without this, zipfile would compress on one thread
        cast(Any, out)._compressor = ParallelDeflate(compression_level)
        sink_csv_encoding(lf, out, encoding=encoding, **options)


def _needed_columns(
    columns: list[str], with_columns: list[str] | None, predicate: pl.Expr | None
) -> list[str]:
    """Return the columns to read. At least one, so that rows can be counted."""
    if with_columns is None:
        return columns
    used = {
        *with_columns,
        *(predicate.meta.root_names() if predicate is not None else []),
    }
    return [c for c in columns if c in used] or columns[:1]
