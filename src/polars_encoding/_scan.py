"""Lazily read CSV files that are not UTF-8.

The file is read in pieces. Each piece is decoded, cut at a row boundary, and
handed to ``pl.scan_csv`` as UTF-8, so parsing and type inference stay in Polars.
"""

from __future__ import annotations

import codecs
import glob as globlib
import importlib
import inspect
import os
import zlib
from collections.abc import Callable, Iterator
from itertools import chain
from pathlib import Path
from typing import IO, Any, cast

import polars as pl
from polars.io.plugins import register_io_source

from polars_encoding import _encodings
from polars_encoding._rust import BadBytes, BadData, Reader

Opener = Callable[[], IO[bytes]]
Source = str | Path | Opener

_FIRST_READ = 1 << 20  # small, so that head() returns quickly
_MAX_READ = 1 << 25  # upper limit for one read, in bytes
_COMPRESSED_READ = 1 << 18  # bytes to read at a time from a compressed file

# The first bytes of compressed files
_GZIP = b"\x1f\x8b"
_ZLIB = (b"\x78\x01", b"\x78\x9c", b"\x78\xda")
_ZSTD = b"\x28\xb5\x2f\xfd"
_MAGIC = (_GZIP, *_ZLIB, _ZSTD)

_PARAMS = inspect.signature(pl.scan_csv).parameters
_UNSUPPORTED = (
    "storage_options",
    "credential_provider",
    "extra_columns",
    "missing_columns",
)
# Options that only apply to the start of a file, not to its later pieces
_HEAD_ONLY = (
    "has_header",
    "skip_rows",
    "skip_lines",
    "skip_rows_after_header",
    "with_column_names",
    "new_columns",
    "raise_if_empty",
)
# Options that decide the types. Once decided, they are passed on as `schema`
_TYPING = (
    "schema",
    "schema_overrides",
    "infer_schema",
    "infer_schema_length",
    "infer_schema_files",
)


def scan_csv_encoding(
    source: Source | list[str] | list[Path] | list[Opener],
    *,
    encoding: str = "utf8",
    **options: Any,
) -> pl.LazyFrame:
    """
    Lazily read CSV files in any text encoding known to Python.

    Apart from the parameters below, this takes the same options as
    :func:`polars.scan_csv`, with the same names, defaults and meaning.

    Parameters
    ----------
    source
        A path, a glob pattern, a directory, or a function that opens and returns a
        binary file, or a list of these. The function is called once to infer the
        types and again on every `collect`. If it has a string attribute `label`,
        error messages use it as the file name.
    encoding
        The encoding of the file, such as `"cp932"` or `"cp1252"`. By default, bytes
        that cannot be decoded raise an error that gives the line number. Add
        `-lossy`, as in `"cp932-lossy"`, to replace them with `U+FFFD` instead.
    options
        Options of :func:`polars.scan_csv`. `storage_options`, `credential_provider`,
        `extra_columns` and `missing_columns` are not supported.
        `include_file_paths` cannot be used when `source` is a function.

    Notes
    -----
    Files compressed with gzip, zlib or zstd are decompressed as they are read. zstd
    requires Python 3.14 or later.

    Types are inferred when this function is called, not on `collect`. Bytes are only
    checked as far as the file is read, so `head` may not notice a later error.

    With `"utf8"` or `"utf8-lossy"`, paths are passed straight to `polars.scan_csv`.

    Examples
    --------
    >>> scan_csv_encoding("data_*.csv", encoding="cp932")  # doctest: +SKIP
    """
    for name in options:
        if name in _UNSUPPORTED:
            msg = f"scan_csv_encoding() does not support the option {name!r}"
            raise ValueError(msg)
        if name not in _PARAMS:
            msg = f"scan_csv_encoding() got an unexpected keyword argument {name!r}"
            raise TypeError(msg)

    sources: list[Any] = source if isinstance(source, list) else [source]
    for s in sources:
        if not (isinstance(s, (str, Path)) or callable(s)):
            msg = (
                "source must be a path or a function that opens a binary file, "
                f"not {type(s).__name__}"
            )
            raise TypeError(msg)
    has_opener = any(callable(s) for s in sources)
    if has_opener and options.get("include_file_paths") is not None:
        msg = "include_file_paths cannot be used when source is a function"
        raise ValueError(msg)

    codec, errors = parse_encoding(encoding)
    if codec == "utf-8" and not has_opener:
        polars_encoding = "utf8" if errors == "strict" else "utf8-lossy"
        return pl.scan_csv(source, encoding=polars_encoding, **options)  # type: ignore[arg-type]

    # These can be expressed as operations on the result, so leave them to Polars
    n_rows = options.pop("n_rows", None)
    index_name = options.pop("row_index_name", None)
    index_offset = options.pop("row_index_offset", 0)
    path_column = options.pop("include_file_paths", None)
    use_glob = options.pop("glob", True)

    reader = _Reader(codec, errors, options)
    files = [f for s in sources for f in _expand(s, use_glob)]
    csv_schema = reader.infer(files, n_rows)
    extra = {path_column: pl.String()} if path_column is not None else {}
    schema = pl.Schema({**csv_schema, **extra})

    def read(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        limit: int | None,
        _batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        for file in files:
            for part in reader.parts(file, csv_schema):
                lf = part
                if path_column is not None:
                    lf = lf.with_columns(pl.lit(str(file)).alias(path_column))
                if limit is not None:
                    # The limit counts rows before the filter, so read first
                    df = reader.collect(lf.head(limit), file)
                    limit -= df.height
                    lf = df.lazy()
                if predicate is not None:
                    lf = lf.filter(predicate)
                if with_columns:
                    lf = lf.select(with_columns)
                elif with_columns is not None:
                    # No columns are needed, for example to count the rows
                    lf = lf.select(next(iter(csv_schema)))
                df = reader.collect(lf, file)
                yield pl.DataFrame(height=df.height) if with_columns == [] else df
                if limit == 0:
                    return

    out = register(read, schema, "SCAN_CSV_ENCODING")
    if n_rows is not None:
        out = out.head(n_rows)
    if index_name is not None:
        out = out.with_row_index(index_name, index_offset)
    return out


def register(
    read: Callable[..., Iterator[pl.DataFrame]], schema: pl.Schema, name: str
) -> pl.LazyFrame:
    """Register an IO source. `name` is shown by `explain` in Polars 2.0 and later."""
    extra: dict[str, Any] = {}
    if "explain_name" in inspect.signature(register_io_source).parameters:
        extra["explain_name"] = name
    return register_io_source(read, schema=schema, **extra)


def parse_encoding(encoding: str) -> tuple[str, str]:
    """Return Python's name for the encoding and how to treat bad characters."""
    name, errors = encoding, "strict"
    if encoding.endswith("-lossy"):
        name, errors = encoding.removesuffix("-lossy"), "replace"
    try:
        " ".encode(name)  # also rejects codecs that are not text, such as base64
        codecs.getincrementaldecoder(name)
    except LookupError as e:
        msg = f"unknown encoding: {encoding!r} (examples: 'cp932', 'cp932-lossy')"
        raise ValueError(msg) from e
    return codecs.lookup(name).name, errors


def _expand(source: Any, use_glob: bool) -> list[Any]:
    """Expand directories and glob patterns into sorted paths, like Polars."""
    if callable(source):
        return [source]
    path = os.path.expanduser(source)
    if os.path.isdir(path):
        pattern = os.path.join(globlib.escape(path), "**", "*")
    elif use_glob and globlib.has_magic(path):
        pattern = path
    else:
        return [_slashes(path)]
    found = [
        _slashes(p) for p in globlib.glob(pattern, recursive=True) if os.path.isfile(p)
    ]
    if not found:
        msg = f"no files found: {path}"
        raise pl.exceptions.ComputeError(msg)
    return sorted(found)


def _slashes(path: str) -> str:
    return path.replace("\\", "/") if os.name == "nt" else path


def _label(file: Any) -> str:
    """Return the name to show in error messages."""
    if callable(file):
        label = getattr(file, "label", None)
        return label if isinstance(label, str) else "CSV data"
    return os.path.basename(file)


def _open(file: Any) -> IO[bytes]:
    return file() if callable(file) else open_path(file)  # type: ignore[return-value]


def open_path(path: str | Path) -> IO[bytes]:
    """Open a file. Of the compressed ones, only gzip is decompressed here."""
    with open(path, "rb") as f:
        is_gzip = f.read(len(_GZIP)) == _GZIP
    return cast(IO[bytes], Reader.gzip(path)) if is_gzip else open(path, "rb")


def _read_blocks(f: IO[bytes], label: str) -> Iterator[bytes]:
    """Read piece by piece, decompressing if the content looks compressed."""
    try:
        yield from _decompressed_blocks(f)
    except (BadData, EOFError, zlib.error) as e:
        msg = f"{label}: the compressed data is corrupt ({e})"
        raise pl.exceptions.ComputeError(msg) from e


def _decompressed_blocks(f: IO[bytes]) -> Iterator[bytes]:
    start = b""
    while len(start) < 4 and (more := f.read(4 - len(start))):
        start += more
    size = min(_FIRST_READ, _MAX_READ)
    new = _decompressor(start)
    if new is None:
        start += f.read(max(size - len(start), 0))
        for i in range(0, len(start), size):
            yield start[i : i + size]
        while block := f.read(size):
            yield block
            size = min(size * 4, _MAX_READ)
        return

    # Data grows when decompressed, so read little and collect up to `size`
    data, out, decoder = start, bytearray(), new()
    while data:
        out += decoder.decompress(data)
        if decoder.eof:  # another compressed member may follow
            data = decoder.unused_data or f.read(_COMPRESSED_READ)
            if data:
                decoder = new()
        else:
            data = f.read(_COMPRESSED_READ)
        if len(out) >= size:
            yield bytes(out)
            out.clear()
            size = min(size * 4, _MAX_READ)
    if not decoder.eof:
        raise EOFError("truncated")
    if out:
        yield bytes(out)


def is_compressed(path: Path) -> bool:
    """Tell whether the file is compressed with gzip, zlib or zstd."""
    with open(path, "rb") as f:
        start = f.read(4)
    return start.startswith(_MAGIC)


def _decompressor(start: bytes) -> Callable[[], Any] | None:
    """Detect the compression from the first 4 bytes."""
    if start.startswith(_GZIP):
        return lambda: zlib.decompressobj(wbits=31)
    if start.startswith(_ZLIB):
        return zlib.decompressobj
    if start.startswith(_ZSTD):
        try:
            zstd = importlib.import_module("compression.zstd")
        except ImportError as e:
            msg = "reading zstd-compressed files requires Python 3.14 or later"
            raise ValueError(msg) from e
        return zstd.ZstdDecompressor
    return None


class _Reader:
    """Cuts a file into UTF-8 pieces at row boundaries and passes them to Polars."""

    def __init__(self, codec: str, errors: str, options: dict[str, Any]) -> None:
        self.codec = codec
        self.errors = errors
        self.options = options
        self.eol = self._get("eol_char").encode()
        self.quote = (self._get("quote_char") or "").encode()
        self.comment = (self._get("comment_prefix") or "").encode()
        self.line = 1  # line of the file where the current piece starts
        self.header = b""  # a placeholder for all pieces but the first

    def _get(self, name: str) -> Any:
        return self.options.get(name, _PARAMS[name].default)

    # --- types ---

    def infer(self, files: list[Any], n_rows: int | None) -> pl.Schema:
        """Let Polars infer the types from the start of the files."""
        length = self._get("infer_schema_length") if self._get("infer_schema") else 0
        samples = [
            self._sample(f, length) for f in files[: self._get("infer_schema_files")]
        ]
        lf = pl.scan_csv(
            samples if len(samples) > 1 else samples[0], n_rows=n_rows, **self.options
        )
        return lf.collect_schema()

    def _sample(self, file: Any, length: int | None) -> bytes:
        buf = b""
        for text in self._utf8(file):
            buf += text
            if length is not None:
                end = self._rows_end(buf, self._head_rows() + length)
                if end is not None:
                    return buf[:end]
        return buf

    # --- reading ---

    def parts(self, file: Any, schema: pl.Schema) -> Iterator[pl.LazyFrame]:
        head = {k: v for k, v in self.options.items() if k not in _TYPING}
        body = {k: v for k, v in head.items() if k not in _HEAD_ONLY}
        names = list(schema)
        self.header = b""
        self.line = 1
        for chunk, lines in self._chunks(file):
            if not self.header:
                args = head
                if self._file_names(chunk, head) == names:
                    # Renaming options cannot be combined with `schema`, so pass the
                    # final names instead
                    args = {k: v for k, v in head.items() if k != "with_column_names"}
                    args["new_columns"] = names
                # Later pieces get a placeholder header. Without it, the first row of
                # the piece would decide the number of columns
                mark = "x" if self.comment.startswith(b"h") else "h"
                columns = self._get("separator").join(
                    f"{mark}{i}" for i in range(len(names))
                )
                self.header = columns.encode() + self.eol
                yield pl.scan_csv(chunk, schema=schema, **args)
            else:
                yield pl.scan_csv(chunk, schema=schema, new_columns=names, **body)
            self.line += lines

    def _file_names(self, chunk: bytes, head: dict[str, Any]) -> list[str]:
        """Return the column names of a file, after any renaming options."""
        return pl.scan_csv(chunk, infer_schema=False, **head).collect_schema().names()

    def collect(self, lf: pl.LazyFrame, file: Any) -> pl.DataFrame:
        try:
            return lf.collect()
        except pl.exceptions.ComputeError as e:
            # Polars reports offsets within the piece, so add the place in the file
            msg = (
                f"{e}\n\n(while reading {_label(file)} from line {self.line}; the "
                "offset above is relative to that line)"
            )
            raise pl.exceptions.ComputeError(msg) from e

    def _chunks(self, file: Any) -> Iterator[tuple[bytes, int]]:
        """Return pieces that end at a row boundary, and their number of lines.

        All but the first start with `self.header`.
        """
        buf = b""
        started = False  # whether the header has been passed on
        # Comments may contain quotes that do not count, which Rust does not handle
        cut = not (self.comment and self.quote)
        with _open(file) as f:
            text = _Text(self.codec, self.errors, self.eol, _label(file))
            # The empty piece at the end tells the decoder to finish
            for raw in chain(_read_blocks(f, _label(file)), [b""]):
                if started and cut:
                    done = text.rows(raw, self.header, buf, self.quote)
                    if done is not None:
                        piece, buf, lines = done
                        if piece:
                            yield piece, lines
                        continue
                new = text.convert(raw)
                if not new:
                    continue
                buf += new
                if not started and self._rows_end(buf, self._head_rows()) is None:
                    continue
                start = 0 if started else self._skip_lines_end(buf)
                end = self._last_row_end(buf, start)
                if end > start:
                    head = self.header if started else b""
                    started = True
                    yield head + buf[:end], buf.count(self.eol, 0, end)
                    buf = buf[end:]
        if buf or not started:
            yield (self.header if started else b"") + buf, buf.count(self.eol)

    # --- row boundaries ---

    def _head_rows(self) -> int:
        """Return the number of rows up to the first data row, without skip_lines."""
        return (
            self._get("skip_rows")
            + self._get("skip_rows_after_header")
            + int(self._get("has_header"))
            + 1
        )

    def _skip_lines_end(self, buf: bytes) -> int:
        """Return where the lines of `skip_lines` end, or -1. Quotes are ignored."""
        pos = 0
        for _ in range(self._get("skip_lines")):
            pos = buf.find(self.eol, pos) + 1
            if pos == 0:
                return -1
        return pos

    def _rows_end(self, buf: bytes, n: int) -> int | None:
        """Return where the first `n` rows end, or None if `buf` is too short.

        Comments and empty lines are not counted.
        """
        pos = self._skip_lines_end(buf)
        if pos < 0:
            return None
        count = 0
        while count < n:
            start, quotes = pos, 0
            while True:
                end = buf.find(self.eol, pos) + 1
                if end == 0:
                    return None
                comment = bool(self.comment) and buf.startswith(self.comment, start)
                if self.quote and not comment:
                    quotes += buf.count(self.quote, pos, end)
                pos = end
                if quotes % 2 == 0:
                    break
            if not comment and buf[start:end].strip(b"\r\n" + self.eol):
                count += 1
        return pos

    def _last_row_end(self, buf: bytes, pos: int) -> int:
        """Return the end of the last complete row at or after `pos`, or `pos`."""
        if self.comment and self.quote:
            # Quotes in comments do not count, so step over the comments one by one
            mark = self.eol + self.comment
            at, quotes, search = pos, 0, pos
            while True:
                if search == pos and buf.startswith(self.comment, pos):
                    found = pos
                else:
                    found = buf.find(mark, search) + 1
                    if found == 0:
                        break
                quotes += buf.count(self.quote, at, found)
                at = found
                search = found
                if quotes % 2 == 0:  # outside quotes, so it is a comment
                    end = buf.find(self.eol, found) + 1
                    if end == 0:
                        return found
                    pos = at = search = end
                    quotes = 0
        end = buf.rfind(self.eol, pos) + 1
        if end == 0:
            return pos
        if self.quote:
            quotes = buf.count(self.quote, pos, end)
            while quotes % 2:
                previous = buf.rfind(self.eol, pos, end - 1) + 1
                if previous == 0:
                    return pos
                quotes -= buf.count(self.quote, previous, end)
                end = previous
        return end

    # --- decoding ---

    def _utf8(self, file: Any) -> Iterator[bytes]:
        """Read the file piece by piece and convert it to UTF-8."""
        with _open(file) as f:
            text = _Text(self.codec, self.errors, self.eol, _label(file))
            # The empty piece at the end tells the decoder to finish
            for raw in chain(_read_blocks(f, _label(file)), [b""]):
                if out := text.convert(raw):
                    yield out


class _Text:
    """Converts the blocks of a file to UTF-8.

    The encoding decides whether Rust or Python does this, for the whole file.
    """

    def __init__(self, codec: str, errors: str, eol: bytes, label: str) -> None:
        self.codec = codec
        self.replace = errors == "replace"
        self.eol = eol
        self.label = label
        self.line = 1  # line of the file where the next block starts
        self.encoding = _encodings.find(codec) if len(eol) == 1 else None
        self.pending = b""  # for Rust, bytes that may be cut inside a character
        self.decoder = codecs.getincrementaldecoder(codec)(errors)

    def rows(
        self, raw: bytes, head: bytes, left: bytes, quote: bytes
    ) -> tuple[bytes, bytes, int] | None:
        """Convert, and cut at the end of the last complete row.

        Return `head` and the rows, the text after them, and the number of lines. None
        if Rust cannot do this.
        """
        if self.encoding is None or not raw:
            return None
        try:
            piece, left, self.pending, lines, converted = self.encoding.rows(
                head,
                left,
                self.pending,
                raw,
                self.replace,
                self.eol[0],
                quote[0] if quote else None,
                _encodings.READ_THREADS,
            )
        except BadBytes as e:
            raise self._error(*e.args) from None
        self.line += converted
        return piece, left, lines

    def convert(self, raw: bytes) -> bytes:
        """Convert a block. An empty block means that the file has ended."""
        if self.encoding is None:
            return self._convert_in_python(raw)
        try:
            out, self.pending, lines = self.encoding.decode(
                self.pending,
                raw,
                not raw,
                self.replace,
                self.eol[0],
                _encodings.READ_THREADS,
            )
        except BadBytes as e:
            raise self._error(*e.args) from None
        self.line += lines
        return out

    def _convert_in_python(self, raw: bytes) -> bytes:
        eol = self.eol.decode()
        state = self.decoder.getstate()
        try:
            text = self.decoder.decode(raw, final=not raw)
        except UnicodeDecodeError as e:
            # Decode the good part again to find the line number
            self.decoder.setstate(state)
            before = len(e.object) - len(raw)
            good = self.decoder.decode(raw[: max(e.start - before, 0)])
            raise self._error(good.count(eol), e.object[e.start : e.end]) from e
        self.line += text.count(eol)
        return text.encode()

    def _error(self, lines: int, bad: bytes) -> pl.exceptions.ComputeError:
        return pl.exceptions.ComputeError(
            f"{self.label}, line {self.line + lines}: cannot decode byte "
            f"{bad.hex(' ')} as {self.codec}. Check the encoding, or use "
            f'encoding="{self.codec}-lossy" to replace such bytes.'
        )
