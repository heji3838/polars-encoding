"""Write CSV files that are not UTF-8.

Polars writes UTF-8 to a file object that converts the text on the way.
"""

from __future__ import annotations

import codecs
import gzip
import importlib
import inspect
import io
import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import IO, Any

import polars as pl

from polars_encoding import _encodings
from polars_encoding._deflate import ParallelDeflate
from polars_encoding._rust import BadCharacter
from polars_encoding._scan import parse_encoding

_PARAMS = inspect.signature(pl.LazyFrame.sink_csv).parameters
_UNSUPPORTED = ("storage_options", "credential_provider", "lazy")
_SUFFIXES = {"gzip": (".gz",), "zstd": (".zst", ".zstd")}


def sink_csv_encoding(
    lf: pl.LazyFrame | pl.DataFrame,
    path: str | Path | IO[bytes],
    *,
    encoding: str = "utf8",
    **options: Any,
) -> None:
    """
    Write a CSV file in any text encoding known to Python.

    Apart from the parameters below, this takes the same options as
    :meth:`polars.LazyFrame.sink_csv`, with the same names, defaults and meaning.

    Parameters
    ----------
    lf
        The data to write.
    path
        A path, or a binary file object to write to.
    encoding
        The encoding of the file, such as `"cp932"` or `"cp1252"`. By default,
        characters that the encoding does not have raise an error that gives the line
        number. Add `-lossy`, as in `"cp932-lossy"`, to replace them with `?` instead.
    options
        Options of :meth:`polars.LazyFrame.sink_csv`. `storage_options`,
        `credential_provider` and `lazy` are not supported.

    Notes
    -----
    The data is written to a temporary file in the same directory, which replaces
    `path` only when everything has been written. If writing fails, an existing file
    is left as it was. It is also safe to write to the file that is being read.

    Most encodings are converted by `encoding_rs`, which follows the Encoding Standard.
    In cp932, it does not have the wave dash (U+301C), or the user-defined characters
    (U+E000 to U+E757), which can be read but not written.

    Examples
    --------
    >>> sink_csv_encoding(lf, "data.csv", encoding="cp932")  # doctest: +SKIP
    """
    for name in options:
        if name in _UNSUPPORTED:
            msg = f"sink_csv_encoding() does not support the option {name!r}"
            raise ValueError(msg)
        if name not in _PARAMS or name in ("self", "path"):
            msg = f"sink_csv_encoding() got an unexpected keyword argument {name!r}"
            raise TypeError(msg)
    codec, errors = parse_encoding(encoding)
    if options.get("include_bom"):
        _check_bom(codec, encoding)
    lf = lf.lazy()

    if not isinstance(path, (str, Path)):
        if not hasattr(path, "write"):
            msg = (
                "path must be a path or a binary file object, "
                f"not {type(path).__name__}"
            )
            raise TypeError(msg)
        _write(lf, path, codec, errors, options)
        return

    compression = options.get("compression", "uncompressed")
    if options.pop("check_extension", True):
        _check_extension(str(path), compression)
    mkdir, sync = options.pop("mkdir", False), options.pop("sync_on_close", None)
    with replacing(path, mkdir=mkdir, sync=sync is not None) as f:
        _write(lf, f, codec, errors, options)


@contextmanager
def replacing(path: str | Path, *, mkdir: bool, sync: bool) -> Iterator[IO[bytes]]:
    """Open a temporary file, which replaces `path` if there has been no error."""
    target = Path(os.path.realpath(os.path.expanduser(path)))
    if mkdir:
        target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(temporary, "xb") as f:
            yield f
            if sync:
                f.flush()
                os.fsync(f.fileno())
        if target.exists():
            shutil.copymode(target, temporary)
        try:
            os.replace(temporary, target)
        except PermissionError as e:
            msg = (
                f"could not replace {target}. Check that no other program has it open. "
                "The existing file was not changed."
            )
            raise PermissionError(msg) from e
    finally:
        temporary.unlink(missing_ok=True)


def _check_bom(codec: str, encoding: str) -> None:
    if codec in ("utf-16", "utf-32", "utf-8-sig"):
        msg = f"{encoding!r} always writes a BOM, so include_bom is not needed"
        raise ValueError(msg)
    try:
        "\ufeff".encode(codec)
    except UnicodeEncodeError as e:
        msg = f"{encoding!r} has no BOM, so include_bom cannot be used"
        raise ValueError(msg) from e


def _check_extension(path: str, compression: str) -> None:
    """Check that the extension matches the compression, by the rules of Polars."""
    if compression == "uncompressed":
        if path.endswith((".gz", ".zst", ".zstd")):
            msg = f"set `compression` to write a compressed file: {path}"
        else:
            return
    elif path.endswith(_SUFFIXES.get(compression, ("",))):
        return
    else:
        expected = _SUFFIXES[compression][0]
        msg = f"expected the extension {expected} for {compression}: {path}"
    msg += " (set check_extension=False to write it anyway)"
    raise pl.exceptions.InvalidOperationError(msg)


def _write(
    lf: pl.LazyFrame, f: IO[bytes], codec: str, errors: str, options: dict[str, Any]
) -> None:
    if codec == "utf-8":
        lf.sink_csv(f, **options)
        return

    # Compression has to come after the conversion, so it cannot be left to Polars
    options = dict(options)
    compression = options.pop("compression", "uncompressed")
    level = options.pop("compression_level", None)
    with ExitStack() as stack:
        out: Any = f
        if compression == "gzip":
            level = 6 if level is None else level
            out = stack.enter_context(
                gzip.GzipFile(filename="", mode="wb", fileobj=f, compresslevel=level)
            )
            # Without this, gzip would compress on one thread
            out.compress = ParallelDeflate(level)
        elif compression == "zstd":
            out = stack.enter_context(_zstd_file(f, level))
        elif compression != "uncompressed":
            msg = (
                "compression must be 'uncompressed', 'gzip' or 'zstd', "
                f"not {compression!r}"
            )
            raise ValueError(msg)
        end = options.get("line_terminator", _PARAMS["line_terminator"].default)
        writer: Any = _Transcoder(out, codec, errors, end)
        try:
            lf.sink_csv(writer, **options)
        except Exception as e:
            # Polars wraps errors from the file object in OSError. Show the original
            if writer.error is not None:
                raise writer.error from e
            raise
        writer.finish()


def _zstd_file(f: IO[bytes], level: int | None) -> Any:
    try:
        zstd = importlib.import_module("compression.zstd")
    except ImportError as e:
        msg = "writing zstd-compressed files requires Python 3.14 or later"
        raise ValueError(msg) from e
    return zstd.ZstdFile(f, "wb", level=level)


class _Transcoder(io.RawIOBase):
    """A file object that takes UTF-8 and writes another encoding to `out`."""

    def __init__(self, out: IO[bytes], codec: str, errors: str, end: str) -> None:
        self.out = out
        self.codec = codec
        self.replace = errors == "replace"
        self.end = end
        self.line = 1
        self.error: Exception | None = None
        # The encoding decides whether Rust or Python converts, for the whole file
        self.encoding = _encodings.find(codec)
        self.pending = b""  # the start of a character that was cut
        self.encoder = codecs.getincrementalencoder(codec)(errors)

    def writable(self) -> bool:
        return True

    def write(self, data: Any, /) -> int:
        raw = self.pending + bytes(data)
        end = _last_character_end(raw)
        raw, self.pending = raw[:end], raw[end:]
        try:
            if self.encoding is not None:
                out, lines = self.encoding.encode(
                    raw, self.replace, self.end.encode(), _encodings.WRITE_THREADS
                )
            else:
                out = self.encoder.encode(raw.decode())
                lines = raw.count(self.end.encode())
            self.out.write(out)
        except BadCharacter as e:
            self.error = self._error(raw[: e.args[0]].decode(), raw[e.args[0] :])
            raise self.error from None
        except UnicodeEncodeError as e:
            self.error = self._error(e.object[: e.start], e.object[e.start :].encode())
            raise self.error from e
        except Exception as e:
            self.error = e
            raise
        self.line += lines
        return len(data)

    def _error(self, before: str, rest: bytes) -> pl.exceptions.ComputeError:
        bad = rest[:4].decode(errors="ignore")[0]
        return pl.exceptions.ComputeError(
            f"line {self.line + before.count(self.end)} of the output: {self.codec} "
            f"has no character {bad!r} (U+{ord(bad):04X}), found after "
            f'{before[-10:]!r}. Use encoding="{self.codec}-lossy" to replace such '
            'characters with "?".'
        )

    def finish(self) -> None:
        self.out.write(self.encoder.encode("", final=True))


def _last_character_end(raw: bytes) -> int:
    """Return where the last complete UTF-8 character ends."""
    for i in range(1, min(len(raw), 3) + 1):
        byte = raw[-i]
        if byte >= 0xC0:  # the first byte of a character of 2 to 4 bytes
            size = 2 if byte < 0xE0 else 3 if byte < 0xF0 else 4
            return len(raw) - i if size > i else len(raw)
        if byte < 0x80:
            break
    return len(raw)
