"""Choose the files to read inside zip archives, and open them."""

from __future__ import annotations

import glob
import io
import unicodedata
import zipfile
import zlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import IO, cast

UTF8_FLAG = 0x800  # the name is marked as UTF-8
ENCRYPTED_FLAG = 0x1
AES_METHOD = 99
MAX_LISTED = 20

READABLE_METHODS = {
    zipfile.ZIP_STORED,
    zipfile.ZIP_DEFLATED,
    zipfile.ZIP_BZIP2,
    zipfile.ZIP_LZMA,
    getattr(zipfile, "ZIP_ZSTANDARD", zipfile.ZIP_STORED),  # Python 3.14 or later
}


@dataclass(frozen=True)
class ZipMember:
    """A file inside a zip archive."""

    zip_path: Path
    name: str
    info: zipfile.ZipInfo

    @property
    def label(self) -> str:
        """The archive and the file, for error messages and `include_file_paths`."""
        return f"{self.zip_path.as_posix()}/{self.name}"

    def __call__(self) -> IO[bytes]:
        """Open the file, so that this can be passed to scan_csv_encoding."""
        return self.open()

    def open(self) -> IO[bytes]:
        """Open the file for reading, decompressing on the way."""
        # The archive stays open until the returned file is closed
        with zipfile.ZipFile(self.zip_path) as zf:
            return cast(IO[bytes], _MemberReader(zf.open(self.info), self.label))


class _MemberReader(io.BufferedIOBase):
    """Names the file when the archive turns out to be corrupt while reading."""

    def __init__(self, file: IO[bytes], label: str) -> None:
        self._file = file
        self._label = label

    def readable(self) -> bool:
        return True

    def read(self, size: int | None = -1, /) -> bytes:
        try:
            return self._file.read(-1 if size is None else size)
        except (zipfile.BadZipFile, zlib.error, EOFError) as e:
            msg = f"corrupt data in zip archive: {self._label} ({e})"
            raise ValueError(msg) from e

    def close(self) -> None:
        self._file.close()
        super().close()


def find_members(
    source: str | Path | Sequence[str | Path],
    member: str | None = None,
    name_encoding: str | None = None,
    *,
    use_glob: bool = True,
) -> list[ZipMember]:
    """Return the files to read, in the order of the archives and then by name.

    Without `member`, each archive must contain exactly one CSV file. With `member`,
    each archive must contain a file that matches.
    """
    return [
        found
        for path in expand_source(source, use_glob)
        for found in _select(path, _list_files(path, name_encoding), member)
    ]


def expand_source(
    source: str | Path | Sequence[str | Path], use_glob: bool
) -> list[Path]:
    items = [source] if isinstance(source, (str, Path)) else list(source)
    if not items:
        msg = "no files given"
        raise ValueError(msg)

    paths: list[Path] = []
    for item in items:
        path = Path(item).expanduser()
        if path.is_file():  # a real name with [ ] takes precedence over a pattern
            paths.append(path)
        elif use_glob and (
            matches := [
                p
                for p in map(Path, glob.glob(str(path), recursive=True))
                if p.is_file()
            ]
        ):
            paths.extend(sorted(matches))
        else:
            msg = f"file not found: {item}"
            raise FileNotFoundError(msg)
    return paths


def _list_files(path: Path, name_encoding: str | None) -> list[ZipMember]:
    try:
        with zipfile.ZipFile(path) as zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
    except zipfile.BadZipFile as e:
        msg = f"not a zip, gzip, zlib or zstd file: {path}"
        raise ValueError(msg) from e

    names = _decode_names(path, infos, name_encoding)
    # If a name occurs twice, use the last one, like zipfile
    files = {
        name: ZipMember(path, name, info)
        for name, info in zip(names, infos, strict=True)
        if not _is_macos_extra(name)
    }
    return sorted(files.values(), key=lambda m: m.name)


def _decode_names(
    path: Path, infos: list[zipfile.ZipInfo], name_encoding: str | None
) -> list[str]:
    # zipfile reads unmarked names as cp437, which maps every byte, so this undoes it
    raw = {
        i: info.orig_filename.encode("cp437")
        for i, info in enumerate(infos)
        if not _has_unicode_name(info)
    }
    if name_encoding is None:
        # One archive is usually made by one tool, so decide for all names together
        encoding = "utf-8" if _all_decodable(raw.values(), "utf-8") else "cp932"
        if not _all_decodable(raw.values(), encoding):
            encoding = "cp437"
    else:
        encoding = name_encoding
        if not _all_decodable(raw.values(), encoding):
            msg = (
                f"cannot decode the file names as {encoding}: {path}\n"
                "Omit name_encoding or give another encoding."
            )
            raise ValueError(msg)
    return [
        raw[i].decode(encoding).replace("\\", "/") if i in raw else info.filename
        for i, info in enumerate(infos)
    ]


def _has_unicode_name(info: zipfile.ZipInfo) -> bool:
    if info.flag_bits & UTF8_FLAG:
        return True
    # Some archives store the UTF-8 name in an extra field instead. zipfile puts it in
    # `filename`
    return info.filename.replace("\\", "/") != info.orig_filename.replace("\\", "/")


def _all_decodable(names: Iterable[bytes], encoding: str) -> bool:
    try:
        for name in names:
            name.decode(encoding)
    except UnicodeDecodeError:
        return False
    return True


def _is_macos_extra(name: str) -> bool:
    # Metadata that macOS adds to archives. These are not CSV files
    return name.startswith("__MACOSX/") or name.rsplit("/", 1)[-1].startswith("._")


def _key(name: str) -> str:
    # Ignore case, and the decomposed accents in archives made on macOS
    return unicodedata.normalize("NFC", name).casefold()


def _select(path: Path, files: list[ZipMember], member: str | None) -> list[ZipMember]:
    if member is None:
        found = [m for m in files if m.name.lower().endswith(".csv")]
        if len(found) > 1:
            raise ValueError(
                f"{path} contains {len(found)} CSV files:\n{_listing(found)}\n"
                'Choose one with `member`, or use member="*.csv" to read them all.'
            )
        problem = "no CSV file"
    else:
        found = (
            [m for m in files if m.name == member]
            or [m for m in files if _key(m.name) == _key(member)]
            or [m for m in files if fnmatchcase(_key(m.name), _key(member))]
        )
        problem = f"no file matches {member!r}"

    if not found:
        msg = f"{problem} in {path}\nFiles in the archive:\n{_listing(files)}"
        raise ValueError(msg)
    for m in found:
        _check_readable(m)
    return found


def _listing(files: list[ZipMember]) -> str:
    lines = [f"  {m.name}" for m in files[:MAX_LISTED]] or ["  (none)"]
    if len(files) > MAX_LISTED:
        lines.append(f"  ... and {len(files) - MAX_LISTED} more")
    return "\n".join(lines)


def _check_readable(m: ZipMember) -> None:
    method = m.info.compress_type
    if m.info.flag_bits & ENCRYPTED_FLAG or method == AES_METHOD:
        reason = "encrypted zip archives are not supported"
    elif method not in READABLE_METHODS:
        name = "Deflate64" if method == 9 else "unknown"
        reason = f"unsupported compression method {method} ({name})"
    else:
        return
    msg = f"{reason}: {m.label}\nExtract the archive first, then read the CSV file."
    raise ValueError(msg)
