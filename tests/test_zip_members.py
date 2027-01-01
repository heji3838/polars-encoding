from __future__ import annotations

import contextlib
import copy
import io
import random
import unicodedata
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from polars_encoding import scan_csv_compressed
from polars_encoding._zip_members import ZipMember, find_members

BODY = b"ID,v\n1,10\n"


def make(path: Path, names: list[str]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.writestr(name, BODY)
    return path


def make_raw(path: Path, names: list[bytes]) -> Path:
    """Make an archive with these bytes as names, without marking them as UTF-8."""
    holders = [bytes([97 + i]) * len(n) for i, n in enumerate(names)]
    make(path, [h.decode() for h in holders])
    data = path.read_bytes()
    for holder, name in zip(holders, names, strict=True):
        assert data.count(holder) == 2
        data = data.replace(holder, name)
    path.write_bytes(data)
    return path


def patch(path: Path, local: int, central: int, value: int) -> Path:
    """Change one byte in both headers, to fake encryption or another compression."""
    data = bytearray(path.read_bytes())
    data[data.index(b"PK\x03\x04") + local] = value
    data[data.index(b"PK\x01\x02") + central] = value
    path.write_bytes(data)
    return path


def found(*args: Any, **kwargs: Any) -> list[str]:
    members = find_members(*args, **kwargs)
    for m in members:
        with m.open() as f:
            assert f.read() == BODY
    return [m.name for m in members]


@pytest.fixture
def many(tmp_path: Path) -> Path:
    names = ["b.csv", "a.CSV", "sub/c.csv", "x[1].csv", "r.txt"]
    return make(tmp_path / "many.zip", names)


def test_single_csv(tmp_path: Path) -> None:
    path = make(tmp_path / "one.zip", ["data.csv", "ア.txt"])
    assert found(path) == found(str(path)) == ["data.csv"]
    assert found(path, "ア.txt") == ["ア.txt"]


@pytest.mark.parametrize(
    ("member", "want"),
    [
        ("b.csv", ["b.csv"]),
        ("x[1].csv", ["x[1].csv"]),
        ("A.csv", ["a.CSV"]),
        ("*.csv", ["a.CSV", "b.csv", "sub/c.csv", "x[1].csv"]),
        ("sub/*", ["sub/c.csv"]),
    ],
)
def test_member(many: Path, member: str, want: list[str]) -> None:
    assert found(many, member) == want


def test_no_choice(many: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"contains 4 CSV files[\s\S]*sub/c.csv"):
        find_members(many)
    with pytest.raises(ValueError, match=r"no file matches 'z\.csv'[\s\S]*b\.csv"):
        find_members(many, "z.csv")
    with pytest.raises(ValueError, match="no CSV file"):
        find_members(make(tmp_path / "no.zip", ["r.txt"]))
    lots = make(tmp_path / "lots.zip", [f"{i:02}.csv" for i in range(30)])
    with pytest.raises(ValueError, match=r"19\.csv\n  \.\.\. and 10 more"):
        find_members(lots)


def test_macos_metadata(tmp_path: Path) -> None:
    names = ["a.csv", "__MACOSX/._a.csv", "._b.csv"]
    assert found(make(tmp_path / "a.zip", names)) == ["a.csv"]


@pytest.mark.parametrize("name", ["アイ_1.csv", "表ソ.csv", "イ/表.csv"])
def test_name_encoding(name: str, tmp_path: Path) -> None:
    path = tmp_path / "a.zip"
    for encoding in ("cp932", "utf-8"):
        make_raw(path, [name.encode(encoding)])
        assert found(path) == found(path, name_encoding=encoding) == [name]
    assert found(make(path, [name])) == [name]


def test_names_are_decoded_together(tmp_path: Path) -> None:
    # C2 A9 is valid in both encodings. The other name shows that it is cp932
    names = ["ﾂｩ.csv".encode("cp932"), "ア.txt".encode("cp932")]
    assert found(make_raw(tmp_path / "a.zip", names)) == ["ﾂｩ.csv"]


def test_decomposed_name(tmp_path: Path) -> None:
    name = unicodedata.normalize("NFD", "ガ.csv")
    path = make_raw(tmp_path / "a.zip", [name.encode()])
    assert found(path, "ガ.csv") == [name]


def test_wrong_name_encoding(tmp_path: Path) -> None:
    path = make_raw(tmp_path / "a.zip", ["ア.csv".encode("cp932")])
    with pytest.raises(ValueError, match="file names as utf-8"):
        find_members(path, name_encoding="utf-8")


def test_several_archives(tmp_path: Path) -> None:
    a, b = (
        make(tmp_path / "02.zip", ["b.csv"]),
        make(tmp_path / "01.zip", ["a.csv"]),
    )
    assert found(str(tmp_path / "*.zip")) == ["a.csv", "b.csv"]
    assert found([a, b]) == ["b.csv", "a.csv"]
    assert find_members(a)[0].label == f"{a.as_posix()}/b.csv"
    with pytest.raises(ValueError, match=r"01\.zip"):
        find_members([a, b], "b.csv")


def test_brackets_in_path(tmp_path: Path) -> None:
    assert found(str(make(tmp_path / "q[1].zip", ["k.csv"]))) == ["k.csv"]


def test_unreadable(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"missing\.zip"):
        find_members(tmp_path / "missing.zip")
    with pytest.raises(ValueError, match="no files given"):
        find_members([])
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="not a zip, gzip"):
        find_members(bad)
    with pytest.raises(ValueError, match="encrypted"):
        find_members(patch(make(tmp_path / "e.zip", ["a.csv"]), 6, 8, 1))
    with pytest.raises(ValueError, match=r"method 9 \(Deflate64\)"):
        find_members(patch(make(tmp_path / "f.zip", ["a.csv"]), 8, 10, 9))
    with zipfile.ZipFile(tmp_path / "g.zip", "w", zipfile.ZIP_BZIP2) as z:
        z.writestr("a.csv", BODY)
    with pytest.raises(ValueError, match=r"method 12 \(bzip2\)"):
        find_members(tmp_path / "g.zip")


def test_open_twice(tmp_path: Path) -> None:
    path = make(tmp_path / "a.zip", ["a.csv"])
    member = find_members(path)[0]
    with member.open() as f, member.open() as g:
        assert (f.read(3), g.read(), f.read()) == (BODY[:3], BODY, BODY[3:])
    path.unlink()  # fails on Windows if the archive is still open


METHODS = [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED]


def archive(path: Path, data: bytes, method: int) -> ZipMember:
    with zipfile.ZipFile(path, "w", method) as z:
        z.writestr("a.csv", data)
    return find_members(path)[0]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("size", [0, 1, 1 << 20, (1 << 20) + 1, 5_000_000])
def test_read(method: int, size: int, tmp_path: Path) -> None:
    rng = random.Random(size)
    unit = rng.randbytes(1000) + b"a,1\n" * 500
    data = (unit * (size // len(unit) + 1))[:size]
    member = archive(tmp_path / "a.zip", data, method)
    with member.open() as f:
        assert f.read() == data
        assert f.read() == f.read(5) == b""
    with member.open() as f:
        out = []
        while len(b"".join(out)) < size:
            n = rng.choice([0, 1, 4, 99_999, 1 << 20, 3_000_000])
            out.append(f.read(n))
            assert len(out[-1]) == min(n, size - sum(map(len, out[:-1])))
        assert b"".join(out) == data
        assert f.read(1) == b""


@pytest.mark.parametrize("method", METHODS)
def test_unusual_layout(method: int, tmp_path: Path) -> None:
    """Data before the archive, a 64-bit header, and sizes that follow the data."""
    path = tmp_path / "a.zip"

    class Unseekable(io.BytesIO):
        def seekable(self) -> bool:
            return False

        def tell(self) -> int:
            raise OSError

    buffer = Unseekable()
    with zipfile.ZipFile(buffer, "w", method) as z:
        with z.open("b.txt", "w") as f:
            f.write(b"x" * 1000)
        with z.open("a.csv", "w", force_zip64=True) as f:
            f.write(BODY)
    path.write_bytes(b"#!/bin/sh\n" + buffer.getvalue())
    with find_members(path)[0].open() as f:
        assert f.read() == BODY


@pytest.mark.parametrize("method", METHODS)
def test_corrupt_data_is_an_error(method: int, tmp_path: Path) -> None:
    """Damaged data never looks like a shorter or a different file."""
    rng = random.Random(0)
    data = b"".join(b"%d,%d\n" % (i, rng.random() * 1e6) for i in range(5000))
    path = tmp_path / "a.zip"
    member = archive(path, data, method)
    good = path.read_bytes()
    size = member.info.compress_size
    start = good.index(b"a.csv") + len(b"a.csv")
    for _ in range(300):
        bad = bytearray(good)
        bad[start + rng.randrange(size)] ^= 1 << rng.randrange(8)
        path.write_bytes(bad)
        # A few bits of the compressed data do not matter
        with member.open() as f, contextlib.suppress(ValueError):
            assert f.read() == data
    path.write_bytes(good)
    for name, value in (("CRC", 1), ("file_size", 9), ("file_size", 10**6)):
        info = copy.copy(member.info)
        setattr(info, name, value)
        with replace(member, info=info).open() as f:
            with pytest.raises(ValueError, match=r"wrong size|bad CRC-32"):
                f.read()
            with pytest.raises(ValueError, match="an earlier read failed"):
                f.read()
    path.write_bytes(good[: start + size // 2])
    with member.open() as f, pytest.raises(ValueError, match=r"truncated|wrong size"):
        f.read()
    path.write_bytes(b"x" * len(good))
    with member.open() as f, pytest.raises(ValueError, match="bad local header"):
        f.read()


@pytest.mark.parametrize("read", [0, 10, 40_000_000])
@pytest.mark.parametrize("close", [True, False])
def test_stop_early(read: int, close: bool, tmp_path: Path) -> None:
    """Closing stops the thread that decompresses ahead, and releases the archive."""
    path = tmp_path / "a.zip"
    member = archive(path, bytes(100_000_000), zipfile.ZIP_DEFLATED)
    f = member.open()
    assert len(f.read(read)) == read
    if close:
        f.close()
        f.close()
        with pytest.raises(ValueError, match="closed"):
            f.read(1)
    del f
    path.unlink()  # fails on Windows if the archive is still open


def test_query_that_stops_early(tmp_path: Path) -> None:
    path = tmp_path / "a.zip"
    archive(path, b"a,b\n" + b"1,2\n" * 20_000_000, zipfile.ZIP_DEFLATED)
    lf = scan_csv_compressed(path)
    assert lf.head(3).collect().shape == (3, 2)
    path.unlink()
