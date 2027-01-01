from __future__ import annotations

import unicodedata
import zipfile
from pathlib import Path
from typing import Any

import pytest

from polars_encoding._zip_members import find_members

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


def test_open_twice(tmp_path: Path) -> None:
    path = make(tmp_path / "a.zip", ["a.csv"])
    member = find_members(path)[0]
    with member.open() as f, member.open() as g:
        assert (f.read(3), g.read(), f.read()) == (BODY[:3], BODY, BODY[3:])
    path.unlink()  # fails on Windows if the archive is still open
