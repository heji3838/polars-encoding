"""The same files are also written uncompressed and read with `pl.scan_csv`."""

from __future__ import annotations

import gzip
import sys
import zipfile
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from helpers import FULL_READ, OPS, assert_same_as_polars, table

from polars_encoding import scan_csv_compressed

Archives = dict[str, dict[str, str]]


def write(folder: Path, archives: Archives) -> tuple[list[Path], list[Path]]:
    """Write the files to archives as cp932, and to directories as UTF-8."""
    zips, csvs = [], []
    for archive, files in archives.items():
        zips.append(folder / "zip" / archive)
        zips[-1].parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zips[-1], "w", zipfile.ZIP_DEFLATED) as z:
            for name, text in files.items():
                z.writestr(name, text.encode("cp932"))
        for name in sorted(files):
            csvs.append(folder / "csv" / archive / name)
            csvs[-1].parent.mkdir(parents=True, exist_ok=True)
            csvs[-1].write_bytes(files[name].encode())
    return zips, csvs


def two(a: str, b: str) -> Archives:
    return {"1.zip": {"a.csv": a}, "2.zip": {"b.csv": b}}


SPLIT: Archives = {
    "1.zip": {"ア.csv": table(0, 40), "イ/表.csv": table(40, 20)},
    "2.zip": {"ソ.csv": table(60, 50)},
}
NOTES: Archives = {
    k: {n: f"ア\nイ\n{t}" for n, t in v.items()} for k, v in SPLIT.items()
}
TABS: Archives = {
    k: {n: t.replace(",", "\t") for n, t in v.items()} for k, v in SPLIT.items()
}
NAMES = ["a", "b", "c", "d", "e"]
TYPES = {
    "列1": pl.String,
    "列2": pl.Int32,
    "列3": pl.Float32,
    "列4": pl.Date,
    "列5": pl.String,
}

CASES: dict[str, tuple[Archives, dict[str, Any]]] = {
    "one file": ({"a.zip": {"a.csv": table(0, 100)}}, {}),
    "several archives": (SPLIT, {}),
    "schema_overrides": (SPLIT, {"schema_overrides": {"列2": pl.String}}),
    "schema": (SPLIT, {"schema": TYPES}),
    "infer_schema=False": (SPLIT, {"infer_schema": False}),
    "infer_schema_length=None": (SPLIT, {"infer_schema_length": None}),
    "n_rows": (SPLIT, {"n_rows": 70}),
    "row_index": (SPLIT, {"row_index_name": "列0", "row_index_offset": 5}),
    "row_index and n_rows": (SPLIT, {"row_index_name": "列0", "n_rows": 45}),
    "skip_rows": (NOTES, {"skip_rows": 2}),
    "skip_lines": (NOTES, {"skip_lines": 2}),
    "skip_rows_after_header": (SPLIT, {"skip_rows_after_header": 2}),
    "has_header=False": (SPLIT, {"has_header": False}),
    "new_columns": (SPLIT, {"new_columns": NAMES}),
    "no header, new_columns": (SPLIT, {"has_header": False, "new_columns": NAMES}),
    "null_values": (SPLIT, {"null_values": ["5", "ア1"]}),
    "separator": (TABS, {"separator": "\t"}),
    "low_memory": (SPLIT, {"low_memory": True}),
    "integers, then floats": (two("ID,v\n1,10\n", "ID,v\n2,2.5\n"), {}),
    "leading zeros, text": (two("ID,v\n001,1\n", "ID,v\nX02,2\n"), {}),
    "leading zeros, numbers": (two("ID,v\n001,1\n", "ID,v\n002,2\n"), {}),
    "empty column": (two("ID,v\n1,\n", "ID,v\n2,あ\n"), {}),
    "no newline at the end": (two("ID,v\n1,10", "ID,v\n2,20"), {}),
    "CRLF": (two("ID,v\r\n1,あ\r\n", "ID,v\r\n2,い\r\n"), {}),
    "header only": (two("ID,v\n", "ID,v\n2,20\n"), {}),
}
ERRORS: dict[str, tuple[Archives, dict[str, Any]]] = {
    "empty file": (two("ID,v\n1,10\n", ""), {}),
    "other names": (two("ID,v\n1,10\n", "ID,w\n2,20\n"), {}),
    "other order": (two("ID,v\n1,10\n", "v,ID\n20,2\n"), {}),
    "fewer columns": (two("ID,v\n1,10\n", "ID\n2\n"), {}),
    "more columns": (two("ID,v\n1,10\n", "ID,v,z\n2,20,9\n"), {}),
    "late type": (two("v\n1\n", "v\n2.5\n"), {"infer_schema_files": 1}),
}


@pytest.mark.parametrize("paths", [False, True], ids=["", "include_file_paths"])
@pytest.mark.parametrize("name", [*CASES, *ERRORS])
def test_same_as_polars(name: str, paths: bool, tmp_path: Path) -> None:
    archives, options = {**CASES, **ERRORS}[name]
    zips, csvs = write(tmp_path, archives)
    if paths:
        options = {**options, "include_file_paths": "file"}

    def real() -> pl.LazyFrame:
        lf = pl.scan_csv(csvs, **options)
        if paths:
            old, new = ((tmp_path / x).as_posix() for x in ("csv", "zip"))
            lf = lf.with_columns(pl.col("file").str.replace(old, new, literal=True))
        return lf

    assert_same_as_polars(
        real,
        lambda: scan_csv_compressed(zips, member="*.csv", encoding="cp932", **options),
        sizes=(50, 1000, None),
        ops=OPS if name in CASES else FULL_READ,
    )


def test_with_column_names(tmp_path: Path) -> None:
    zips, _ = write(tmp_path, two("a,b\n1,2\n", "a,b\n3,4\n"))
    options: dict[str, Any] = {"with_column_names": lambda c: [x.upper() for x in c]}
    assert scan_csv_compressed(zips, **options).collect().columns == ["A", "B"]
    with pytest.raises(ValueError, match="with_column_names"):
        scan_csv_compressed(zips, include_file_paths="file", **options)


def test_collect_twice(tmp_path: Path) -> None:
    write(tmp_path, SPLIT)
    lf = scan_csv_compressed(
        str(tmp_path / "zip/*.zip"), member="*.csv", encoding="cp932"
    )
    first = lf.collect()
    assert first.height == 110
    assert lf.collect().equals(first)
    assert lf.collect(engine="streaming").equals(first)


@pytest.mark.parametrize("column", [None, "file"])
def test_many_archives(column: str | None, tmp_path: Path) -> None:
    paths = [tmp_path / f"{i:03}.zip" for i in range(300)]
    for path in paths:
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("a.csv", "ID,v\n1,2\n")
    lf = scan_csv_compressed(paths, include_file_paths=column)
    assert lf.select(pl.len()).collect(engine="streaming").item() == 300
    if column is not None:
        want = [f"{p.as_posix()}/a.csv" for p in paths[:3]]
        got = lf.filter(pl.col(column).is_in(want)).collect()
        assert got[column].to_list() == want


@pytest.mark.parametrize("column", [None, "file"])
def test_errors_name_the_file(column: str | None, tmp_path: Path) -> None:
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("ア.csv", b"ID,v\n1,2\n\x81,3\n")
        z.writestr("イ.csv", "ID,v\n" + "1,2\n" * 200 + "1,x\n")
    options: dict[str, Any] = {"encoding": "cp932", "include_file_paths": column}
    for member, place in (("ア.csv", ", line 3"), ("イ.csv", " from line")):
        with pytest.raises(
            pl.exceptions.ComputeError, match=f"{path.as_posix()}/{member}{place}"
        ):
            scan_csv_compressed(path, member=member, **options).collect()


def test_corrupt_archive(tmp_path: Path) -> None:
    (path,), _ = write(tmp_path, {"a.zip": {"a.csv": table(0, 50)}})
    data = bytearray(path.read_bytes())
    data[90] ^= 0xFF
    path.write_bytes(data)
    with pytest.raises(
        pl.exceptions.ComputeError, match=r"a\.zip/a\.csv: the compressed data is corr"
    ):
        scan_csv_compressed(path, encoding="cp932").collect()


def test_bad_arguments(tmp_path: Path) -> None:
    zips, _ = write(tmp_path, SPLIT)
    path = zips[1]
    with pytest.raises(pl.exceptions.ComputeError, match="as utf-8"):
        scan_csv_compressed(path)
    with pytest.raises(ValueError, match=r"contains 2 CSV files[\s\S]*member"):
        scan_csv_compressed(zips, encoding="cp932")
    with pytest.raises(TypeError, match="nrows"):
        scan_csv_compressed(path, encoding="cp932", nrows=1)
    with pytest.raises(ValueError, match="storage_options"):
        scan_csv_compressed(path, encoding="cp932", storage_options={})
    with pytest.raises(pl.exceptions.DuplicateError, match="列1"):
        scan_csv_compressed(path, encoding="cp932", include_file_paths="列1")
    with pytest.raises(FileNotFoundError, match="not found"):
        scan_csv_compressed(str(tmp_path / "zip/*.zip"), glob=False)


COMPRESS: dict[str, Callable[[bytes], bytes]] = {
    "gzip": gzip.compress,
    "zlib": zlib.compress,
}
if sys.version_info >= (3, 14):
    from compression import zstd

    COMPRESS["zstd"] = zstd.compress

FILE_OPTIONS: dict[str, dict[str, Any]] = {
    "default": {},
    "include_file_paths": {"include_file_paths": "file"},
    "schema_overrides": {"schema_overrides": {"列2": pl.String}},
    "row_index and n_rows": {"row_index_name": "列0", "n_rows": 45},
}


@pytest.mark.parametrize("options", FILE_OPTIONS.values(), ids=FILE_OPTIONS)
@pytest.mark.parametrize("encoding", ["cp932", "utf8"])
@pytest.mark.parametrize("kind", [*COMPRESS, "mixed"])
def test_without_zip_and_mixed(
    kind: str, encoding: str, options: dict[str, Any], tmp_path: Path
) -> None:
    """The names end in .bin, so the format has to come from the content."""
    (tmp_path / "csv").mkdir()
    kinds = [*COMPRESS, "zip"] if kind == "mixed" else [kind, kind]
    for i, k in enumerate(kinds):
        text = table(i * 40, 40)
        (tmp_path / "csv" / f"{i}.bin").write_bytes(text.encode())
        path = tmp_path / f"{i}.bin"
        if k == "zip":
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("a.csv", text.encode(encoding))
        else:
            path.write_bytes(COMPRESS[k](text.encode(encoding)))

    def real() -> pl.LazyFrame:
        lf = pl.scan_csv(tmp_path / "csv" / "*.bin", **options)
        if "include_file_paths" in options:
            name = pl.col("file").str.replace("/csv/", "/", literal=True)
            if kind == "mixed":
                last = f"{len(kinds) - 1}.bin"
                name = name.str.replace(last, f"{last}/a.csv", literal=True)
            lf = lf.with_columns(name)
        return lf

    assert_same_as_polars(
        real,
        lambda: scan_csv_compressed(tmp_path / "*.bin", encoding=encoding, **options),
        sizes=(50, None),
    )


def test_utf8_gzip_is_left_to_polars(tmp_path: Path) -> None:
    path = tmp_path / "a[1].csv.gz"
    path.write_bytes(gzip.compress(b"a\n1\n"))
    lf = scan_csv_compressed(path)
    assert "PYTHON" not in lf.explain().upper()
    assert lf.collect().item() == 1


def test_bad_arguments_without_zip(tmp_path: Path) -> None:
    path = tmp_path / "a.csv.gz"
    path.write_bytes(gzip.compress(b"a\n1\n"))
    for name in ("member", "name_encoding"):
        options: dict[str, Any] = {name: "utf-8"}
        with pytest.raises(ValueError, match=f"{name} can only be used with zip"):
            scan_csv_compressed(path, **options)
    with pytest.raises(ValueError, match="storage_options"):
        scan_csv_compressed(path, storage_options={})
    path.write_bytes(b"a\n1\n")
    with pytest.raises(ValueError, match="not a zip, gzip, zlib or zstd file"):
        scan_csv_compressed(path)
