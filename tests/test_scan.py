from __future__ import annotations

import gzip
import io
import random
import sys
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from helpers import (
    FULL_READ,
    OPS,
    assert_same_as_polars,
    attempt,
    same,
    set_read,
    table,
)

from polars_encoding import scan_csv_encoding

ComputeError = pl.exceptions.ComputeError
SIZES = (7, 64, 1000, None)

BODY = table(0, 150, header=False)
BASE = table(0, 150)
LATE = "a,b\n" + "1,1\n" * 120 + "1.5,2\n" * 5
RAGGED = "a,b\n" + "1,2\n" * 130 + "1,2,3\n" + "4,5\n" * 3
TIMES = "a,t\n" + "".join(
    f"{i},2000/01/{i % 28 + 1:02d} 01:0{i % 10}\n" for i in range(150)
)
TYPES = {"列2": pl.Int32, "列3": pl.Float32, "列4": pl.Date, "列5": pl.String}


def compare(
    tmp_path: Path,
    texts: list[str],
    options: dict[str, Any],
    *,
    sizes: tuple[int | None, ...] = SIZES,
    ops: Any = OPS,
) -> None:
    cp932, utf8 = [], []
    for i, text in enumerate(texts):
        cp932.append(tmp_path / f"cp932_{i}.csv")
        utf8.append(tmp_path / f"utf8_{i}.csv")
        cp932[-1].write_bytes(text.encode("cp932"))
        utf8[-1].write_bytes(text.encode())
    a: Any = cp932 if len(texts) > 1 else cp932[0]
    b: Any = utf8 if len(texts) > 1 else utf8[0]
    assert_same_as_polars(
        lambda: pl.scan_csv(b, **options),
        lambda: scan_csv_encoding(a, encoding="cp932", **options),
        sizes=sizes,
        ops=ops,
    )


OPTIONS: dict[str, tuple[str, dict[str, Any]]] = {
    "default": (BASE, {}),
    "schema_overrides": (BASE, {"schema_overrides": {"列2": pl.String}}),
    "schema_overrides as list": (BASE, {"schema_overrides": [pl.String, pl.Float64]}),
    "schema": (BASE, {"schema": {"列1": pl.String, **TYPES}}),
    "infer_schema=False": (BASE, {"infer_schema": False}),
    "infer_schema_length=None": (LATE, {"infer_schema_length": None}),
    "infer_schema_length=0": (LATE, {"infer_schema_length": 0}),
    "ignore_errors": (LATE, {"ignore_errors": True}),
    "try_parse_dates": (BASE, {"try_parse_dates": True}),
    "try_parse_dates with slashes": (TIMES, {"try_parse_dates": True}),
    "new_columns": (BASE, {"new_columns": ["甲", "乙", "丙", "丁", "戊"]}),
    "new_columns, too few": (BASE, {"new_columns": ["甲", "乙"]}),
    "with_column_names": (BASE, {"with_column_names": lambda c: [x + "_" for x in c]}),
    "n_rows": (BASE, {"n_rows": 120}),
    "n_rows=0": (BASE, {"n_rows": 0}),
    "n_rows limits inference": ("a,b\n" + "1,1\n" * 50 + "1.5,1\n" * 9, {"n_rows": 9}),
    "row_index": (BASE, {"row_index_name": "列0", "row_index_offset": 5}),
    "row_index and n_rows": (BASE, {"row_index_name": "列0", "n_rows": 9}),
    "skip_rows": ("ア\nイ\n" + BASE, {"skip_rows": 2}),
    "skip_rows with newline in quotes": ('"ア\nイ"\nイ\n' + BASE, {"skip_rows": 2}),
    "skip_lines with one quote": ('ア"x\nイ\n' + BASE, {"skip_lines": 2}),
    "skip_rows_after_header": (BASE, {"skip_rows_after_header": 3}),
    "has_header=False": (BODY, {"has_header": False}),
    "separator": (BASE.replace(",", "\t"), {"separator": "\t"}),
    "quote_char=None": ("a,b\n" + 'x"y,1\n' * 150, {"quote_char": None}),
    "quote_char": (BASE.replace('"', "'"), {"quote_char": "'"}),
    "comment_prefix": ("#ア\n" + BASE + "#イ\n", {"comment_prefix": "#"}),
    "comment with one quote": (
        '#ア"\n' + BASE + '#"イ\n' + BODY + '#"\n#\n' + BODY,
        {"comment_prefix": "#"},
    ),
    "long comment_prefix": ('//"\n' + BASE + '//"\n' + BODY, {"comment_prefix": "//"}),
    "comment_prefix in quotes": (
        'a,b\n1,"x\n#y"\n2,"z"\n3,"\n#"\n',
        {"comment_prefix": "#"},
    ),
    "comment_prefix in header": ("a,#b\n" + "1,2\n" * 30, {"comment_prefix": "#"}),
    "null_values": (BASE, {"null_values": ["ア1"]}),
    "null_values by column": (BASE, {"null_values": {"列1": "ア1"}}),
    "empty_string_is_null=False": (BASE, {"empty_string_is_null": False}),
    "decimal_comma": (
        "a;b\n" + "1,5;2\n" * 150,
        {"separator": ";", "decimal_comma": True},
    ),
    "eol_char": ("a,b;" + "ア,2;" * 150, {"eol_char": ";"}),
    "low_memory": (BASE, {"low_memory": True}),
    "glob=False": (BASE, {"glob": False}),
    "CRLF": (BASE.replace("\n", "\r\n"), {}),
    "truncate_ragged_lines": (RAGGED, {"truncate_ragged_lines": True}),
    "too few fields": ("a,b,c\n" + "1,2,3\n" * 5 + "1\n" * 3, {}),
    "no newline at the end": ("a,b\n1,ア", {}),
    "empty lines": ("a,b\n1,2\n\n3,4\n\n", {}),
    "empty lines, one column": ("a\n1\n\n3\n\n\n4\n", {}),
    "many empty lines": ("a,b\n" + "\n" * 120 + "1,2\n1.5,2\n", {}),
    "empty file": ("", {}),
    "empty file, raise_if_empty=False": ("", {"raise_if_empty": False}),
    "header only": ("a,b\n", {}),
    "header only, no newline": ("a,b", {}),
    "quotes in header": ('"a ""x""","b,\nc"\n' + "1,2\n" * 30, {}),
    "duplicate names": ("a,a\n" + "1,2\n" * 30, {}),
    "empty names": ("a,,\n" + "1,2,3\n" * 30, {}),
}


@pytest.mark.parametrize("name", OPTIONS)
def test_same_as_polars(name: str, tmp_path: Path) -> None:
    text, options = OPTIONS[name]
    compare(tmp_path, [text], options)


WITH_ERRORS: dict[str, tuple[list[str], dict[str, Any]]] = {
    "late value of another type": ([LATE], {}),
    "late value, just out of reach": ([LATE], {"infer_schema_length": 120}),
    "late value, just in reach": ([LATE], {"infer_schema_length": 121}),
    "names not in schema": ([BASE], {"schema": dict.fromkeys("abcde", pl.String)}),
    "too many fields": ([RAGGED], {}),
    "quote inside a value": (["a,b\n" + '5" pipe,1\n' * 30], {}),
    "unclosed quote": (['a,b\n1,2\n3,"x\n4,5\n'], {}),
    "other names": (["a,b\n1,2\n", "a,c\n1,3\n"], {}),
    "other order": (["a,b\n1,2\n", "b,a\n1,3\n"], {}),
    "infer_schema_files": (["a,b\n1,2\n", "a,b\n1.5,3\n"], {"infer_schema_files": 1}),
}


@pytest.mark.parametrize("name", WITH_ERRORS)
def test_same_as_polars_with_errors(name: str, tmp_path: Path) -> None:
    texts, options = WITH_ERRORS[name]
    compare(tmp_path, texts, options, ops=FULL_READ)


SEVERAL: dict[str, tuple[list[str], dict[str, Any]]] = {
    "default": ([BASE, BASE], {}),
    "other types": (["a,b\n1,2\n", "a,b\n1.5,3\n"], {}),
    "row_index and n_rows": ([BASE, BASE], {"row_index_name": "i", "n_rows": 200}),
    "skip_rows": (["ア\n" + BASE, "ア\n" + BASE], {"skip_rows": 1}),
}


@pytest.mark.parametrize("name", SEVERAL)
def test_several_files(name: str, tmp_path: Path) -> None:
    texts, options = SEVERAL[name]
    compare(tmp_path, texts, options)


@pytest.mark.parametrize("seed", range(100))
def test_random(seed: int, tmp_path: Path) -> None:
    rng = random.Random(seed)
    values = [
        "",
        "1",
        "2.5",
        "ア",
        "ソ能",
        '"a,b"',
        '"ウ\nエ"',
        '""""',
        '"x""y"',
        '"\n\n"',
    ]
    width = rng.randint(1, 4)
    lines = [",".join(f"列{i}" for i in range(width))]
    for _ in range(rng.randint(0, 25)):
        if rng.random() < 0.15:
            lines.append(rng.choice(['#"', "#", '# "x" "', "#ア,1"]))
        lines.append(",".join(rng.choice(values) for _ in range(width)))
    eol = rng.choice(["\n", "\r\n"])
    text = eol.join(lines) + rng.choice(["", eol])
    options = {"comment_prefix": "#", "infer_schema_length": None}
    compare(tmp_path, [text], options, sizes=(rng.randint(1, 9), rng.randint(10, 60)))


JA = '列1,列2,列3\r\nア,"表、能\nソ",12\r\nイ,"ウ""エ""オ",7\r\n'
ZH = '列,值,数\r\n甲,"乙\n丙",12\r\n'
TW = '欄,值,數\r\n甲,"乙\n許、功",12\r\n'
KO = '가,나,다\r\n라,"마\n바",12\r\n'
RU = 'А,Б,В\r\nГ,"Д\nЕ",12\r\n'  # noqa: RUF001
FR = 'é,à,ç\r\nè,"ê\nü",12\r\n'
ENCODINGS = {
    **dict.fromkeys(("cp932", "shift_jis", "euc_jp", "iso2022_jp"), JA),
    **dict.fromkeys(("utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-32"), JA),
    **dict.fromkeys(("gb18030", "gbk"), ZH),
    **dict.fromkeys(("cp1251", "koi8_r"), RU),
    **dict.fromkeys(("cp1252", "latin-1", "cp037"), FR),
    "big5": TW,
    "cp949": KO,
}


@pytest.mark.parametrize("encoding", ENCODINGS)
@pytest.mark.parametrize("size", [1, 2, 3, 5, 16, None])
def test_encodings(encoding: str, size: int | None) -> None:
    text = ENCODINGS[encoding]
    raw = text.encode(encoding)
    set_read(size)
    got = scan_csv_encoding(lambda: io.BytesIO(raw), encoding=encoding).collect()
    assert got.equals(pl.read_csv(text.encode()))


COMPRESS: dict[str, Callable[[bytes], bytes]] = {
    "gzip": gzip.compress,
    "two gzip members": lambda b: gzip.compress(b[:500]) + gzip.compress(b[500:]),
    "zlib": zlib.compress,
}
if sys.version_info >= (3, 14):
    from compression import zstd

    COMPRESS["zstd"] = zstd.compress


@pytest.mark.parametrize("kind", COMPRESS)
@pytest.mark.parametrize(("n", "size"), [(150, 7), (150, None), (60_000, None)])
def test_compressed(kind: str, n: int, size: int | None, tmp_path: Path) -> None:
    text = table(0, n)
    path = tmp_path / "a.csv.gz"
    path.write_bytes(COMPRESS[kind](text.encode("cp932")))
    set_read(size)
    got = scan_csv_encoding(path, encoding="cp932").collect()
    assert got.equals(pl.read_csv(text.encode()))


def test_truncated_gzip() -> None:
    data = gzip.compress(BASE.encode("cp932"))[:-200]
    with pytest.raises(ComputeError, match="truncated"):
        scan_csv_encoding(lambda: io.BytesIO(data), encoding="cp932").collect()


@pytest.mark.skipif(sys.version_info >= (3, 14), reason="zstd is available")
def test_zstd_needs_newer_python() -> None:
    data = b"\x28\xb5\x2f\xfd" + b"x" * 20
    with pytest.raises(ValueError, match=r"Python 3\.14"):
        scan_csv_encoding(lambda: io.BytesIO(data), encoding="cp932")


@pytest.fixture
def broken(tmp_path: Path) -> Path:
    """A file with a bad byte in line 701."""
    path = tmp_path / "broken.csv"
    rows = [f"{i},アイ,{i}\n".encode("cp932") for i in range(1000)]
    rows[699] = b"699," + "ア".encode("cp932") + b"\x81,699\n"
    path.write_bytes("列1,列2,列3\n".encode("cp932") + b"".join(rows))
    return path


@pytest.mark.parametrize("size", [1, 5, 4096, None])
def test_bad_byte(broken: Path, size: int | None) -> None:
    set_read(size)
    with pytest.raises(ComputeError, match=r"broken\.csv, line 701: .* 81 as cp932"):
        scan_csv_encoding(broken, encoding="cp932").collect()


def test_head_before_bad_byte(broken: Path) -> None:
    set_read(4096)
    assert scan_csv_encoding(broken, encoding="cp932").head(5).collect().height == 5


def test_lossy(broken: Path) -> None:
    got = scan_csv_encoding(broken, encoding="cp932-lossy").collect()
    assert got.equals(pl.read_csv(broken, encoding="cp932-lossy"))


@pytest.mark.parametrize("size", [1, None])
@pytest.mark.parametrize(
    ("data", "encoding", "line"),
    [
        ("a\nア".encode("cp932")[:-1], "cp932", 2),
        ("a\nア\nイ\n".encode("iso2022_jp") + b"\xff\n", "iso2022_jp", 4),
    ],
    ids=["ends inside a character", "stateful encoding"],
)
def test_line_of_bad_byte(
    data: bytes, encoding: str, line: int, size: int | None
) -> None:
    set_read(size)
    with pytest.raises(ComputeError, match=f"line {line}:"):
        scan_csv_encoding(lambda: io.BytesIO(data), encoding=encoding).collect()


def test_parse_error_tells_where() -> None:
    set_read(50)
    data = ("a\n" + "1\n" * 200 + "x\n").encode("cp932")
    with pytest.raises(ComputeError, match=r"while reading CSV data from line \d+"):
        scan_csv_encoding(lambda: io.BytesIO(data), encoding="cp932").collect()


class Named:
    """A function with a label."""

    def __init__(self, label: object, data: bytes) -> None:
        self.label = label
        self.data = data

    def __call__(self) -> Any:
        return io.BytesIO(self.data)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"a\n1\n\x81\n", "b.csv, line 3"),
        (b"a\n" + b"1\n" * 200 + b"x\n", "while reading b.csv from line 1"),
        (gzip.compress(b"a\n" + b"1\n" * 200)[:-9], "b.csv: the compressed data"),
    ],
)
def test_label(data: bytes, message: str) -> None:
    files: Any = [Named("a.csv", b"a\n1\n2\n"), Named("b.csv", data)]
    with pytest.raises(ComputeError, match=message):
        scan_csv_encoding(files, encoding="cp932", infer_schema_files=1).collect()


@pytest.mark.parametrize("label", [None, 3])
def test_label_that_is_not_a_string(label: object) -> None:
    with pytest.raises(ComputeError, match="CSV data, line 3"):
        scan_csv_encoding(Named(label, b"a\n1\n\x81\n"), encoding="cp932").collect()


@pytest.mark.parametrize(
    "make",
    [
        lambda d: str(d / "d0.csv"),
        lambda d: d / "d0.csv",
        lambda d: str(d / "d*.csv"),
        lambda d: d / "d*.csv",
        lambda d: d,
        lambda d: str(d / "**" / "*.csv"),
        lambda d: [d / "d1.csv", d / "d0.csv"],
        lambda d: [str(d / "d*.csv")],
        lambda d: d / "missing.csv",
        lambda d: str(d / "missing*.csv"),
    ],
    ids=[
        "str",
        "Path",
        "glob",
        "Path glob",
        "directory",
        "recursive",
        "list",
        "glob in list",
        "missing",
        "no match",
    ],
)
def test_source(make: Callable[[Path], Any], tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    for i, name in enumerate(("d0.csv", "d1.csv", "d2.csv", "sub/a.csv")):
        (tmp_path / name).write_text(f"a,b\n{i},x\n", encoding="ascii")
    source = make(tmp_path)
    ops: list[Callable[[pl.LazyFrame], pl.LazyFrame]] = [
        lambda lf: lf,
        lambda lf: lf.filter(pl.col("a") > 0).select("file"),
    ]
    for op in ops:
        want = attempt(
            lambda op=op: op(pl.scan_csv(source, include_file_paths="file")).collect()
        )
        got = attempt(
            lambda op=op: op(
                scan_csv_encoding(source, encoding="cp932", include_file_paths="file")
            ).collect()
        )
        assert same(want, got), f"{want!r}\n{got!r}"


def test_functions() -> None:
    files: Any = [lambda: io.BytesIO(b"a\n1\n"), lambda: io.BytesIO(b"a\n2.5\n")]
    lf = scan_csv_encoding(files)
    for _ in range(2):
        assert lf.collect()["a"].to_list() == [1.0, 2.5]
    assert lf.collect(engine="streaming")["a"].to_list() == [1.0, 2.5]


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("size", [5, None])
def test_no_columns_needed(engine: Any, size: int | None) -> None:
    set_read(size)
    data = b"a,b\n" + b"1,2\n" * 10
    lf = scan_csv_encoding(lambda: io.BytesIO(data), row_index_name="i")
    got = lf.select("i").collect(engine=engine)
    assert got.columns == ["i"]
    assert got["i"].to_list() == list(range(10))
    assert lf.select(pl.len()).collect(engine=engine).item() == 10


@pytest.mark.parametrize("encoding", ["utf8", "utf-8", "UTF-8", "utf8-lossy"])
def test_utf8_is_left_to_polars(encoding: str, tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    path.write_text("a\nア\n", encoding="utf8")
    lf = scan_csv_encoding(path, encoding=encoding)
    assert "PYTHON" not in lf.explain().upper()
    assert lf.collect().item() == "ア"


@pytest.mark.parametrize(
    "option",
    ["storage_options", "credential_provider", "extra_columns", "missing_columns"],
)
def test_unsupported_options(option: str) -> None:
    options: dict[str, Any] = {option: None}
    with pytest.raises(ValueError, match=option):
        scan_csv_encoding("a.csv", **options)


def one() -> Any:
    return io.BytesIO(b"a\n1\n")


def test_bad_arguments() -> None:
    with pytest.raises(TypeError, match="'sep'"):
        scan_csv_encoding("a.csv", sep=",")
    for encoding in ("cp9320", "base64"):
        with pytest.raises(ValueError, match=encoding):
            scan_csv_encoding("a.csv", encoding=encoding)
    with pytest.raises(TypeError, match="BytesIO"):
        scan_csv_encoding(one())
    with pytest.raises(ValueError, match="include_file_paths"):
        scan_csv_encoding(one, include_file_paths="file")
