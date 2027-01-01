"""The Rust decoder has to give the same result as Python."""

from __future__ import annotations

import codecs
import encodings
import io
import pkgutil
import random
from typing import Any

import polars as pl
import pytest
from helpers import set_read

from polars_encoding import _fast, _scan
from polars_encoding._rust import BadByte


def names() -> list[str]:
    found = set()
    for module in pkgutil.iter_modules(encodings.__path__):
        try:
            " ".encode(module.name)
            codecs.getincrementaldecoder(module.name)
        except (LookupError, UnicodeError):
            continue
        found.add(codecs.lookup(module.name).name)
    return sorted(found)


def rust(codec: str, blocks: list[bytes], replace: bool, threads: int) -> Any:
    """Return the text, the bytes that are left, and the lines, or the error."""
    decoder = _fast.decoder(codec)
    assert decoder is not None
    text, pending, lines = b"", b"", 0
    for block in blocks:
        try:
            out, pending, n = decoder.decode(pending, block, replace, 10, threads)
        except BadByte as e:
            return lines + e.args[0], e.args[1]
        text += out
        lines += n
    return text, pending, lines


def python(codec: str, data: bytes, replace: bool) -> Any:
    decoder = codecs.getincrementaldecoder(codec)("replace" if replace else "strict")
    try:
        text = decoder.decode(data).encode()
    except UnicodeDecodeError as e:
        good = codecs.getincrementaldecoder(codec)().decode(data[: e.start])
        return good.count("\n"), data[e.start : e.end]
    return text, decoder.getstate()[0], text.count(b"\n")


def check(codec: str, data: bytes, threads: int, cut: int | None = None) -> None:
    blocks = [data] if cut is None else [data[:cut], data[cut:]]
    for replace in (False, True):
        want = python(codec, data, replace)
        got = rust(codec, blocks, replace, threads)
        assert got == want, (replace, cut, data[:20])


FAST = [n for n in names() if _fast.decoder(n) is not None]


@pytest.mark.parametrize("codec", FAST)
def test_same_as_python(codec: str) -> None:
    for a in range(256):
        check(codec, bytes([a]), 1)
        for b in range(256):
            check(codec, bytes([a, b]), 1)
            check(codec, bytes([a, b]), 1, cut=1)
    rng = random.Random(0)
    for _ in range(3000):
        data = rng.randbytes(rng.randint(3, 9))
        check(codec, data, 1, cut=rng.randrange(len(data)))

    characters = [chr(i) for i in range(0x10000) if chr(i).isprintable()]
    encoded = [c.encode(codec, "ignore") for c in characters]
    valid = [c for c in encoded if c] + ["\n".encode(codec)] * 300
    data = b"".join(rng.choices(valid, k=1_500_000))
    for threads in (1, 3, 8):
        check(codec, data, threads, cut=rng.randrange(len(data)))
    for _ in range(3):  # bad bytes in a few places
        at = rng.randrange(len(data))
        data = data[:at] + rng.randbytes(3) + data[at:]
        check(codec, data, 8, cut=at + 1)


def test_which_encodings_use_rust() -> None:
    assert {"cp932", "shift_jis", "cp949", "gbk", "big5", "cp1252", "cp037"} <= {*FAST}
    # These depend on earlier text, or have characters of more than two bytes
    python = {"utf-16", "iso2022_jp", "euc_jp", "euc_kr", "gb18030", "shift_jis_2004"}
    assert not python & {*FAST}


def pieces(data: bytes, codec: str, errors: str, options: dict[str, Any]) -> list[Any]:
    reader = _scan._Reader(codec, errors, options)
    out: list[Any] = []
    try:
        for piece in reader._chunks(lambda: io.BytesIO(data)):
            out.append(piece)
            reader.header = b"h0,h1\n"
    except pl.exceptions.ComputeError as e:
        out.append(str(e))
    return out


CHARACTERS = {
    "cp932": "アソ能表",
    "shift_jis": "アソ能表",
    "gbk": "丙乙",
    "cp949": "가나",
    "big5": "許功",
    "cp1252": "éà",
    "cp037": "éà",
}


@pytest.mark.parametrize("seed", range(40))
def test_same_pieces_as_python(seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Large data with many quotes, so that the work is split between threads."""
    rng = random.Random(seed)
    codec = rng.choice(list(CHARACTERS))
    atoms = [*CHARACTERS[codec], *'a1,\n\n"', '""', "\r\n", '"x\ny"', "abcdefghijk"]
    unit = "".join(rng.choices(atoms, k=4000))
    parts = rng.choices([unit, unit[::2], unit[::3]], k=rng.choice([300, 900]))
    data = ("h,i\n1,2\n" + "".join(parts) + rng.choice(["", '"'])).encode(codec)
    if rng.random() < 0.3:
        at = rng.randrange(len(data))
        data = data[:at] + rng.choice([b"\xff", b"\x81", b"\x80\x20"]) + data[at:]
    options: dict[str, Any] = rng.choice(
        [{}, {}, {"quote_char": None}, {"comment_prefix": "#"}, {"eol_char": "1"}]
    )
    errors = rng.choice(["strict", "strict", "replace"])
    set_read(rng.choice([100_003, 2_000_003, None]))
    got = pieces(data, codec, errors, options)
    monkeypatch.setattr(_fast, "decoder", lambda _: None)
    assert got == pieces(data, codec, errors, options)
