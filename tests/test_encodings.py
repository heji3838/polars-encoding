"""Text is converted in parts and on several threads, which must not change it."""

from __future__ import annotations

import codecs
import encodings
import io
import itertools
import pkgutil
import random
from typing import Any

import polars as pl
import pytest
from helpers import set_read

from polars_encoding import _encodings, _scan
from polars_encoding._rust import BadBytes, BadCharacter, Encoding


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


RUST = [n for n in names() if _encodings.find(n) is not None]


def test_which_encodings_use_rust() -> None:
    assert {"cp932", "shift_jis", "euc_jp", "cp949", "gb18030", "big5", "cp1252"} <= {
        *RUST
    }
    # Not in `encoding_rs`, or impossible to convert in parts
    python = {"cp437", "cp037", "utf-16", "utf-7", "iso2022_jp", "shift_jis_2004"}
    assert not python & {*RUST}


def decode(
    encoding: Encoding, blocks: list[bytes], replace: bool, threads: int
) -> tuple[Any, ...]:
    """Return the text and the lines, or the error."""
    text, pending, lines = b"", b"", 0
    for i, block in enumerate([*blocks, b""]):
        last = i == len(blocks)
        try:
            out, pending, n = encoding.decode(
                pending, block, last, replace, 10, threads
            )
        except BadBytes as e:
            return lines + e.args[0], e.args[1]
        text += out
        lines += n
    assert pending == b""
    return text, lines


@pytest.mark.parametrize("codec", RUST)
def test_decode_in_parts(codec: str) -> None:
    """The result does not depend on how the bytes are cut."""
    encoding = _encodings.find(codec)
    assert encoding is not None

    def check(data: bytes, cuts: list[int], threads: int) -> None:
        ends = [0, *sorted(cuts), len(data)]
        blocks = [data[a:b] for a, b in itertools.pairwise(ends)]
        for replace in (False, True):
            want = decode(encoding, [data], replace, 1)
            assert decode(encoding, blocks, replace, threads) == want, data[:20]

    rng = random.Random(0)
    some = [*b"\n ,0189?@A~\x80\x81\x8e\x8f\xa1\xe0\xfe\xff"]
    for _ in range(5_000):
        size = rng.randint(1, 9)
        data = bytes(rng.choices(some, k=size)) if size % 2 else rng.randbytes(size)
        check(data, [rng.randint(0, size) for _ in range(3)], 1)

    characters = [chr(i) for i in range(0x10000) if chr(i).isprintable()]
    encoded = [c.encode(codec, "ignore") for c in characters]
    valid = [c for c in encoded if c and decode(encoding, [c], False, 1)[0]]
    data = b"".join(rng.choices([*valid, *[b"\n"] * 300], k=1_500_000))
    for bad in range(3):
        for threads in (3, 8):
            check(data, [rng.randrange(len(data))], threads)
        at = rng.randrange(len(data))
        data = data[:at] + rng.randbytes(bad + 2) + data[at:]


@pytest.mark.parametrize("codec", RUST)
def test_encode_in_parts(codec: str) -> None:
    encoding = _encodings.find(codec)
    assert encoding is not None

    def encode(text: str, replace: bool, threads: int) -> tuple[Any, ...]:
        try:
            return encoding.encode(text.encode(), replace, b"\n", threads)
        except BadCharacter as e:
            return e.args

    valid = []
    for c in map(chr, [*range(0xD800), *range(0xE000, 0x10000), 0x1F600]):
        result = encode(f"a{c}", False, 1)
        if len(result) == 2:
            valid.append(c)
        else:  # the encoding does not have the character
            assert result == (1,)
            assert encode(f"a{c}", True, 1) == (b"a?", 0)
    rng = random.Random(0)
    text = "".join(rng.choices([*valid, *"abc,\n" * 99], k=1_000_000))
    for _ in range(3):
        want = encode(text, False, 1)
        for threads in (3, 8):
            assert encode(text, False, threads) == want
            assert encode(text, True, threads) == encode(text, True, 1)
        if len(want) == 1:  # the position of the first bad character
            assert want == (len(text[: text.index("\ufffe")].encode()),)
        at = rng.randrange(len(text))
        text = f"{text[:at]}\ufffe{text[at:]}"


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
    "euc_jp": "アソ能表",
    "gb18030": "丙乙é",
    "gbk": "丙乙",
    "cp949": "가나",
    "big5": "許功",
    "cp1252": "éà",
}


@pytest.mark.parametrize("seed", range(40))
def test_same_pieces_as_python(seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Large data with many quotes, so that the work is split between threads."""
    rng = random.Random(seed)
    codec = rng.choice(list(CHARACTERS))
    atoms = [*CHARACTERS[codec], *'a1,;\n\n"', '""', "\r\n", '"x\ny"', "abcdefghijk"]
    unit = "".join(rng.choices(atoms, k=4000))
    parts = rng.choices([unit, unit[::2], unit[::3]], k=rng.choice([300, 900]))
    data = ("h,i\n1,2\n" + "".join(parts) + rng.choice(["", '"'])).encode(codec)
    if codec != "cp1252" and rng.random() < 0.3:  # cp1252 has no bad bytes
        at = rng.randrange(len(data))
        data = data[:at] + b"\x81\n" + data[at:]
    options: dict[str, Any] = rng.choice(
        [{}, {}, {"quote_char": None}, {"comment_prefix": "#"}, {"eol_char": ";"}]
    )
    errors = rng.choice(["strict", "strict", "replace"])
    set_read(rng.choice([100_003, 2_000_003, None]))
    got = pieces(data, codec, errors, options)
    monkeypatch.setattr(_encodings, "find", lambda _: None)
    assert got == pieces(data, codec, errors, options)
