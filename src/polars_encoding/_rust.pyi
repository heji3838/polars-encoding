from os import PathLike

class BadBytes(ValueError): ...
class BadCharacter(ValueError): ...

class Encoding:
    @staticmethod
    def find(label: str) -> Encoding | None: ...
    @property
    def name(self) -> str: ...
    def decode(
        self,
        pending: bytes,
        src: bytes,
        last: bool,
        replace: bool,
        eol: int,
        threads: int,
    ) -> tuple[bytes, bytes, int]: ...
    def rows(
        self,
        head: bytes,
        left: bytes,
        pending: bytes,
        src: bytes,
        replace: bool,
        eol: int,
        quote: int | None,
        threads: int,
    ) -> tuple[bytes, bytes, bytes, int, int]: ...
    def encode(
        self, src: bytes, replace: bool, end: bytes, threads: int
    ) -> tuple[bytes, int]: ...

class ZipReader:
    def __new__(
        cls,
        path: str | PathLike[str],
        label: str,
        offset: int,
        method: int,
        compressed_size: int,
        size: int,
        crc: int,
    ) -> ZipReader: ...
    def read(self, size: int = -1, /) -> bytes: ...
    def close(self) -> None: ...
    def __enter__(self) -> ZipReader: ...
    def __exit__(self, *_args: object) -> None: ...
