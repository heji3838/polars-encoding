from os import PathLike

class BadBytes(ValueError): ...
class BadCharacter(ValueError): ...
class BadData(ValueError): ...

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

class Reader:
    @staticmethod
    def gzip(path: str | PathLike[str]) -> Reader: ...
    @staticmethod
    def zip(
        path: str | PathLike[str],
        offset: int,
        method: int,
        compressed_size: int,
        size: int,
        crc: int,
    ) -> Reader: ...
    def read(self, size: int = -1, /) -> bytes: ...
    def close(self) -> None: ...
    def __enter__(self) -> Reader: ...
    def __exit__(self, *_args: object) -> None: ...
