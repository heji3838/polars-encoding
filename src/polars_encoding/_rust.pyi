class BadByte(ValueError): ...

class Decoder:
    def __new__(
        cls, single: list[str], pairs: list[tuple[int, list[str]]]
    ) -> Decoder: ...
    def decode(
        self, pending: bytes, src: bytes, replace: bool, eol: int, threads: int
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
