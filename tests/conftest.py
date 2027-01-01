from __future__ import annotations

from collections.abc import Iterator

import pytest
from helpers import set_read


@pytest.fixture(autouse=True)
def default_read_size() -> Iterator[None]:
    yield
    set_read(None)
