"""What the package-wide settings return: a setting already in effect.

:func:`music.set_sample_rate` and :func:`music.set_table_reading` each
change a `contextvars.ContextVar`, for the rest of a script or, as the
subject of a ``with`` statement, for one block.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class Setting(Generic[T]):
    """A setting already in effect, which a ``with`` statement undoes when
    its block ends."""

    def __init__(self, variable: ContextVar[T], value: T) -> None:
        self.value = value
        self._variable = variable
        self._token = variable.set(value)

    def __enter__(self) -> T:
        return self.value

    def __exit__(self, *exc_info: Any) -> None:
        self._variable.reset(self._token)
