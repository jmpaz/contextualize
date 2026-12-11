"""contextualize package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .api import (
        AuthoredEdition,
        QuoteResolver,
        ResolvedRef,
        compile_authored_context,
        compile_authored_manifest,
        compile_authored_registry,
        resolve_refs,
    )

__all__: list[str] = [
    "AuthoredEdition",
    "QuoteResolver",
    "ResolvedRef",
    "compile_authored_context",
    "compile_authored_manifest",
    "compile_authored_registry",
    "resolve_refs",
]

_API_EXPORTS = frozenset(__all__)


def __getattr__(name: str) -> Any:
    if name in _API_EXPORTS:
        from . import api

        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals().keys(), *__all__])
