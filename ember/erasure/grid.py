"""Preset grid axes that a config may pin to a subset.

Several methods sweep a per-model preset list (CRISP layer ranges, SNMF
in/out layer ranges, RMU update settings). By default the grid uses the
full preset list. A config may instead list a subset to sweep. Values
outside the allowed presets are an error.
"""
from __future__ import annotations

from typing import Any, Callable, Hashable, List, Optional, Sequence


def _identity(x: Any) -> Any:
    return x


def pin(
    axis: str,
    model_name: str,
    allowed: Sequence[Any],
    pinned: Optional[Sequence[Any]],
    *,
    default: Optional[Sequence[Any]] = None,
    normalize: Callable[[Any], Any] = _identity,
    key: Callable[[Any], Hashable] = _identity,
) -> List[Any]:
    """Values for one preset axis.

    Returns ``default`` (or every ``allowed`` value) when ``pinned`` is None.
    Otherwise returns the ``pinned`` values after ``normalize``, and raises
    ``ValueError`` if any is not in ``allowed`` (compared by ``key``).
    """
    if pinned is None:
        return list(allowed if default is None else default)
    values = [normalize(v) for v in pinned]
    allowed_keys = {key(a) for a in allowed}
    invalid = [v for v in values if key(v) not in allowed_keys]
    if invalid:
        raise ValueError(f"Invalid {axis} {invalid} for {model_name!r}; "
                         f"allowed: {sorted(allowed_keys)}")
    return values


__all__ = ["pin"]
