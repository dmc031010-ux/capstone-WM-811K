"""TTY-aware tqdm progress bar helpers for interactive terminals without polluting log files."""

from __future__ import annotations

import os
import sys

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None


def _is_enabled() -> bool:
    if os.environ.get("TQDM_DISABLE") == "1":
        return False
    if os.environ.get("TQDM_FORCE") == "1":
        return True
    return sys.stderr.isatty()


class _DummyBar:
    def __init__(self, iterable=None):
        self._iterable = iterable

    def __iter__(self):
        return iter(self._iterable) if self._iterable is not None else iter(())

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def update(self, n: int = 1) -> None:
        pass

    def set_postfix(self, ordered_dict=None, refresh: bool = True, **kwargs) -> None:
        pass

    def close(self) -> None:
        pass


def pbar(iterable=None, *, total=None, desc: str = "", unit: str = "it", leave: bool = True, initial: int = 0):
    """Return a live tqdm bar in TTY/forced mode, or a silent no-op wrapper otherwise."""
    if _tqdm is None or not _is_enabled():
        return _DummyBar(iterable)
    return _tqdm(
        iterable=iterable,
        total=total,
        initial=initial,
        desc=desc,
        unit=unit,
        leave=leave,
        dynamic_ncols=True,
        mininterval=0.5,
        file=sys.stderr,
    )


def log_line(msg: str) -> None:
    """Write a status line cleanly above any active tqdm bar."""
    if _tqdm is not None and _is_enabled():
        _tqdm.write(msg, file=sys.stdout)
        sys.stdout.flush()
    else:
        print(msg, flush=True)
