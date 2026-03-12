"""
utils.py
--------
Shared utility functions used across the spotifysuggest pipeline.

Covers:
- Logging setup
- Path / directory helpers
- Parquet read / write wrappers
- Timing / progress decorators
- Miscellaneous data-frame helpers

TODO: Add unit tests in tests/test_utils.py for every public function.
"""

from __future__ import annotations

import logging
import time
import functools
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import LOG_LEVEL


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str) -> logging.Logger:
    """
    Return a module-level logger pre-configured with a consistent format.

    Parameters
    ----------
    name:
        Typically ``__name__`` from the calling module.

    Returns
    -------
    logging.Logger
    """
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger(name)


logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: Path) -> Path:
    """
    Create *path* (and all intermediate parents) if it does not exist.

    Parameters
    ----------
    path:
        Directory to create.

    Returns
    -------
    Path
        The same *path* argument, for chaining convenience.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_files(directory: Path, glob: str = "*") -> list[Path]:
    """
    Return a sorted list of files in *directory* matching *glob*.

    Parameters
    ----------
    directory:
        Directory to search.
    glob:
        Glob pattern, e.g. ``"*.csv"`` or ``"*.parquet"``.

    Returns
    -------
    list[Path]

    TODO: Add recursive option when subdirectory traversal is needed.
    """
    return sorted(directory.glob(glob))


# ---------------------------------------------------------------------------
# Parquet I/O wrappers
# ---------------------------------------------------------------------------

def write_parquet(df: pd.DataFrame, path: Path, **kwargs: Any) -> None:
    """
    Write a pandas DataFrame to a Parquet file via PyArrow.

    Parameters
    ----------
    df:
        DataFrame to persist.
    path:
        Destination file path (parent directory is created if missing).
    **kwargs:
        Forwarded to ``pyarrow.parquet.write_table``.

    TODO: Add schema validation / enforcement before writing.
    TODO: Support partitioned writes for large datasets.
    """
    ensure_dir(path.parent)
    table = pa.Table.from_pandas(df)
    pq.write_table(table, path, **kwargs)
    logger.info("Wrote %d rows → %s", len(df), path)


def read_parquet(path: Path, **kwargs: Any) -> pd.DataFrame:
    """
    Read a Parquet file into a pandas DataFrame via PyArrow.

    Parameters
    ----------
    path:
        Source file path.
    **kwargs:
        Forwarded to ``pyarrow.parquet.read_table``.

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.

    TODO: Add column pruning / predicate pushdown helpers for large files.
    """
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    table = pq.read_table(path, **kwargs)
    df = table.to_pandas()
    logger.info("Read %d rows ← %s", len(df), path)
    return df


# ---------------------------------------------------------------------------
# Decorators
# ---------------------------------------------------------------------------

def timeit(func: Callable) -> Callable:
    """
    Decorator that logs the wall-clock execution time of *func*.

    Usage
    -----
    ::

        @timeit
        def my_slow_function():
            ...
    """
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        logger.info("%s completed in %.2f s", func.__qualname__, elapsed)
        return result
    return wrapper


# ---------------------------------------------------------------------------
# DataFrame helpers
# ---------------------------------------------------------------------------

def assert_columns_present(df: pd.DataFrame, required: list[str], context: str = "") -> None:
    """
    Raise ``ValueError`` if any column in *required* is missing from *df*.

    Parameters
    ----------
    df:
        DataFrame to inspect.
    required:
        Column names that must be present.
    context:
        Optional description used in the error message for easier debugging.

    TODO: Extend to also validate dtypes once schemas are finalised.
    """
    missing = [c for c in required if c not in df.columns]
    if missing:
        msg = f"Missing columns {missing}"
        if context:
            msg += f" in {context}"
        raise ValueError(msg)


def drop_duplicates_logged(df: pd.DataFrame, subset: list[str], context: str = "") -> pd.DataFrame:
    """
    Deduplicate *df* on *subset* columns, logging how many rows were removed.

    Parameters
    ----------
    df:
        Input DataFrame.
    subset:
        Column(s) to consider for deduplication.
    context:
        Label for log output.

    Returns
    -------
    pd.DataFrame
        Deduplicated copy of *df*.
    """
    before = len(df)
    df = df.drop_duplicates(subset=subset)
    removed = before - len(df)
    if removed:
        logger.info("Removed %d duplicate rows%s", removed, f" ({context})" if context else "")
    return df
