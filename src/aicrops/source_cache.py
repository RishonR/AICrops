"""Bounded logical source-cache accounting without repeated pathlib stat calls."""

import os
import shutil
from pathlib import Path

SOURCE_CACHE = 12 * 1024**3
RESERVE = 80530636800


def logical_cache_size(root):
    root = Path(root)
    if not root.is_dir():
        raise ValueError("existing source-cache directory required")
    pending, total, files = [str(root)], 0, 0
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                # The source cache contains direct regular files, not external
                # links. Reject links rather than silently undercount targets.
                if entry.is_symlink():
                    raise ValueError("source-cache links require explicit accounting")
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
                    files += 1
    return total, files


def resources(root):
    """Same byte/reserve policy as the serial pilot's original resource check."""
    if shutil.disk_usage(root).free < RESERVE + SOURCE_CACHE + 2 * 1024**3:
        raise ValueError("protected Phase 4B storage reserve reached")
    retained, _ = logical_cache_size(root)
    if retained > SOURCE_CACHE:
        raise ValueError("limited pilot retention cap reached")
    return retained
