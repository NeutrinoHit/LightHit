"""Memory that the operating system can give to this process now, and maps that keep few results in it.

Why
---
Some tables are loaded into memory only when they fit
(:mod:`lighthit.receiver_first_atlas`). The free memory is a snapshot and
reserves nothing. When it cannot be read, :func:`available_bytes` raises, so a
caller chooses a fixed budget and never guesses the machine size.

``ThreadPoolExecutor.map`` starts every item at once. When its results are read
more slowly than they are made, all of them wait in memory. :func:`map_in_order`
starts an item only when an earlier result has been read.

Method
------
1. **macOS**: the pages that ``vm_stat`` reports as free, inactive and
   speculative, times its page size.
2. **Linux**: ``MemAvailable`` of ``/proc/meminfo``, lowered to
   ``memory.max - memory.current`` of the process's cgroup (version 2) and of
   each cgroup above it, since a parent may set the tighter limit.
3. **Other systems**: ``SC_AVPHYS_PAGES`` times ``SC_PAGE_SIZE`` of
   ``os.sysconf``.
4. **Bounded map** (:func:`map_in_order`): a queue of at most ``ahead`` started
   items, read from its front, so the results come in the order of the items.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

#: Pages that macOS can hand out at once (step 1).
MACOS_AVAILABLE_PAGES = ('Pages free', 'Pages inactive', 'Pages speculative')

#: Bytes in the "kB" of ``/proc/meminfo`` (step 2). The kernel prints a page
#: count ``num`` as ``num << (PAGE_SHIFT - 10)`` followed by " kB"
#: (``show_val_kb`` in ``fs/proc/meminfo.c``), that is bytes / 2**10.
MEMINFO_KB_BYTES = 1024


def available_bytes() -> int:
    """Memory available to this process now, bytes (steps 1-3 of the module docstring).

    Returns
    -------
    int
        Bytes available, at most the cgroup limit on Linux.

    Raises
    ------
    RuntimeError
        If the system does not report it.

    Example
    -------
    >>> available_bytes() > 0
    True
    """
    # 1. macOS: vm_stat
    if sys.platform == 'darwin':
        report = subprocess.check_output(['vm_stat'], text=True)
        page_size = re.search(r'page size of (\d+) bytes', report)
        pages = dict((name, int(count)) for name, count in
                     re.findall(r'^([^:\n]+):\s+(\d+)\.', report, re.M))
        if page_size is None or any(name not in pages for name in MACOS_AVAILABLE_PAGES):
            raise RuntimeError('cannot read available memory')
        return int(page_size[1]) * sum(pages[name] for name in MACOS_AVAILABLE_PAGES)

    # 2. Linux: MemAvailable, bounded by the cgroup limits
    if sys.platform.startswith('linux'):
        values = {}
        for line in Path('/proc/meminfo').read_text().splitlines():
            name, value = line.split(':', 1)
            values[name] = int(value.split()[0]) * MEMINFO_KB_BYTES
        available = values['MemAvailable']
        # cgroup paths are relative to the current cgroup namespace; the
        # unified hierarchy (version 2) is the line "0::<path>"
        for line in Path('/proc/self/cgroup').read_text().splitlines():
            hierarchy, controllers, relative = line.split(':', 2)
            if hierarchy != '0' or controllers:
                continue
            root = Path('/sys/fs/cgroup')
            directory = root / relative.lstrip('/')
            while directory == root or root in directory.parents:
                try:
                    limit = (directory / 'memory.max').read_text().strip()
                    used = int((directory / 'memory.current').read_text())
                    if limit != 'max':
                        available = min(available, max(0, int(limit) - used))
                except FileNotFoundError:
                    pass
                if directory == root:
                    break
                directory = directory.parent
        return available

    # 3. other systems
    try:
        return os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    except (AttributeError, ValueError, OSError) as error:
        raise RuntimeError('cannot read available memory') from error


def map_in_order(pool: ThreadPoolExecutor, function: Callable, items: Iterable, *, ahead: int) -> Iterator:
    """``function(item)`` of every item, in the order of the items, at most ``ahead`` started and not yet read (step 4).

    Parameters
    ----------
    pool : ThreadPoolExecutor
    function : callable
    items : iterable
    ahead : int
        Twice the number of threads keeps them busy.

    Yields
    ------
    The results, as the caller asks for them.

    Example
    -------
    >>> with ThreadPoolExecutor(2) as pool:
    ...     list(map_in_order(pool, abs, [-1, 2, -3], ahead=2))
    [1, 2, 3]
    """
    waiting = deque()
    for item in items:
        if len(waiting) == ahead:
            yield waiting.popleft().result()
        waiting.append(pool.submit(function, item))
    while waiting:
        yield waiting.popleft().result()
