"""Why
---
Expose the point-Green command through ``python -m lighthit``.

Notation
--------
The exit status is the integer returned by :func:`lighthit.cli.main`.

Method
------
1. Pass the command-line arguments to the point-Green route described in
   ``docs/command-line.md``.
"""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
