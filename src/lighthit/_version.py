"""Version of the LightHit package.

The one place of the version number. The packaging reads it from here
(``pyproject.toml``: ``version = {attr = "lighthit._version.VERSION"}``), and
it imports nothing, so the build can read it without the dependencies.
"""

#: Version of the package, PEP 440.
VERSION = "0.3.0a11"

__all__ = ["VERSION"]
