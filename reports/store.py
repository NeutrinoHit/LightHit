"""Records on disk: where they lie, how they enter the store and travel between computers.

Layout::

    data/<version>/<machine>/<check>.json             the record
    data/<version>/<machine>/<check>--<name>.png      its pictures, light and .dark
    data/<version>/<machine>/viewers/<check>--*.html  its 3D pages (not in git)
    private/...                                       the same for a model that is not in the package

The JSON and the pictures of all versions are in git. The 3D pages of a version
travel in the archive ``lighthit-reports-<version>.tar.gz`` of its release.
This module needs the standard library only: the site is built on a computer
without LightHit.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import sys
import tarfile
from os import environ
from pathlib import Path

REPORTS = Path(__file__).resolve().parent
DATA = REPORTS / "data"
PRIVATE = REPORTS / "private"
SCHEMA = "lighthit/report/1"

#: What an archive may contain: version, computer, then a record, a picture or a 3D page.
MEMBER = re.compile(r"\d[\w.]*/[a-z0-9-]+/(?:[a-z0-9_]+\.json|[a-z0-9_]+--[a-z0-9.-]+\.png|viewers/[a-z0-9_]+--[a-z0-9-]+\.html)")
#: A home directory or a data disk: no public file may name one.
PERSONAL_PATH = re.compile(r"/(?:home|Users|mnt|media|root)/\w+")
#: Largest file and largest archive accepted by :func:`add`, bytes.
LARGEST_FILE = 60_000_000
LARGEST_ARCHIVE = 1_000_000_000


def version_key(version: str) -> tuple:
    """Order of versions: alpha, beta and rc come before the release.

    Example
    -------
    >>> sorted(["0.4.0", "0.4.0a10", "0.4.0a4", "0.4.0rc1", "0.3.9"], key=version_key)
    ['0.3.9', '0.4.0a4', '0.4.0a10', '0.4.0rc1', '0.4.0']
    """
    release, stage, number = re.match(r"([\d.]+?)\.?(a|b|rc|$)(\d*)", version).groups()
    return tuple(int(part) for part in release.split(".")), stage or "z", int(number or 0)


def without_paths(text: str) -> str:
    """``text`` with the directories of this computer replaced by names."""
    places = {str(REPORTS.parent): ".", str(Path.home()): "~", sys.prefix: "$PYTHON"}
    places |= {environ[name]: f"${name}" for name in ("LIGHTHIT_DATA", "LIGHTHIT_LASER_DATA", "LIGHTHIT_EVENTS")
               if environ.get(name)}
    for place in sorted(places, key=len, reverse=True):
        text = text.replace(place, places[place])
    return PERSONAL_PATH.sub("/...", text)


def install(folder: Path) -> dict:
    """Move the result of one run from ``folder`` into the store and return its record."""
    record = json.loads(without_paths((folder / "record.json").read_text(encoding="utf-8")))
    name = record["check"]
    target = (PRIVATE if record["private"] else DATA) / record["version"] / record["machine"]["name"]
    # 1. The previous run of the same check goes away as a whole.
    for old in [target / f"{name}.json", *target.glob(f"{name}--*"), *target.glob(f"viewers/{name}--*")]:
        old.unlink(missing_ok=True)
    # 2. Pictures and pages carry the name of the check; the record keeps their checksums.
    record["files"] = {}
    for block in record["blocks"]:
        for key in {"light", "dark", "page"} & set(block):
            place = Path("viewers" if key == "page" else "") / f"{name}--{block[key]}"
            (target / place).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(folder / block[key], target / place)
            block[key] = place.as_posix()
            record["files"][block[key]] = hashlib.sha256((target / place).read_bytes()).hexdigest()
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{name}.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


def load_records(data: Path) -> list[dict]:
    """All records under ``data``, the newest version first, checks by name.

    Each gets ``folder``, its directory relative to ``data``.
    """
    records = []
    for path in sorted(data.glob("*/*/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        records.append(dict(record, folder=path.parent.relative_to(data).as_posix()))
    return sorted(records, key=lambda record: version_key(record["version"]), reverse=True)


def pack(version: str | None = None) -> Path:
    """Write ``lighthit-reports-<version>.tar.gz`` with all public results of a version (the newest by default)."""
    version = version or max((path.name for path in DATA.glob("[0-9]*")), key=version_key, default="")
    files = sorted(path for path in (DATA / version).rglob("*") if path.is_file()) if version else []
    if not files:
        raise SystemExit(f"no public results of version {version or '(none)'} in {DATA.name}/")
    content = {path.relative_to(DATA).as_posix(): path.read_bytes() for path in files}
    check_content(content)
    archive = REPORTS / f"lighthit-reports-{version}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, data in content.items():
            member = tarfile.TarInfo(name)      # without the owner and the time of the file
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return archive


def check_content(content: dict[str, bytes]) -> None:
    """Refuse files that do not belong to public records.

    Every name has to follow the layout, every record has to be public, every
    picture and page has to be the one its record describes, and no text may
    name a directory of a person.
    """
    known = {}
    for name, data in content.items():
        if not MEMBER.fullmatch(name):
            raise SystemExit(f"refused: {name} is not a file of a report")
        if not name.endswith(".png") and PERSONAL_PATH.search(data.decode("utf-8")):
            raise SystemExit(f"refused: {name} names a directory of a computer")
        if name.endswith(".json"):
            record = json.loads(data)
            place = f"{record['version']}/{record['machine']['name']}/{record['check']}.json"
            if record["schema"] != SCHEMA or record["private"] or place != name:
                raise SystemExit(f"refused: {name} is private or is not a record of this place")
            known |= {f"{name.rpartition('/')[0]}/{file}": digest for file, digest in record["files"].items()}
    for name, data in content.items():
        if not name.endswith(".json") and known.get(name) != hashlib.sha256(data).hexdigest():
            raise SystemExit(f"refused: {name} differs from its record")


def add(archive: Path, *, viewers_only: bool = False) -> list[str]:
    """Take the results of ``archive`` into ``data/`` after :func:`check_content`; returns their names.

    ``viewers_only`` leaves records and pictures as they are in git and adds
    the 3D pages: the site needs no more.
    """
    content = {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or member.size > LARGEST_FILE:
                raise SystemExit(f"refused: {member.name} is not a plain file of a report")
            content[member.name] = tar.extractfile(member).read()
            if sum(map(len, content.values())) > LARGEST_ARCHIVE:
                raise SystemExit("refused: the archive is too large")
    check_content(content)
    names = [name for name in content if name.endswith(".html") or not viewers_only]
    for name in names:
        (DATA / name).parent.mkdir(parents=True, exist_ok=True)
        (DATA / name).write_bytes(content[name])
    return names
