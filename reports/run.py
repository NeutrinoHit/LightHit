"""Checks of LightHit: run them, look at the pages, send them to the site.

    python reports/run.py new NAME        write a template to reports/checks/NAME.py
    python reports/run.py run [NAME ...]  run the named checks, or all of them, one after another
    python reports/run.py list            names and questions
    python reports/run.py site            build the pages in reports/_site
    python reports/run.py open            build them and open the browser
    python reports/run.py pack            put the results into one archive, to carry them to another computer
    python reports/run.py add FILE        take such an archive in

``run`` reads the tables from LIGHTHIT_DATA and LIGHTHIT_LASER_DATA and the
events from LIGHTHIT_EVENTS. The other commands need Python alone.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

import site_pages
import store
from report import CHECKS, REPORTS, ROOT, read_check

#: A check that takes longer is stopped, s.
LONGEST_CHECK_S = 3600
#: Text of a new check. The page "Add your test" shows the same file.
TEMPLATE = (REPORTS / "template.py").read_text(encoding="utf-8")


def check_names() -> list[str]:
    """Names of all checks."""
    return sorted(path.stem for path in CHECKS.glob("*.py"))


def new(name: str) -> None:
    """Write the template to ``checks/<name>.py``."""
    path = CHECKS / f"{name}.py"
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise SystemExit("a name has small letters, digits and _, for example bright_laser")
    if path.exists():
        raise SystemExit(f"{path.relative_to(ROOT)} exists already")
    path.write_text(TEMPLATE, encoding="utf-8")
    print(f"edit   {path.relative_to(ROOT)}\nthen   python reports/run.py run {name}")


def run(names: list[str], *, save_references: bool = False) -> int:
    """Run checks one after another, each in its own process; returns how many did not go well."""
    unknown = set(names) - set(check_names())
    if unknown:
        raise SystemExit(f"no such check: {', '.join(sorted(unknown))}. All names: python reports/run.py list")
    # The matrix library has threads of its own; with those of Numba they wait for each other.
    environment = {"OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **os.environ,
                   "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")]))}
    if save_references:
        environment["LIGHTHIT_SAVE_REFERENCES"] = "1"
    bad = 0
    for name in names or check_names():
        print(f"{name} ...", flush=True)
        folder = REPORTS / "_run" / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        record = run_one(name, folder, environment)
        shutil.rmtree(folder)
        bad += record["status"] in ("failed", "error")
        place = "private, stays here" if record["private"] else f"version {record['version']}"
        print(f"    {record['status']}, {record['seconds'] or 0:.0f} s, {place}")
        if record["message"]:
            print("    " + record["message"].strip().replace("\n", "\n    "), flush=True)
    print("pages: python reports/run.py open")
    return bad


def run_one(name: str, folder: Path, environment: dict) -> dict:
    """Run ``report.py`` for one check and store its result, also when the process died."""
    try:
        code = subprocess.run([sys.executable, REPORTS / "report.py", name, folder], cwd=ROOT, env=environment,
                              timeout=LONGEST_CHECK_S).returncode
        end = f"The process ended with code {code}."
    except subprocess.TimeoutExpired:
        end = f"Stopped after {LONGEST_CHECK_S} s."
    path = folder / "record.json"
    if not path.is_file():
        raise SystemExit(f"{name} did not start: does `import lighthit` work in this Python?")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["status"] == "running":
        record.update(status="error", message=end)
        path.write_text(json.dumps(record), encoding="utf-8")
    return store.install(folder)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands.add_parser("new", help="write a template").add_argument("name")
    running = commands.add_parser("run", help="run checks")
    running.add_argument("names", nargs="*", metavar="NAME")
    running.add_argument("--save-references", action="store_true", help="store the answers of report.reference")
    commands.add_parser("list", help="names and questions")
    for name in ("site", "open"):
        page = commands.add_parser(name, help="build the pages" + (" and open them" if name == "open" else ""))
        page.add_argument("--output", type=Path, help="directory of the pages")
        page.add_argument("--private", action="store_true", help="the pages of your own model, for you alone")
    commands.add_parser("pack", help="write the archive").add_argument("version", nargs="?")
    adding = commands.add_parser("add", help="take an archive in")
    adding.add_argument("file", type=Path)
    adding.add_argument("--viewers-only", action="store_true", help="only the 3D pages")
    args = parser.parse_args()

    if args.command == "new":
        new(args.name)
    elif args.command == "run":
        sys.exit(1 if run(args.names, save_references=args.save_references) else 0)
    elif args.command == "list":
        for name in check_names():
            print(f"{name:26s} {read_check(name).title}")
    elif args.command in ("site", "open"):
        output = args.output or REPORTS / ("_site_private" if args.private else "_site")
        home = site_pages.build(store.PRIVATE if args.private else store.DATA, output, private=args.private)
        print(home)
        if args.command == "open":
            webbrowser.open(home.resolve().as_uri())
    elif args.command == "pack":
        archive = store.pack(args.version)
        print(f"{archive}  {archive.stat().st_size / 1e6:.1f} MB")
    elif args.command == "add":
        print("\n".join(store.add(args.file, viewers_only=args.viewers_only)) or "nothing to add")


if __name__ == "__main__":
    main()
