r"""Numbers and pictures of the chapters in ``docs/use``, taken from their own examples.

Why
---
A number typed into a page goes stale when the water, the tables or the code
change. Here the Python blocks of a chapter run as a reader runs them, and the
numbers of the text are read from their variables. The pages take them from
``docs/numbers/use.json`` (:file:`docs/conf.py`).

Method
------
1. Run the blocks of a chapter in order, in a process of its own (Geant4 allows
   one simulation per process) and in an empty directory where ``laser-450`` is
   the table of ``LIGHTHIT_LASER_DATA``.
2. Evaluate the expressions of :data:`NUMBERS` on the variables of the chapter.
3. Write the numbers and copy the pictures of :data:`PICTURES` to ``docs/figures/use``.

Usage::

    LIGHTHIT_DATA=... LIGHTHIT_LASER_DATA=... python scripts/book_numbers.py [02 03 ...]

Chapters that are not named keep their numbers.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
import os
from contextlib import redirect_stdout
from multiprocessing import get_context
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = ROOT / "docs" / "use"
OUTPUT = ROOT / "docs" / "numbers" / "use.json"
PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```$", re.MULTILINE | re.DOTALL)

#: What the text of a chapter quotes: name of the number and its expression.
#: ``printed`` is everything the blocks printed.
NUMBERS = {
    "02": dict(direct_pe="light.charge_pe.sum()", brightest_pe="light.charge_pe.max()"),
    "03": dict(total_pe="response.charge_pe.sum()", active="response.active.sum()",
               orders_pe="response.charge_components_pe.sum(axis=0)",
               scattered_percent="100 * response.charge_components_pe[:, 1:].sum() / response.charge_pe.sum()"),
    "04": dict(flash_pe="charge_pe.sum()",
               difference="abs(response.charge_pe / charge_pe - 1)[response.active].max()"),
    "05": dict(direct_pe="direct.charge_pe.sum()", total_pe="response.charge_pe.sum()",
               active="response.active.sum()"),
    "06": {f"{name}_{what}": f"float(re.search(r'{name} (\\S+) (\\S+)', printed).group({group}))"
           for name in ("electron", "photon", "pion") for group, what in ((1, "pe"), (2, "active"))},
    "07": dict(total_pe="response.charge_pe.sum()"),
    "08": dict(total_pe="response.charge_pe.sum()"),
}
#: Pictures the chapters draw and the book shows.
PICTURES = ("first-light.png", "electron.png", "flash.png")


def run_chapter(number: str, folder: Path) -> dict:
    """Run the blocks of chapter ``number`` in ``folder`` and return its numbers (steps 1 and 2)."""
    [chapter] = CHAPTERS.glob(f"{number}-*.md")
    code = "\n".join(PYTHON_BLOCK.findall(chapter.read_text(encoding="utf-8")))
    scope, printed = {"__name__": "chapter", "re": re}, io.StringIO()
    os.chdir(folder)
    with redirect_stdout(printed):
        exec(compile(code, str(chapter), "exec"), scope)
    scope["printed"] = printed.getvalue()
    values = {}
    for name, expression in NUMBERS[number].items():
        value = eval(expression, scope)
        values[name] = value.tolist() if hasattr(value, "tolist") else value
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("chapters", nargs="*", default=sorted(NUMBERS), help="numbers of the chapters")
    chapters = parser.parse_args().chapters
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["BROWSER"] = "true"
    numbers = json.loads(OUTPUT.read_text()) if OUTPUT.is_file() else {}
    one_chapter = ProcessPoolExecutor(1, mp_context=get_context("spawn"), max_tasks_per_child=1)
    with TemporaryDirectory() as folder, one_chapter:
        folder = Path(folder)
        if "LIGHTHIT_LASER_DATA" in os.environ:
            (folder / "laser-450").symlink_to(Path(os.environ["LIGHTHIT_LASER_DATA"]).resolve())
        for number in chapters:
            numbers[f"ch{number}"] = one_chapter.submit(run_chapter, number, folder).result()
            sys.stdout.write(f"{number}: {json.dumps(numbers[f'ch{number}'])}\n")
            OUTPUT.write_text(json.dumps(numbers, indent=1, sort_keys=True) + "\n")
        for name in PICTURES:
            if (folder / name).is_file():
                shutil.copy2(folder / name, ROOT / "docs" / "figures" / "use" / name)


if __name__ == "__main__":
    main()
