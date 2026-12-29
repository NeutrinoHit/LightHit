"""Sphinx settings of the LightHit textbook.

The book is built from the repository root, so that the chapters and the
notebooks of ``notebooks/`` keep their relative links::

    make -C docs html          # result: docs/_build/html/index.html

Every module of ``src/lighthit`` gets its page from its docstrings; the pages
are written anew at every build (``docs/api/``), so a new module appears
without editing this file. Notebooks are executed once and kept in
``docs/_build/.jupyter_cache``; a later build runs only the notebooks whose
code changed. They read the tables of the default model, ``lighthit.baikal_model``
(``LIGHTHIT_DATA``, see ``docs/Makefile``); the book refuses any other model, so
that all its pages speak of one water. The numbers in the text of ``docs/use``
come from ``docs/numbers/use.json``, written by ``scripts/book_numbers.py``: a
page quotes them as ``{{ "%.1f" % ch03.total_pe }}``.
"""
import json
import os
import pkgutil
import re
import shutil
import sys
from pathlib import Path

from docutils import nodes
from sphinx.util.docutils import SphinxDirective

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import lighthit  # noqa: E402

project = "LightHit"
author = "Dmitry V. Naumov"
copyright = author
version = release = lighthit.__version__
root_doc = "docs/index"
language = "en"

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinxcontrib.mermaid",
]

# The source directory is the repository root; only these files are pages: the
# notebooks are those that docs/index.md names.
NOTEBOOKS = re.findall(r"^/(notebooks/\w+)$", (DOCS / "index.md").read_text(), re.MULTILINE)
include_patterns = ["docs/index.md", "docs/use/*.md", "docs/book/*.md", "docs/pencil-validation.md",
                    "docs/reports.md", "docs/api/*.rst", *(f"{name}.ipynb" for name in NOTEBOOKS)]
exclude_patterns = ["docs/_build", "**/.ipynb_checkpoints"]

# Markdown pages: $...$ math, ```mermaid fences as diagrams, heading anchors.
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "substitution"]
myst_substitutions = json.loads((DOCS / "numbers" / "use.json").read_text(encoding="utf-8"))
myst_fence_as_directive = ["mermaid"]
myst_heading_anchors = 3

# Notebooks: run once, then only when their code changes.
nb_execution_mode = "cache"
nb_execution_cache_path = str(DOCS / "_build" / ".jupyter_cache")

# The laser workshop runs with a finished table: the build of the table takes too
# long for a book. Without the table the page shows the code only.
WORKSHOP = ROOT / "notebooks" / "laser-work"
WORKSHOP_RUNS = (WORKSHOP / "laser-532" / "laser-data.json").is_file()
nb_execution_excludepatterns = [] if WORKSHOP_RUNS else ["*laser_workshop.ipynb"]

# Without tables the notebooks that read LIGHTHIT_DATA are shown as code only.
# With them the model has to be the default one.
if os.environ.get("LIGHTHIT_DATA"):
    _model = lighthit.Detector.open().model
    if _model.medium.provenance != lighthit.baikal_model().medium.provenance:
        raise SystemExit("the book is built with the tables of the default model only: lighthit.baikal_model")
else:
    nb_execution_excludepatterns += [
        f"*{name}.ipynb" for name in NOTEBOOKS
        if "LIGHTHIT_DATA" in (ROOT / f"{name}.ipynb").read_text(encoding="utf-8")]
nb_execution_timeout = 1200          # s per cell, as in tests/test_notebooks.py
nb_execution_raise_on_error = False  # a failing notebook shows its error on the page
nb_execution_show_tb = True

# Docstrings: numpy style; members in source order.
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_ivar = True             # "Attributes" as fields: no second entry per field
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {"members": True, "show-inheritance": True}

# A name such as ``array`` or ``path`` is a field of several classes; the first
# target is taken, which is the one the reader expects in its module.
suppress_warnings = ["ref.python"]

html_theme = "sphinx_book_theme"
html_title = "LightHit"
html_static_path = []
html_theme_options = {
    "show_toc_level": 2,
    "navigation_with_keys": False,
}

_SKIP = ("lighthit.tests", "lighthit.assets", "lighthit.figures")


def _modules():
    """Names of all modules of the package, tests and data folders left out."""
    names = ["lighthit"]
    for info in pkgutil.walk_packages([str(SRC / "lighthit")], prefix="lighthit."):
        if not info.name.startswith(_SKIP) and info.name != "lighthit.__main__":
            names.append(info.name)
    return sorted(names, key=lambda n: (n.rsplit(".", 1)[-1].startswith("_"), n))


# The modules a user of lighthit.Detector meets: the detector itself, the
# model of water and OMs, the sources, the response and the viewer.
PUBLIC_MODULES = ["lighthit", "lighthit.detector", "lighthit.bgvd", "lighthit.model",
                  "lighthit.sources", "lighthit.event", "lighthit.transport",
                  "lighthit.viewer", "lighthit.cli"]


def _write_api_pages(app):
    """Write ``docs/api/<module>.rst`` for every module and the index of them."""
    api = DOCS / "api"
    api.mkdir(exist_ok=True)
    for old in api.glob("*.rst"):
        old.unlink()
    names = _modules()
    for name in names:
        title = f"``{name}``"
        # a package lists what it re-exports in __all__; those objects have
        # their page in their own module, so a package shows only its own
        package = (SRC / name.replace(".", "/") / "__init__.py").is_file()
        option = "   :ignore-module-all:\n" if package else ""
        (api / f"{name}.rst").write_text(
            f"{title}\n{'=' * len(title)}\n\n.. automodule:: {name}\n{option}")
    lines = ["Reference", "=========", "",
             "One page per module, written from its docstrings. The modules a",
             "calculation uses come first; the others are the parts of the",
             "routes and tables they call.", "",
             ".. toctree::", "   :caption: Modules of a calculation", "   :maxdepth: 1", ""]
    lines += [f"   {name}" for name in PUBLIC_MODULES]
    lines += ["", ".. toctree::", "   :caption: Modules of the routes and tables",
              "   :maxdepth: 1", ""]
    lines += [f"   {name}" for name in names if name not in PUBLIC_MODULES]
    (api / "index.rst").write_text("\n".join(lines) + "\n")


_HEADING = re.compile(r"^(\s*)(\S.*?)\s*$")


def _headings_to_rubrics(app, what, name, obj, options, lines):
    """Turn the free headings of a docstring (``Why``, ``Method``, ...) into rubrics.

    A docstring cannot hold section titles; napoleon converts the sections it
    knows (``Parameters``, ``Returns``, ...) and leaves the rest, which this
    hook rewrites as ``.. rubric:: <title>``.
    """
    i = 0
    while i < len(lines) - 1:
        head, under = lines[i], lines[i + 1]
        match = _HEADING.match(head)
        if (match and under.strip() and set(under.strip()) <= set("-=~")
                and len(under.strip()) == len(head.strip())):
            indent = match.group(1)
            lines[i:i + 2] = [f"{indent}.. rubric:: {head.strip()}", ""]
        i += 1


#: Words that belong to the history or the making of the code, not to the book.
BOOK_BANNED = re.compile(
    r"\b(?:19|20)\d\d-\d\d-\d\d\b|\bgolden\b|\brewrit|\breview|\bformer(?:ly)?\b"
    r"|\bwas (?:removed|replaced|deleted)\b|\bdefault since\b|experiments/"
    r"|known-issues|route-speed|usage-map|code-style|(?-i:\bDN\b)",
    re.IGNORECASE)


def _check_book_words(app, docname, source):
    """Warn on dates, process words and internal page names in ``docs/book/``."""
    if not docname.startswith("docs/book/"):
        return
    from sphinx.util import logging
    log = logging.getLogger(__name__)
    for number, line in enumerate(source[0].splitlines(), start=1):
        for match in BOOK_BANNED.finditer(line):
            log.warning("book: %r does not belong in a chapter", match.group(),
                        location=(docname, number))


def _write_root_redirect(app, exception):
    """Write ``index.html`` at the top of the output, leading to the contents."""
    if exception is None and app.builder.format == "html":
        Path(app.outdir, "index.html").write_text(
            '<!DOCTYPE html><meta charset="utf-8">'
            '<meta http-equiv="refresh" content="0; url=docs/index.html">'
            '<a href="docs/index.html">LightHit</a>\n')


#: Viewer pages of ``scripts/viewer_gallery/pages.py``; not kept in git.
VIEWERS = DOCS / "viewers"


class Viewer(SphinxDirective):
    """``{viewer} muon``: the page ``docs/viewers/muon.html`` in a frame, with a link to it.

    A build without the generated pages shows a note in its place.
    """

    required_arguments = 1

    def run(self):
        name = self.arguments[0]
        if not (VIEWERS / f"{name}.html").is_file():
            note = nodes.note()
            note += nodes.paragraph(text="The interactive page is written by scripts/viewer_gallery/pages.py "
                                         "and is absent from this build.")
            return [note]
        page = "../" * self.env.docname.count("/") + f"viewers/{name}.html"
        return [nodes.raw("", f'<iframe src="{page}?embed=1" title="Event viewer: {name}" loading="lazy" '
                              'style="width:100%;height:560px;border:0;border-radius:8px" allowfullscreen></iframe>'
                              f'<p><a href="{page}" target="_blank" rel="noopener">Open the full viewer</a></p>',
                          format="html")]


def _copy_workshop_viewer(app, exception):
    """Copy the viewer page of the laser workshop next to the page of the notebook."""
    page = WORKSHOP / "viewer.html"
    if exception is None and app.builder.format == "html" and WORKSHOP_RUNS and page.is_file():
        target = Path(app.outdir, "notebooks", WORKSHOP.name)
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(page, target / page.name)


def _copy_viewers(app, exception):
    """Copy the viewer pages to ``viewers/`` of the output."""
    if exception is None and app.builder.format == "html" and VIEWERS.is_dir():
        target = Path(app.outdir, "viewers")
        target.mkdir(exist_ok=True)
        for page in VIEWERS.glob("*.html"):
            shutil.copy2(page, target / page.name)


def _open_notebook_cache(app):
    """Make the cache of the notebooks before the parallel readers start.

    In a build from an empty folder every reader would make it, and all but the
    first would stop with FileExistsError.
    """
    from jupyter_cache import get_cache

    get_cache(nb_execution_cache_path).db


def setup(app):
    app.add_directive("viewer", Viewer)
    app.connect("build-finished", _copy_viewers)
    app.connect("build-finished", _copy_workshop_viewer)
    app.connect("build-finished", _write_root_redirect)
    app.connect("source-read", _check_book_words)
    app.connect("builder-inited", _write_api_pages)
    app.connect("builder-inited", _open_notebook_cache)
    app.connect("autodoc-process-docstring", _headings_to_rubrics, priority=600)
