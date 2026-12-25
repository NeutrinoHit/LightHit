"""Static pages of the reports, from the records alone.

Method
------
1. :func:`build` reads all records, leaves out private ones and groups the
   rest into runs: one version on one computer.
2. The front page shows the newest run and the list of all runs
   (:func:`front_page`); every run has a page (:func:`run_page`) and every
   check in it another (:func:`check_page`).
3. A number is compared with the same number of the nearest earlier version,
   a time with the earlier version on the same computer (:func:`earlier`).

The pages need no script and no network. Standard library only.
"""
from __future__ import annotations

import hashlib
import html
import io
import keyword
import re
import shutil
import tokenize
from itertools import compress
from pathlib import Path

from report import REPORTS, SCHEMA, STATUS
from store import load_records, version_key

BOOK = "https://neutrinohit.github.io/LightHit/docs/index.html"
REPOSITORY = "https://github.com/NeutrinoHit/LightHit"
#: Mark and word of every status: the colour is never the only sign.
MARKS = {"passed": "✓", "failed": "✗", "measured": "•", "missing": "–", "error": "!"}
#: Relative change below which two versions agree, the rounding of a sum of floating-point numbers.
SAME = 1e-9


def escape(text: object) -> str:
    """Text for HTML; `words` in backticks become code."""
    return re.sub(r"`+([^`]+)`+", r"<code>\1</code>", html.escape(str(text)))


def show(value: float | str | None, digits: int = 4) -> str:
    """A number for people.

    Example
    -------
    >>> show(502.123), show(-91.0), show(1.234e-7), show(None)
    ('502.1', '−91', '1.234×10<sup>−7</sup>', '')
    """
    if value is None or isinstance(value, str):
        return escape(value or "")
    if value == int(value) and abs(value) < 1e6:
        return str(int(value)).replace("-", "−")
    mantissa, _, exponent = f"{value:.{digits}g}".partition("e")
    text = f"{mantissa}×10<sup>{int(exponent)}</sup>" if exponent else mantissa
    return text.replace("-", "−")


def change(now: float | None, before: float | None) -> str:
    """How a number moved between versions, in percent.

    Example
    -------
    >>> change(101.0, 100.0), change(5.0, 5.0), change(5.0, None)
    ('+1 %', 'same', 'new')
    """
    if now is None or before is None:
        return "new"
    if abs(now - before) <= SAME * abs(before):
        return "same"
    text = f"{100 * (now / before - 1):+.2g} %" if before else f"{now - before:+.2g}"
    return text.replace("-", "−")


def show_time(seconds: float | None) -> str:
    """A time with a fitting unit.

    Example
    -------
    >>> show_time(52.31), show_time(0.0471), show_time(2e-6)
    ('52.3 s', '47.1 ms', '2 µs')
    """
    if seconds is None:
        return ""
    unit, factor = ("s", 1) if seconds >= 1 else ("ms", 1e3) if seconds >= 1e-3 else ("µs", 1e6)
    return f"{show(seconds * factor, 3)} {unit}"


def table(columns: list[str], rows: list[list[str]], *, words: int = 1) -> str:
    """A table of ready HTML cells: ``words`` columns of text, then numbers aligned to the right.

    A column without a single cell is left out.
    """
    filled = [any(row[column] for row in rows) for column in range(len(columns))]
    columns = list(compress(columns, filled))
    rows = [list(compress(row, filled)) for row in rows]
    head = "".join(f"<th>{escape(column)}</th>" for column in columns)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="wide"><table class="words{words}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def badge(status: str) -> str:
    """The word and the mark of a status."""
    return f'<span class="badge {status}" title="{STATUS[status]}">{MARKS[status]} {status}</span>'


def page(title: str, body: str, *, depth: int, private: bool) -> str:
    """The frame of every page; ``depth`` is the number of directories above it."""
    up = "../" * depth
    warning = '<p class="private">Private results of your own model. Do not publish them.</p>' if private else ""
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><link rel="stylesheet" href="{up}style.css"></head>
<body><header><a class="brand" href="{up}index.html">LightHit reports</a>
<nav><a href="{up}add-your-test.html">Add your test</a> <a href="{BOOK}">Book</a> <a href="{REPOSITORY}">Code</a></nav></header>
<main>{warning}{body}</main></body></html>
"""


# --- Comparison with earlier versions ---------------------------------------------

def earlier(record: dict, records: list[dict], *, same_computer: bool = False) -> dict | None:
    """The same check in the nearest earlier version, on the same computer if there is one."""
    before = [other for other in records if other["check"] == record["check"]
              and version_key(other["version"]) < version_key(record["version"])
              and other["status"] not in ("missing", "error")]
    here = [other for other in before if other["machine"]["name"] == record["machine"]["name"]]
    choice = here if same_computer else here or before
    return max(choice, key=lambda other: version_key(other["version"]), default=None)


def values(record: dict | None, kind: str, field: str) -> dict[str, float]:
    """``name -> field`` of the numbers or times of a record."""
    return {item["name"]: item[field] for item in record[kind]} if record else {}


def old_cell(text: str, previous: dict | None) -> str:
    """A value of an earlier version with the name of that version."""
    return f'{text} <small>{previous["version"]}</small>' if text and previous else ""


def number_rows(record: dict, records: list[dict]) -> list[list[str]]:
    """Rows of the table of numbers: name, value, expectation, earlier value, change, verdict."""
    previous = earlier(record, records)
    before = values(previous, "numbers", "value")
    rows = []
    for item in record["numbers"]:
        unit = f' {escape(item["unit"])}' if item["unit"] else ""
        expected = "" if item["passed"] is None else f'{show(item["expected"])} ± {show(item["tolerance"], 2)}'
        verdict = "" if item["passed"] is None else badge("passed" if item["passed"] else "failed")
        old = before.get(item["name"])
        rows.append([escape(item["name"]), f'<b>{show(item["value"])}</b>{unit}', expected, old_cell(show(old), previous),
                     change(item["value"], old) if previous else "", verdict])
    return rows


def time_rows(record: dict, records: list[dict]) -> list[list[str]]:
    """Rows of the table of times: name, first call, repeated call and its spread, threads, earlier time, change."""
    previous = earlier(record, records, same_computer=True)
    again = values(previous, "times", "again_s")
    first = values(previous, "times", "first_s")
    rows = []
    for item in record["times"]:
        repeated = item["again_s"] is not None
        now = item["again_s"] if repeated else item["first_s"]
        old = (again if repeated else first).get(item["name"])
        rows.append([escape(item["name"]), show_time(item["first_s"]), f'<b>{show_time(item["again_s"])}</b>' if repeated else "",
                     show_time(item["spread_s"]) if item["repeats"] > 1 else "", str(item["threads"]),
                     old_cell(show_time(old), previous), change(now, old) if previous else ""])
    return rows


NUMBER_COLUMNS = ["number", "value", "expected", "earlier version", "change", ""]
TIME_COLUMNS = ["time", "first call", "repeated", "spread", "threads", "earlier version", "change"]


# --- Pages ------------------------------------------------------------------------

def score(run: list[dict]) -> str:
    """Passed checks among those that could pass: a missing input or a pure measurement does not count."""
    ends = [record["status"] for record in run]
    return f'{ends.count("passed")} of {sum(end in ("passed", "failed", "error") for end in ends)}'


def tiles(run: list[dict]) -> str:
    """How many checks ended in each way."""
    count = {status: sum(record["status"] == status for record in run) for status in STATUS}
    parts = [f'<div class="tile passed"><b>{score(run)}</b>{MARKS["passed"]} checks passed</div>']
    words = {"failed": "failed", "error": "stopped with an error", "measured": "measured only", "missing": "lack an input"}
    parts += [f'<div class="tile {status}"><b>{count[status]}</b>{MARKS[status]} {word}</div>'
              for status, word in words.items() if count[status]]
    return f'<div class="tiles">{"".join(parts)}</div>'


def origin(record: dict) -> str:
    """One line on the computer, the date and the commit of a run."""
    machine = record["machine"]
    commit = (record["commit"] or "")[:9]
    code = f'commit <a href="{REPOSITORY}/commit/{record["commit"]}">{commit}</a>' if commit else "commit unknown"
    changed = " with changes of the code" if record["clean"] is False else ""
    return (f'<p class="origin">{escape(machine["cpu"])}, {machine["threads"]} threads of {machine["cores"]}, '
            f'{record["date"]}, {code}{changed}</p>')


def picture(block: dict, *, link: str = "") -> str:
    """The two versions of a figure, for the light and the dark page; ``link`` leads to their directory."""
    return (f'<picture><source media="(prefers-color-scheme: dark)" srcset="{link}{block["dark"]}">'
            f'<img src="{link}{block["light"]}" alt="{html.escape(block["title"])}" loading="lazy"></picture>')


def card(record: dict, *, link: str) -> str:
    """A check in the list: its status, question, first words and last figure."""
    figures = [picture(block, link=link) for block in record["blocks"] if block["kind"] == "figure"]
    return (f'<a class="card" href="{link}{record["check"]}.html"><div>{badge(record["status"])}'
            f'<h3>{escape(record["title"])}</h3><p>{escape(record["text"].partition(chr(10) * 2)[0])}</p></div>'
            f'{"".join(figures[-1:])}</a>')


def run_body(run: list[dict], records: list[dict], *, link: str) -> str:
    """Tiles, the list of checks, and all numbers and times of one run; ``link`` leads to its pages."""
    cards = "".join(card(record, link=link) for record in run)
    groups = []
    for title, columns, rows_of in (("Numbers", NUMBER_COLUMNS, number_rows), ("Times", TIME_COLUMNS, time_rows)):
        rows = [[f'<a href="{link}{record["check"]}.html">{record["check"]}</a>', *row]
                for record in run for row in rows_of(record, records)]
        if rows:
            groups.append(f"<h2>{title}</h2>" + table(["check", *columns], rows, words=2))
    note = ("<p>The first call also reads the tables, and compiles the routines after an installation. "
            "The spread is the longest repeated call minus the shortest. Times are compared on the same computer only.</p>") if any(record["times"] for record in run) else ""
    return f'{origin(run[0])}{tiles(run)}<div class="cards">{cards}</div>{"".join(groups)}{note}'


def front_page(runs: dict[str, list[dict]], records: list[dict], *, private: bool) -> str:
    """The newest run and the list of all."""
    lead = ('<p class="lead">What does LightHit compute, how exactly and how fast? Every check is one short file with one '
            'question. After each new version all of them run again, and the answers are here with their pictures, '
            'events in 3D and code. The water and the optical modules (OMs) are those of Baikal-GVD and come with the package, so you can repeat everything.</p>')
    if not runs:
        return page("LightHit reports", f"<h1>LightHit reports</h1>{lead}<p>No results yet.</p>", depth=0, private=private)
    newest = next(iter(runs))
    rows = [[f'<a href="{folder}/index.html">{run[0]["version"]}</a>', escape(run[0]["machine"]["cpu"]), run[0]["date"][:10],
             score(run)] for folder, run in runs.items()]
    body = (f'<h1>LightHit reports</h1>{lead}<h2>Version {runs[newest][0]["version"]}</h2>'
            f'{run_body(runs[newest], records, link=newest + "/")}<h2>All versions</h2>'
            f'{table(["version", "computer", "date", "checks passed"], rows, words=2)}'
            f'<p class="more"><a class="button" href="add-your-test.html">Add your test</a></p>')
    return page("LightHit reports", body, depth=0, private=private)


def run_page(run: list[dict], records: list[dict], *, private: bool) -> str:
    """One version on one computer."""
    title = f'LightHit {run[0]["version"]}'
    return page(title, f"<h1>{title}</h1>{run_body(run, records, link='')}", depth=2, private=private)


def block_html(block: dict, record: dict, folder: Path) -> str:
    """A table, a picture or a 3D page of a check."""
    title = f'<h2>{escape(block["title"])}</h2>'
    if block["kind"] == "table":
        return title + table(block["columns"], [[show(cell) for cell in row] for row in block["rows"]])
    if block["kind"] == "figure":
        return f'{title}<figure>{picture(block)}<figcaption>{escape(block["caption"])}</figcaption></figure>'
    path = folder / block["page"]
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record["files"][block["page"]]:
        return f"{title}<p>The 3D page is kept for the newest version only. The command below writes it again.</p>"
    return (f'{title}<iframe src="{block["page"]}?embed=1" title="{html.escape(block["title"])} in 3D" loading="lazy" '
            f'allowfullscreen></iframe><p><a class="button" href="{block["page"]}" target="_blank" rel="noopener">'
            'Open the full 3D page</a></p>')


def coloured(source: str) -> str:
    """Python code with marked comments, strings and keywords."""
    lines = source.splitlines(keepends=True)
    parts, line, column = [], 1, 0

    def text_until(end_line: int, end_column: int) -> str:
        """The code from the current place to the given one."""
        if line == end_line:
            return lines[line - 1][column:end_column]
        return lines[line - 1][column:] + "".join(lines[line:end_line - 1]) + lines[end_line - 1][:end_column]

    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        kind = {tokenize.COMMENT: "comment", tokenize.STRING: "string"}.get(token.type)
        if token.type == tokenize.NAME and keyword.iskeyword(token.string):
            kind = "keyword"
        if kind:
            parts.append(html.escape(text_until(*token.start)))
            parts.append(f'<span class="{kind}">{html.escape(token.string)}</span>')
            line, column = token.end
    parts.append(html.escape(lines[line - 1][column:] + "".join(lines[line:])))
    return f'<pre class="code">{"".join(parts)}</pre>'


def check_page(record: dict, records: list[dict], folder: Path, *, private: bool) -> str:
    """The question, the answer, and how to repeat it."""
    paragraphs = "".join(f"<p>{escape(text)}</p>" for text in record["text"].split("\n\n") if text)
    message = f'<pre class="message">{html.escape(record["message"])}</pre>' if record["message"] else ""
    parts = [f'<p class="crumb"><a href="index.html">LightHit {record["version"]}</a></p>'
             f'<h1>{escape(record["title"])}</h1><p>{badge(record["status"])} {STATUS[record["status"]]}</p>'
             f"{paragraphs}{message}"]
    if record["numbers"]:
        parts.append("<h2>Numbers</h2>" + table(NUMBER_COLUMNS, number_rows(record, records)))
    if record["times"]:
        parts.append("<h2>Times</h2>" + table(TIME_COLUMNS, time_rows(record, records)))
    parts += [block_html(block, record, folder) for block in record["blocks"]]
    parts.append(f'<h2>Repeat it</h2><pre class="code">python reports/run.py run {record["check"]}\n'
                 f'python reports/run.py open</pre>{origin(record)}')
    if record["inputs"]:
        rows = [[escape(name), f"<code>{digest[:16]}</code>"] for name, digest in record["inputs"].items()]
        parts.append("<details><summary>Inputs and their SHA-256</summary>" + table(["file", "first 16 digits"], rows) + "</details>")
    parts.append(f'<h2>The code of this check</h2><p><code>reports/checks/{record["check"]}.py</code></p>{coloured(record["source"])}')
    return page(record["title"], "".join(parts), depth=2, private=private)


def add_page(*, private: bool) -> str:
    """The five steps of ``add-your-test.html`` with the template of a check."""
    text = (REPORTS / "add-your-test.html").read_text(encoding="utf-8")
    template = coloured((REPORTS / "template.py").read_text(encoding="utf-8"))
    return page("Add your test", text.replace("<!-- template -->", template), depth=0, private=private)


def build(data: Path, output: Path, *, private: bool = False) -> Path:
    """Write all pages of the records under ``data`` into ``output``; returns the front page."""
    # 1. Records and runs, the newest first.
    records = [record for record in load_records(data) if record["schema"] == SCHEMA and (private or not record["private"])]
    runs = {}
    for record in records:
        runs.setdefault(record["folder"], []).append(record)
    # 2. The output is written anew.
    if output.exists() and not (output / "style.css").is_file():
        raise SystemExit(f"{output} exists and is not a site of reports")
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)
    shutil.copy2(REPORTS / "style.css", output / "style.css")
    for folder, run in runs.items():
        for record in run:
            target = output / folder / f'{record["check"]}.html'
            for name in record["files"]:
                if (data / folder / name).is_file():
                    (output / folder / name).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(data / folder / name, output / folder / name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(check_page(record, records, data / folder, private=private), encoding="utf-8")
        (output / folder / "index.html").write_text(run_page(run, records, private=private), encoding="utf-8")
    (output / "add-your-test.html").write_text(add_page(private=private), encoding="utf-8")
    home = output / "index.html"
    home.write_text(front_page(runs, records, private=private), encoding="utf-8")
    return home
