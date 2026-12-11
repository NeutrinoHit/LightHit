# How LightHit code is written

The code of LightHit is read by physicists and students who know the physics of
light in water and want to see it in the code. Every module, function and
number has to be readable without the history of how it was written.

The models are the ntsim code of DN (2022–2023, `Propagators/RayTracers`) and
the code of A. Sheshukov in [rte](https://github.com/RTESolution/rte) and
`vegas_params`. The reference module in this repository is
`src/lighthit/shower_nodes.py`: read it before writing anything.

## Module

1. A module describes one physical concept or one step of the computation.
   Its docstring starts with *Why* (what problem the module solves, with a
   measured number when there is one), then a *Notation* table (symbol, name in
   the code, unit), then the *Method* as numbered steps with formulas in LaTeX,
   then the approximations and a reference to `docs/` or to a paper.
2. Length: as much as the concept needs. A guide is up to 300–400 lines of code
   without docstrings; more usually means several concepts. Explanations do
   not count against the length (`shower_nodes.py`: 282 lines of code, 479
   lines of docstrings).

## Function

3. One function is one step of the method. The main function of a module or a
   route reads as its table of contents: numbered comments, one call per step,
   the same numbers as in the module docstring.
4. Docstrings in numpy format:
   - first line: what the function computes, in words;
   - the formula in LaTeX, and its derivation or a reference to it when it is
     not obvious;
   - Parameters: meaning, unit, array shape (`(N, 3)`);
   - Returns: the same;
   - Notes: approximations, range of validity, where the numbers come from;
   - Example: a short call with its answer, checked by doctest.
5. Inside a function, a comment before each step. The equation being solved is
   written next to the code that solves it.

## Names

6. Names come from the formula: `beta`, `n_phase`, `n_group`, `kappa`,
   `cos_theta_c`, `t_e`. Dimensional quantities carry their unit: `_m`, `_ns`,
   `_nm`. Loop indices are `i, j, k`. Abbreviations such as `sg`, `kap`, `brk`
   are not used.

## Numbers and settings

7. No bare numbers in the code. Physical constants live in `lighthit.constants`,
   each with its source (CODATA, PDG, a paper). Settings of a method live in a
   dataclass; every field has a docstring with its meaning, unit and why it has
   this value (a reference to a measurement in `docs/`).
8. Every number in a docstring or in `docs/` comes from a source or from a
   computation that is referenced (a script in `scripts/`).

## Generality

9. A physical concept is a type: `Medium`, `Steps` (points, directions, beta,
   times, light), `Receiver`, `Axis`. Functions take and return these types.
   Intermediate results of a method are named dataclasses, never bare tuples.
   Calls with more than three arguments use keywords.
10. One formula lives in one place. A Numba kernel has its plain numpy version
    as the reference in a test. C++ code in lighthit-g4 is checked against the
    Python formula by a test on shared inputs.
11. No private imports between modules: what a neighbour needs becomes a
    public function with a docstring.

## Efficiency

12. Vectorised numpy by default, Numba in hot loops. A hot function carries its
    measured time and the command that measured it, in a comment.

## Order

13. No commented-out code, no `print`, no `_old` functions. Messages go through
    `logging`. Old code lives in the git history.
14. Every formula has a test with an analytic or limiting case (for example,
    kappa to infinity gives a sharp direction; beta n < 1 gives a closed cone).
15. Public functions have type hints.

## What comes with every module

16. **Tests**: `tests/test_<module>.py` with the analytic tests of rule 14; the
    doctest examples of rule 4 run in the test suite.
17. **Figures**: every step of the method that produces an intermediate result
    has a drawing function in `lighthit.figures.<module>` (matplotlib, returns
    the figure, takes the dataclass of that step). `scripts/figures.py`
    renders them into `docs/figures/<module>/<step>.png`. The figures are the
    material of the dashboard.
18. **Notebook**: every route has a notebook in `notebooks/` that goes through
    its steps with the figures of rule 17, from the source to the charge on an
    OM, with the formulas of each step. Notebooks run in the test suite.
19. **Diagrams**: `scripts/diagrams.py` draws the classes, the functions and
    their calls of each layer from the code into `docs/diagrams/<layer>.md`
    (Mermaid). Each route also has one hand-drawn flow diagram of the physics
    in its `docs/` page.

## Documentation

20. README and `docs/` are written as a textbook, like the README of rte:
    installation, a full example from the source to the charge on an OM, then
    one section per concept. Every function's docstring refers to its section,
    and the section refers to the function.

## Acceptance of a rewritten module

A rewritten module is accepted when

- the golden outputs recorded before the rewrite match bit for bit (or to the
  tolerance recorded for a case that is not deterministic);
- it is not slower on the golden cases;
- tests, doctests and notebooks pass;
- a second reader has checked it against rules 1–20 and found nothing.
