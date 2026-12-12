"""Time the hot kernels of order 1 on the source of ``notebooks/order1.ipynb``.

The notebook cells are run without their figures; then the pencils of the
elements, the groups of the notebook OM and their lookup into 79 bins of 1 ns
are timed, the best mean of 5 repeats of 5 calls each.

Usage::

    NUMBA_NUM_THREADS=1 python scripts/time_order1.py
"""
from __future__ import annotations

import timeit
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def notebook_namespace() -> dict:
    """The variables of the notebook after its code cells, figures skipped."""
    notebook = nbformat.read(ROOT / "notebooks" / "order1.ipynb", as_version=4)
    namespace: dict = {}
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        lines = [line for line in cell.source.splitlines()
                 if not line.startswith(("%", "figures."))]
        exec("\n".join(lines), namespace)
    return namespace


def main() -> None:
    n = notebook_namespace()
    kernels, atlas, config = n["pencil_kernels"], n["atlas"], n["config"]
    groups, _ = atlas.pencil_groups(n["pencils"]._asdict(), n["receiver"], n["look"], n["acceptance"], config)

    def compress_subsegments():
        kernels.compress_subsegments(
            start=n["start"], direction=n["direction"], length=n["length"], coefficient0=n["coefficient0"],
            coefficient2=n["coefficient2"], cone_cosine=n["cone_cosine"], start_ns=n["start_ns"],
            end_ns=n["end_ns"], cell_m=n["cell_m"], face_pixels=config.pixel_face, ring_nodes=config.ring_nodes,
            a_step=n["cell_m"] / 2, origin_m=n["origin"], dims=n["dims"],
            element=n["cells"].element[n["order"]], sub=n["cells"].sub[n["order"]], capacity=1 << 12)

    def pencil_groups():
        atlas.pencil_groups(n["pencils"]._asdict(), n["receiver"], n["look"], n["acceptance"], config)

    def sum_groups():
        atlas.sum_groups(*groups[:5], n["edges"])

    for function in (compress_subsegments, pencil_groups, sum_groups):
        function()
        best = min(timeit.repeat(function, number=5, repeat=5)) / 5
        print(f"{function.__name__}: {best * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
