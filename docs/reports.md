# Reports

How much light, how exactly, how fast? The
[reports](https://neutrinohit.github.io/LightHit/reports/) answer with numbers for
every version of LightHit. A set of short checks computes a laser flash, an
electron, a muon and three neutrinos, compares the tables with single photons
followed one by one, and measures the time of an event. Each check has a page
with its question, numbers, pictures, the event in 3D and the code. The numbers
stand next to those of the version before.

A check is one Python file with one function, and you can add your own. In a copy
of the repository run:

```sh
python -m pip install -e '.[validation]'
python reports/run.py new my_shower     # writes reports/checks/my_shower.py
python reports/run.py run my_shower
python reports/run.py open              # shows the page
```

The new file already works, without tables: it compares the angle at which a
shower shines with the Cherenkov angle. Change its question, source and
numbers. With the tables of {doc}`use/03-tables` in `LIGHTHIT_DATA` a check gets all
the light:

```python
"""How much light does a laser flash send to the array?"""
import lighthit as lh


def check(report):
    laser = lh.IsotropicFlash.monochromatic(position_m=[20.0, 0.0, 0.0], photons=1e8, wavelength_nm=450.0)
    charge_pe = report.detector.flash_charge(laser)
    report.number("charge of the array", charge_pe.sum(), unit="pe", expected=502.0, tolerance=1.0)
```

The page [Add your test](https://neutrinohit.github.io/LightHit/reports/add-your-test.html)
lists the tools of `report` and tells how to send a test to the site.

`python reports/run.py run` repeats all checks. Those of the laser in time need a
laser table in `LIGHTHIT_LASER_DATA` ({doc}`use/04-laser`), those of the particles the
events of `scripts/viewer_gallery/events.py` in `LIGHTHIT_EVENTS`. A check without
its input says what is missing. Results with any water or OM other than the
synthetic ones stay in `reports/private/` on your computer.

## The reports of a new version

```sh
python reports/run.py run                  # on the computer with the tables
python reports/run.py pack                 # writes reports/lighthit-reports-VERSION.tar.gz
python reports/run.py add FILE             # in your working copy, on any computer
python reports/run.py open
```

Numbers and pictures go into git with `reports/data/`. The 3D pages stay in the
archive: attach it to the GitHub release, next to the book, and the site takes
them from there.
