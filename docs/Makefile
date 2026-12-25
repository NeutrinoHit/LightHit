# Build the LightHit book:  make -C docs html
# Local paths go to docs/local.mk:
#   PYTHON = /path/to/python
#   export LIGHTHIT_DATA = /path/to/baikal-2021   (tables of lighthit.baikal_model, docs/use/03-tables.md)
#   EXTRA_PYTHONPATH = /path/to/lighthit-g4/src
# The laser workshop runs when its table is in notebooks/laser-work/laser-450: run the
# notebook once, or link a table built with the command of its section 3.
-include local.mk

PYTHON ?= python
ROOT := $(abspath ..)
export PYTHONPATH := $(ROOT)/src$(if $(EXTRA_PYTHONPATH),:$(EXTRA_PYTHONPATH))

.PHONY: html clean
html:
	cd $(ROOT) && $(PYTHON) -m sphinx -b html -c docs -j auto . docs/_build/html

# also forgets the executed notebooks
clean:
	rm -rf _build api
