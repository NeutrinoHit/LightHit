# Build the LightHit book:  make -C docs html
# Local paths (data bundle, Python, extra import paths) go to docs/local.mk:
#   PYTHON = /path/to/python
#   export LIGHTHIT_DATA = /path/to/data-bundle
#   export LIGHTHIT_DEMO_CACHE = /path/to/demo-cache
#   EXTRA_PYTHONPATH = /path/to/other/src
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
