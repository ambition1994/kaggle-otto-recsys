.PHONY: eda split-dev split-full baseline-dev baseline-full

PYTHON ?= /Users/xuzhi/miniconda3/envs/otto/bin/python

eda:
	$(PYTHON) scripts/01_eda.py

split-dev:
	$(PYTHON) scripts/02_make_val_split.py --mode dev

split-full:
	$(PYTHON) scripts/02_make_val_split.py --mode full

baseline-dev:
	$(PYTHON) scripts/03_run_baseline.py --mode dev

baseline-full:
	$(PYTHON) scripts/03_run_baseline.py --mode full
