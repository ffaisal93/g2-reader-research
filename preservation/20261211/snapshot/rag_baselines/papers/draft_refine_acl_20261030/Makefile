PYTHON ?= python3
PLOT_PYTHON ?= /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
TECTONIC ?= /lustre/orion/lrn088/scratch/faisalf/tools/tectonic-0.17.0/tectonic
SCRATCH_CACHE ?= /lustre/orion/lrn088/scratch/faisalf/cache

.PHONY: pdf tables figures schematics compact-schematics experiment-schematics zip
pdf:
	mkdir -p build $(SCRATCH_CACHE)/tectonic
	XDG_CACHE_HOME=$(SCRATCH_CACHE) TECTONIC_CACHE_DIR=$(SCRATCH_CACHE)/tectonic $(TECTONIC) --keep-logs --outdir build main.tex
	cp build/main.pdf main.pdf
	cp build/main.pdf main_latest.pdf

tables:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) scripts/export_results.py
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) scripts/export_study_evidence.py
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) scripts/export_main_comparison.py
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) scripts/export_transition_results.py

figures: schematics
	PYTHONDONTWRITEBYTECODE=1 $(PLOT_PYTHON) scripts/plot_current_results.py

schematics:
	PYTHONDONTWRITEBYTECODE=1 $(PLOT_PYTHON) scripts/draw_method_diagrams.py
	PYTHONDONTWRITEBYTECODE=1 $(PLOT_PYTHON) scripts/draw_compact_method_diagrams.py
	PYTHONDONTWRITEBYTECODE=1 $(PLOT_PYTHON) scripts/draw_experiment_diagrams.py

experiment-schematics:
	PYTHONDONTWRITEBYTECODE=1 $(PLOT_PYTHON) scripts/draw_experiment_diagrams.py

compact-schematics:
	PYTHONDONTWRITEBYTECODE=1 $(PLOT_PYTHON) scripts/draw_compact_method_diagrams.py

zip:
	$(PYTHON) scripts/package_overleaf.py
