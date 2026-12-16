PYTHON ?= python
RESAMPLES ?= 10
PRESET ?= small
DATASET ?= GunPoint
# Commit of https://github.com/stevcabello/PULSAR used for the comparison.
PULSAR_COMMIT ?= ca06b4c

.PHONY: install original test quick dataset accuracy scaling full analyze

install:  ## Install the pinned environment (Python 3.13 was used)
	$(PYTHON) -m pip install -r requirements.txt

original:  ## Clone the original implementation into external/PULSAR
	test -d external/PULSAR || git clone https://github.com/stevcabello/PULSAR.git external/PULSAR
	git -C external/PULSAR checkout --quiet $(PULSAR_COMMIT)

test:  ## Check that aeon's PULSARTransformer matches the original
	$(PYTHON) -m pytest -q tests

quick:  ## A few minutes: 2 datasets, 2 resamples, small scaling grid
	$(PYTHON) benchmark.py accuracy --preset quick --resamples 2 \
		--results-dir results-quick
	$(PYTHON) benchmark.py scaling --n-cases 100 --n-timepoints 100 500 \
		--results-dir results-quick
	$(PYTHON) analyze.py --results-dir results-quick --output-dir report-quick

dataset:  ## One dataset, e.g. make dataset DATASET=Coffee
	$(PYTHON) benchmark.py accuracy --datasets $(DATASET) --resamples $(RESAMPLES)

accuracy:  ## One preset (quick, small, large or ucr112), e.g. make accuracy PRESET=large
	$(PYTHON) benchmark.py accuracy --preset $(PRESET) --resamples $(RESAMPLES)

scaling:  ## Feature extraction on synthetic data of growing size
	$(PYTHON) benchmark.py scaling

full:  ## The reported run (hours); an interrupted run resumes
	$(PYTHON) benchmark.py accuracy --preset small --resamples $(RESAMPLES)
	$(PYTHON) benchmark.py accuracy --preset large --resamples $(RESAMPLES)
	$(PYTHON) benchmark.py scaling

analyze:  ## Report from the results in results/ (seconds)
	$(PYTHON) analyze.py --results-dir results --output-dir report
