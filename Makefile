PYTHON ?= python3

.PHONY: archive
archive:
	$(PYTHON) build_submission.py
