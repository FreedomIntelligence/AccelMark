PYTHON ?= python3

.PHONY: help validate audit test-py test-js leaderboard matrix check

help:
	@echo "AccelMark CPU-only developer targets:"
	@echo "  make validate     Validate runners, suites, and README platforms matrix"
	@echo "  make audit        Audit runner metadata vs results/ and 2026 readiness"
	@echo "  make test-py      Run Python unittest suites (and pytest suites if installed)"
	@echo "  make test-js      Run Node leaderboard frontend tests"
	@echo "  make leaderboard  Regenerate leaderboard.js, distribution.js, and api/"
	@echo "  make matrix       Regenerate README.md platforms matrix"
	@echo "  make check        Run validate + test-py + test-js"

validate:
	$(PYTHON) runners/validate_runners.py
	$(PYTHON) runners/validate_suites.py
	$(PYTHON) tools/generate_platforms_matrix.py --check

audit:
	$(PYTHON) runners/validate_runners.py --audit-results
	$(PYTHON) tools/audit_results.py

test-py:
	$(PYTHON) -m unittest discover -s tools/tests -v
	$(PYTHON) -m unittest suites/test_resolver.py datasets/vlm_standard_v1/test_vlm_framework.py -v
	@if $(PYTHON) -c "import pytest" 2>/dev/null; then \
		$(PYTHON) -m pytest loadgen/tests serve/tests openclaw_skill/tests -q; \
	else \
		echo "Skipping pytest suites (loadgen/serve/openclaw_skill): run 'pip install -e \".[dev]\"' to enable"; \
	fi

test-js:
	node --test leaderboard/site/test/*.test.mjs

leaderboard:
	$(PYTHON) leaderboard/generate.py

matrix:
	$(PYTHON) tools/generate_platforms_matrix.py

check: validate test-py test-js
