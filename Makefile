.PHONY: all check coverage locks analyses

all: check

check: coverage locks analyses

coverage:
	python3 scripts/verify_thesis_inputs.py

locks:
	./scripts/verify_locks.sh

analyses:
	python3 analysis/strand-b3/build_transient_trajectory.py --check
