.PHONY: install test lint smoke baseline malleable compare

install:
	pip install -r requirements.txt

test:
	python -m pytest -q

lint:
	ruff check malleable scripts tests

smoke:
	python scripts/train.py configs/tiny.json --mode malleable --out_dir runs/smoke

baseline:
	python scripts/train.py configs/small.json --mode standard --out_dir runs/standard

malleable:
	python scripts/train.py configs/small.json --mode malleable --out_dir runs/malleable

compare:
	python scripts/compare.py runs/standard runs/malleable --plot runs/compare.png
