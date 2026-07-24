.PHONY: test smoke

test:
	python -m pytest -q

smoke:
	python scripts/run_pipeline.py --config configs/synthetic.yaml
