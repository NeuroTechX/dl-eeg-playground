.PHONY: notebooks clean-notebooks models lint test audit-gate

# Materialise runnable .ipynb from the jupytext .py percent sources.
# Only the numbered notebooks — `_eegfm.py` is a shared helper module.
notebooks:
	jupytext --to ipynb notebooks/[0-9]*.py

models:
	python scripts/check_models.py

clean-notebooks:
	rm -f notebooks/*.ipynb

lint:
	ruff check .

audit-gate:
	python scripts/validate_leaderboard.py

test:
	pytest -v
