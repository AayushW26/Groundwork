PY ?= python
.PHONY: install demo test eval gate serve scale lint lock clean
install:
	$(PY) -m pip install -e ".[dev,demo,redis,otel]"
demo:
	groundwork demo
test:
	pytest -q
eval:
	groundwork eval
gate:
	groundwork eval --gate
serve:
	groundwork serve --port 8000
scale:
	$(PY) scripts/scale_bench.py
lint:
	$(PY) scripts/check_py311.py
lock:
	groundwork mcp-lock
clean:
	rm -rf demo_world .pytest_cache eval/report.json
