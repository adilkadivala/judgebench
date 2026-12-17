.PHONY: install dev test fake-dev gate-fake calibrate docker
install:
	uv venv --python 3.12 .venv && uv pip install --python .venv -r requirements-dev.txt
dev:
	.venv/bin/uvicorn app.main:app --reload --port 8000
fake-dev:
	LLM_MODE=fake ADMIN_KEY=admin DEMO_KEY=demo .venv/bin/uvicorn app.main:app --reload --port 8000
test:
	.venv/bin/python -m pytest -q
gate-fake:
	LLM_MODE=fake .venv/bin/python -m app.cli gate --dataset rag_golden --variant rag-v2-haiku --baseline baselines/fake/rag.json
calibrate:
	.venv/bin/python -m app.cli calibrate --out reports/calibration.json
docker:
	docker build -t evals-platform . && docker run --rm -p 8080:8080 -e LLM_MODE=fake -e ADMIN_KEY=admin -e DEMO_KEY=demo evals-platform
