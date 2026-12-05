.PHONY: install test demo dev up down chaos

install:
	pip install -e ".[dev]"

test:
	pytest -q

demo:
	atlas demo

dev:            ## gateway + mentor in one process, no Docker needed
	atlas serve all

up:
	cp -n .env.example .env 2>/dev/null || true
	docker compose up --build -d
	@echo "Mentor  http://localhost:8000"
	@echo "Gateway http://localhost:8080/docs"
	@echo "Grafana http://localhost:3000   Jaeger http://localhost:16686"

down:
	docker compose down

chaos:          ## hammer the gateway while anthropic+openai are "down" to light up Grafana
	for i in $$(seq 1 50); do \
	  curl -s -o /dev/null -H "Authorization: Bearer atlas-mentor-dev-key" -H "X-Atlas-Chaos: anthropic,openai" \
	    -H "Content-Type: application/json" -d '{"model":"smart","messages":[{"role":"user","content":"hi"}]}' \
	    http://localhost:8080/v1/chat/completions; done; echo done
