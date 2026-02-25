# ResearchMind — Makefile

.PHONY: setup run-backend run-frontend test docker-up docker-down lint clean

# ── Setup ──────────────────────────────────────
setup:
    cd backend && pip install -r requirements.txt
    cd frontend && pip install -r requirements.txt
    cd backend && cp -n .env.example .env 2>/dev/null || true
    @echo "✅ Setup complete. Edit backend/.env with your API keys."

# ── Run ────────────────────────────────────────
run-backend:
    cd backend && uvicorn main:app --host 0.0.0.0 --port 8000 --reload

run-frontend:
    cd frontend && streamlit run app.py --server.port 8501

# ── Test ───────────────────────────────────────
test:
    cd backend && pytest tests/ -v --tb=short

test-coverage:
    cd backend && pytest tests/ -v --cov=researchmind --cov-report=html

# ── Docker ─────────────────────────────────────
docker-up:
    docker-compose up --build -d
    @echo "Frontend: http://localhost:8501"
    @echo "Backend:  http://localhost:8000"
    @echo "API Docs: http://localhost:8000/docs"

docker-down:
    docker-compose down -v

# ── Utility ────────────────────────────────────
lint:
    cd backend && ruff check researchmind/ --fix
    cd backend && ruff format researchmind/

clean:
    find . -type d -name __pycache__ -exec rm -rf {} +
    find . -type d -name .pytest_cache -exec rm -rf {} +
    rm -rf backend/papers/*.pdf backend/extracted_images/