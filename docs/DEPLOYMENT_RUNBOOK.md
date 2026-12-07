# Scan2Search — Manual Deployment & Operations Runbook

*(The application is configured locally with 100% free open-source dependencies and is NOT deployed automatically.)*

## 1. Local Execution (Free / CPU-Only)
1. Copy `.env.example` to `.env` and set strong random values for `SCAN2SEARCH_SECRET_KEY` and `RAZORPAY_WEBHOOK_SECRET`.
2. Ensure Python 3.11+ dependencies are installed:
   `pip install -r requirements.txt`
3. Start the FastAPI service:
   `uvicorn app.main:app --host 0.0.0.0 --port 8000`
4. Run automated verification before exposing publicly:
   `python -m unittest discover -s tests -p "test_*.py" -v`

## 2. Manual Docker Deployment (PostgreSQL + FastAPI)
1. Set `POSTGRES_PASSWORD` and `SCAN2SEARCH_SECRET_KEY` in your host secret manager or `.env`.
2. Build and start services behind an HTTPS/TLS reverse proxy (e.g., Caddy or Nginx):
   `docker compose up --build -d`
3. Verify `/api/v1/health` returns HTTP 200.

## 3. Backup & Restore Drill Checklist
- Back up PostgreSQL (`pg_dump`) and encrypted `/app/data/uploads` volume on a scheduled encrypted target.
- Verify restoration in a staging environment periodically and confirm deleted documents are purged cleanly.
