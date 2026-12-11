# DriftWatch
ML performance monitoring and data drift detection. Demo data is synthetic.

## Run locally (Windows, Python 3.12, Node 22)
Backend, in `backend`: create a venv, `pip install -r requirements.txt`, `flask --app app db upgrade`, `flask --app app run`
Frontend, in `frontend`: `npm install`, `npm run dev`
Tests, in `backend`: `python -m pytest`

## Deploy
Neon (database), Render (`render.yaml`), Vercel (root `frontend`, set `VITE_API_URL` to `https://<api>/api`).
Set `CORS_ORIGINS` on Render to the Vercel address.

## Limits
Binary 0/1 classification only. Models are trained from CSV; model-file upload is disabled for safety.
