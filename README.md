# AI-Generated Video Forgery Detection Using Machine Learning

> **Important model limitation:** The repository does not include trained model weights. The default `heuristic` predictor is an integration-test placeholder based on image sharpness; it is **not a reliable deepfake detector**. A genuine CNN prediction requires training the ResNet18 model on a suitable labelled dataset and configuring `FORGERY_PREDICTOR=torch` with its model path. Do not present placeholder outputs as validated detection results.

Machine-learning-based system using a CNN (ResNet18) that analyses video frames and classifies a video as `REAL` or `AI_GENERATED_FORGED`.

```
React UI  ->  FastAPI (upload -> analyze -> poll)  ->  frame sampling -> preprocessing -> ResNet18 -> aggregation
```

## Quick start on Windows (VS Code)
1. Install Python 3.11 or 3.12 and Node.js 20.19+ (or 22.12+).
2. Extract the ZIP and open the project folder in VS Code.
3. Double-click `setup_windows.bat` once.
4. Start the backend with `run_backend.bat` and keep that terminal open. API docs: http://127.0.0.1:8000/docs
5. In another terminal, run `run_frontend.bat`. Open the Vite URL shown (normally http://localhost:5173).
6. Run `run_tests.bat` to execute the backend tests and lint check.

The frontend uses `http://localhost:8000/api/v1` by default. The default predictor is demo-only until trained model weights are supplied.

## Quick start (backend, macOS/Linux)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env
python -m uvicorn app.main:app --reload                # Swagger UI: http://localhost:8000/docs
pytest && ruff check .
```
Docker + PostgreSQL: put `POSTGRES_PASSWORD=...` in `.env`, then `docker compose up --build`.

## Quick start (frontend)
```bash
cd frontend && npm ci && npm run dev                   # http://localhost:5173
```
Set `VITE_API_URL` if the API is not at `http://localhost:8000/api/v1`.

## Try the API
```bash
curl -F "file=@sample.mp4" http://localhost:8000/api/v1/videos          # -> {"video_id": "..."}
curl -X POST http://localhost:8000/api/v1/videos/<id>/analyze \
     -H "Content-Type: application/json" -d '{"num_frames": 16, "detect_faces": true}'
curl http://localhost:8000/api/v1/jobs/<id>                             # poll until completed/failed
```
Full contract: `docs/api-spec.md`.

## Use the trained model
```bash
pip install -r ml/requirements.txt
python ml/train_baseline.py --data /path/to/Dataset --out ml/out     # Dataset/{real,fake}/<video>_<n>.png
```
Then in `.env` (these must match training, see `docs/model_card.md`):
```
FORGERY_PREDICTOR=torch
FORGERY_MODEL_PATH=ml/out/forgery_resnet18.pt
FORGERY_NORMALIZE_MODE=imagenet
FORGERY_DETECT_FACES=true
FORGERY_DECISION_THRESHOLD=<"threshold" from ml/out/metrics.json>
```
Check the deployed pipeline end to end on real videos:
```bash
python scripts/evaluate_pipeline.py --data /path/to/videos --out docs/result/pipeline_eval.json   # videos/{real,fake}/
```

## Baseline results
Video-level test AUC 0.998 on 57 videos, from a single split of one dataset. Treat this as a baseline, not proof of
generalization. Details and limitations: `docs/model_card.md`.

## Configuration
Every `FORGERY_*` setting, its default and whether it must match training is listed in `docs/configuration.md`.
Contributing: see `CONTRIBUTING.md`.

## Layout
- `app/` FastAPI backend (routes, services, model adapters), see `docs/architecture.md`
- `ml/` training and dataset splitting, `scripts/` frame extraction and pipeline evaluation
- `frontend/` React + Tailwind UI, `docs/design/` mockups
- `docs/` API spec, database, architecture, model card, task tracker
