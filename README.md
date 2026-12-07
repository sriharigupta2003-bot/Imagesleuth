# ImageSleuth – Digital Image Forensic Analyzer

React (Vite) front end + FastAPI back end.

* **Front end** does real local analysis: file hash, JPEG/PNG container + EXIF parsing, pixel statistics, RGB histogram.
* **Back end** runs a real Hugging Face image classifier for AI-generated-image detection and builds the PDF report.
* If the back end or model is unavailable the UI shows that state. It never invents a score.

## Run (VS Code, two terminals)

### 1. Backend (Python 3.10+)
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
Check http://localhost:8000/health → `{"status":"ok", ...}`.
The first `/analyze` call downloads the model (~350 MB) from Hugging Face, so it needs internet and may take a minute.

### 2. Frontend (Node 18+)
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:5173. The sidebar shows backend status. Change the URL there if needed (default `http://localhost:8000`).

## Configuration (environment variables, backend)
| Variable | Default | Purpose |
|---|---|---|
| `MODEL_ID` | `umm-maybe/AI-image-detector` | Any HF `image-classification` model |
| `AI_LABELS` | `artificial,ai,fake,generated,ai-generated` | Labels (lowercase, comma-separated) counted as "AI". **Check your model's labels.** |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed front-end origins |

## API
* `GET /health`
* `POST /analyze` (multipart `file`) → `{ai_probability, label, model, observations[], all_scores[]}`
* `POST /report` (multipart `file`) → PDF

## Known limitations (state these in your write-up)
* Detector accuracy is that of the chosen model. Such models generalise poorly to unseen generators and to resized/recompressed images.
* No ELA, PRNU, double-JPEG or copy-move analysis.
* Frontend statistics use a copy downscaled to ≤1024 px, which biases the noise metric low.
* Metadata is editable, so its presence or absence is weak evidence.
