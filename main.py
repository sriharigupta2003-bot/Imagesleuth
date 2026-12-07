"""ImageSleuth backend: real model inference + PDF report. No placeholder results."""
import hashlib, io, os
from datetime import datetime, timezone
from functools import lru_cache

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image, ImageDraw, ImageStat

MODEL_ID = os.getenv("MODEL_ID", "umm-maybe/AI-image-detector")
AI_LABELS = {s.strip().lower() for s in os.getenv("AI_LABELS", "artificial,ai,fake,generated,ai-generated").split(",")}
MAX_BYTES = 25 * 1024 * 1024
ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")

app = FastAPI(title="ImageSleuth API")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["*"], allow_headers=["*"])


@lru_cache(maxsize=1)
def get_classifier():
    from transformers import pipeline  # imported lazily so /health works without the model
    return pipeline("image-classification", model=MODEL_ID)


async def load(file: UploadFile):
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File exceeds 25 MB")
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img.load()
    except Exception:
        raise HTTPException(400, "Not a decodable image")
    return data, img, fmt


def detect(img: Image.Image) -> dict:
    try:
        clf = get_classifier()
    except Exception as e:
        raise HTTPException(503, f"Detection model unavailable: {e}")
    preds = clf(img.convert("RGB"), top_k=None)
    hits = [p for p in preds if p["label"].lower() in AI_LABELS]
    if not hits:
        raise HTTPException(500, f"None of the model labels {[p['label'] for p in preds]} match AI_LABELS={sorted(AI_LABELS)}. Set AI_LABELS.")
    top = max(preds, key=lambda p: p["score"])
    return {"ai_probability": round(sum(p["score"] for p in hits), 4), "label": top["label"],
            "model": MODEL_ID, "all_scores": [{"label": p["label"], "score": round(p["score"], 4)} for p in preds]}


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    _, img, _ = await load(file)
    r = detect(img)
    r["observations"] = [{
        "title": "Classifier output",
        "detail": f"{r['model']} assigned {r['ai_probability']*100:.1f}% to AI-labelled classes. Model scores are not calibrated probabilities and degrade after resizing or recompression.",
        "severity": "info"}]
    return r


def hist_png(img: Image.Image) -> io.BytesIO:
    h = img.convert("RGB").histogram()
    W, H = 512, 180
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    for c, col in enumerate([(220, 50, 60), (30, 160, 80), (40, 100, 220)]):
        ch = h[c * 256:(c + 1) * 256]
        m = max(max(ch[1:255]), 1)
        pts = [(x * 2, H - 4 - min(1, v / m) * (H - 10)) for x, v in enumerate(ch)]
        d.line(pts, fill=col, width=1)
    buf = io.BytesIO(); im.save(buf, "PNG"); buf.seek(0)
    return buf


@app.post("/report")
async def report(file: UploadFile = File(...)):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage

    data, img, fmt = await load(file)
    st = getSampleStyleSheet()
    sha = hashlib.sha256(data).hexdigest()
    exif = {}
    try:
        from PIL.ExifTags import TAGS
        exif = {TAGS.get(k, k): str(v)[:80] for k, v in img.getexif().items() if TAGS.get(k) in ("Make", "Model", "Software", "DateTime")}
    except Exception:
        pass
    rgb = img.convert("RGB"); stat = ImageStat.Stat(rgb)

    try:
        r = detect(img)
        ai = [["Model", r["model"]], ["Top label", r["label"]], ["AI-class probability", f"{r['ai_probability']*100:.1f}%"]]
    except HTTPException as e:
        ai = [["AI detection", f"Not run: {e.detail}"]]

    def tbl(rows):
        t = Table(rows, colWidths=[140, 340])
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .4, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8),
                               ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return t

    out = io.BytesIO()
    doc = SimpleDocTemplate(out, pagesize=A4, title="ImageSleuth Report")
    S = [Paragraph("ImageSleuth – Forensic Report", st["Title"]),
         Paragraph(f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}", st["Normal"]), Spacer(1, 12),
         Paragraph("File", st["Heading2"]),
         tbl([["Name", file.filename], ["Format", fmt], ["Size", f"{len(data):,} bytes"], ["Dimensions", f"{img.width} x {img.height}"],
              ["SHA-256", Paragraph(sha, st["Code"])]] + [[k, v] for k, v in exif.items()]),
         Spacer(1, 10), Paragraph("Channel statistics", st["Heading2"]),
         tbl([[n, f"mean {m:.2f}, std {s:.2f}"] for n, m, s in zip("RGB", stat.mean, stat.stddev)]),
         Spacer(1, 10), Paragraph("RGB histogram", st["Heading2"]), RLImage(hist_png(img), width=360, height=127),
         Spacer(1, 10), Paragraph("AI-generated image detection", st["Heading2"]), tbl(ai), Spacer(1, 14),
         Paragraph("Indicators only. Metadata is editable and detector scores are model-dependent; do not treat this report as proof of authenticity or fabrication.", st["Italic"])]
    doc.build(S)
    return Response(out.getvalue(), media_type="application/pdf", headers={"Content-Disposition": "attachment; filename=imagesleuth-report.pdf"})
