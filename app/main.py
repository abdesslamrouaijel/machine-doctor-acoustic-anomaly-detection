from pathlib import Path
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from src.inference.predict import Predictor

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="Machine Doctor")
predictor = Predictor()

app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "app" / "templates" / "index.html").read_text(encoding="utf-8")


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".wav", ".wave", ".mp3", ".m4a", ".ogg", ".flac", ".webm")):
        return {"error": "Unsupported audio format"}
    wav_bytes = await file.read()
    if len(wav_bytes) > 25 * 1024 * 1024:
        return {"error": "Audio file exceeds 25 MB"}
    try:
        result = predictor.predict_bytes(wav_bytes)
        result["model_size_mb"] = round(predictor.model_path.stat().st_size / 1024 / 1024, 4)
        return result
    except Exception as exc:
        return {"error": f"Audio analysis failed: {exc}"}


@app.get("/api/status")
def status():
    return {
        "connected": True,
        "model": predictor.model_path.name,
        "precision": "INT8" if "int8" in predictor.model_path.name.lower() else "FP32",
        "backend": predictor.provider,
        "size_mb": round(predictor.model_path.stat().st_size / 1024 / 1024, 4),
    }
