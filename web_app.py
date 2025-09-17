import asyncio
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse, JSONResponse, Response, FileResponse
from fastapi.staticfiles import StaticFiles

from main import HORIZON, ensure_pipeline_ready, forecast_hybrid, pipeline

app = FastAPI()
BASE = Path(__file__).resolve().parent
STATIC_DIR = BASE / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.on_event("startup")
async def warm_pipeline() -> None:
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, ensure_pipeline_ready)


@app.get("/", response_class=HTMLResponse)
async def home() -> HTMLResponse:
    index_path = BASE / "index.html"
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/favicon.ico")
async def favicon():
    fav = STATIC_DIR / "favicon.ico"
    if fav.exists():
        return FileResponse(str(fav))
    return Response(status_code=204)


@app.post("/forecast", response_class=JSONResponse)
async def forecast(date: str = Form(...)) -> JSONResponse:
    try:
        start_date = pd.to_datetime(date).normalize()
        rows = forecast_hybrid(start_date, HORIZON)
        return JSONResponse({
            "ok": True,
            "rows": rows,
            "meta": {
                "horizon": HORIZON,
                "trained_at": datetime.utcfromtimestamp(pipeline.last_refresh).isoformat() + "Z",
            },
        })
    except Exception as exc:  # pragma: no cover - defensive
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
