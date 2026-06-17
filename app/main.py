from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.models import ControllerMode, RoomTraceResponse, RunConfig, RunMetrics, RunSnapshot
from app.runtime import run_manager

app = FastAPI(title="AEO Smart Room Control — Cooling Edition")
templates = Jinja2Templates(directory="app/web/templates")


def _require_run(run_id: str):
    run = run_manager.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return run


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request) -> HTMLResponse:
    latest_run = run_manager.latest()
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "default_config": RunConfig(),
            "latest_run_id": latest_run.run_id if latest_run else "",
        },
    )


@app.post("/api/runs", response_model=RunSnapshot)
async def create_run(config: RunConfig) -> RunSnapshot:
    run = await run_manager.create_run(config)
    return run.snapshot()


@app.post("/api/runs/{run_id}/pause", response_model=RunSnapshot)
async def pause_run(run_id: str) -> RunSnapshot:
    return _require_run(run_id).pause()


@app.post("/api/runs/{run_id}/resume", response_model=RunSnapshot)
async def resume_run(run_id: str) -> RunSnapshot:
    return _require_run(run_id).resume()


@app.get("/api/runs/{run_id}/snapshot", response_model=RunSnapshot)
async def get_snapshot(run_id: str) -> RunSnapshot:
    return _require_run(run_id).snapshot()


@app.get("/api/runs/{run_id}/metrics", response_model=RunMetrics)
async def get_metrics(run_id: str) -> RunMetrics:
    return _require_run(run_id).metrics_snapshot()


@app.get("/api/runs/{run_id}/rooms/{room_id}/trace", response_model=RoomTraceResponse)
async def get_room_trace(
    run_id: str,
    room_id: str,
    mode: ControllerMode = Query(default=ControllerMode.AEO_SUMMARY),
) -> RoomTraceResponse:
    return _require_run(run_id).trace(room_id=room_id, mode=mode)
