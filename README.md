# AEO Smart Room Control

Demo-first smart room control system built with FastAPI, LangGraph, and PyTorch.

## What it includes

- 5-10 room smart-flat simulator
- AEO summary-based orchestration flow
- Raw central and FL-style comparison baselines
- Live dashboard for room state, data minimization, utility, and privacy metrics
- Heuristic and PyTorch reconstruction attackers for privacy evaluation

## Quick start

```powershell
$env:UV_CACHE_DIR='D:\Arya\AEO\.uv-cache'
& 'C:\Users\Arya\.local\bin\uv.exe' python install 3.12.12
& 'C:\Users\Arya\.local\bin\uv.exe' venv .venv --python 3.12.12
& 'C:\Users\Arya\.local\bin\uv.exe' pip install --python '.venv\Scripts\python.exe' -r requirements.txt
& '.\.venv\Scripts\python.exe' -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000`

## Project layout

- `app/sim`: room dynamics and shared episode generation
- `app/agents`: summarizer, room policy, LangGraph orchestrator, federated stub
- `app/eval`: metrics and privacy attackers
- `app/main.py`: FastAPI app and dashboard endpoints
- `tests`: unit and integration coverage
