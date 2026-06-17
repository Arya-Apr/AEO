# AEO — Agentic Edge Orchestrator for Smart Room Cooling

A research prototype for a thesis on **privacy-preserving IoT data minimisation** in smart building HVAC control.

The core idea: instead of streaming raw sensor readings to a central controller, each room runs a local *summariser agent* that compresses its state down to three categorical values (`temp_state`, `trend`, `occupancy`). A LangGraph orchestrator makes cooling decisions from those summaries alone. An RL agent (PPO) is trained on the same compressed representation, proving that an effective policy can be learned *without ever seeing raw temperatures*.

---

## Research claims demonstrated simultaneously

| # | Metric | How it is proved |
|---|--------|-----------------|
| 1 | **Model Accuracy** | Comfort error (°C) across all 4 modes |
| 2 | **Convergence Rounds** | FedAvg rounds counter in FL baseline |
| 3 | **Bandwidth Reduction** | Bytes/min/room — AEO vs raw vs FL |
| 4 | **Energy Consumption** | kWh accumulated per room per mode |
| 5 | **Age of Information** | Steps since last summary was sent (adaptive sending) |
| 6 | **Privacy Leakage Risk** | Temperature reconstruction MSE — heuristic + PyTorch attacker |
| 7 | **Orchestration Latency** | LangGraph graph execution time per step (ms) |

---

## Architecture

```
Dataset (5 real rooms)
       │
       ▼
 EpisodePlan (environment.py)
   outdoor_temps, occupancy, room_configs
       │
       ├── RAW_CENTRAL ──► RoomPolicyAgent.decide_from_raw()
       │                   (rule-based thermostat on raw sensor)
       │
       ├── AEO_SUMMARY ──► ZoneSummarizerAgent → (temp_state, trend, occ)
       │                   AEOOrchestratorGraph (LangGraph 2-node DAG)
       │                   RoomPolicyAgent.decide_from_summary()
       │
       ├── RL_SUMMARY ───► ZoneSummarizerAgent → (temp_state, trend, occ)
       │                   RLPolicyAgent (PPO, trained on same 3-value obs)
       │
       └── FL_BASELINE ──► RoomPolicyAgent.decide_from_raw()
                           FederatedCoordinator (sliding-window FedAvg)

All modes run in parallel each step → metrics, privacy eval at the end.
```

**Privacy evaluation** (runs at the end of the simulation):
- Heuristic adversary: estimates temperature from the summary stream alone
- PyTorch attacker (SummaryTraceAutoencoder): trained on the summary → temperature mapping

High reconstruction MSE = good privacy (the summary leaks little).

---

## Installation

### Prerequisites
- Python 3.12 (the project uses a `uv`-managed venv)
- Windows (paths shown use PowerShell syntax)

### Step 1 — create the virtual environment

```powershell
$env:UV_CACHE_DIR = 'D:\Arya\AEO\.uv-cache'
& 'C:\Users\Arya\.local\bin\uv.exe' python install 3.12.12
& 'C:\Users\Arya\.local\bin\uv.exe' venv .venv --python 3.12.12
& 'C:\Users\Arya\.local\bin\uv.exe' pip install --python '.venv\Scripts\python.exe' -r requirements.txt
```

Or with plain pip if `uv` is not available:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2 — verify the dataset

The `dataset/` folder should contain five CSV files:

```
dataset/
  combined_Room1.csv
  combined_Room2.csv
  combined_Room3.csv
  combined_Room4.csv
  combined_Room5.csv
```

Each file is a real office room from a Singapore building (tropical climate, 5-minute intervals). Required columns: `timestamp`, `air_temperature`, `dry_bulb_temp`, `occupant_presence`, `temp_setpoint`.

---

## Training the RL policy

The RL agent must be trained **before** the web app shows the `rl_summary` mode. Training reads the same 5 real-room CSVs and teaches a PPO policy to control cooling using only the compressed summary.

```powershell
.\.venv\Scripts\python.exe scripts/train_rl.py
```

Options:

```powershell
# Default: 150,000 timesteps, seed 42
.\.venv\Scripts\python.exe scripts/train_rl.py

# Faster demo run (less accurate)
.\.venv\Scripts\python.exe scripts/train_rl.py --timesteps 50000

# Longer run for better convergence
.\.venv\Scripts\python.exe scripts/train_rl.py --timesteps 300000 --seed 0
```

Training takes ~2–5 minutes on CPU. The final model is saved to `models/rl_cooling_policy.zip`.

**Key property**: the PPO observation space is `[temp_state_norm, trend_norm, occupancy] ∈ [0,1]³` — the raw temperature is never seen by the agent. This is the core research claim.

---

## Running the web application

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**

---

## Using the dashboard

1. **Select Data Source** — *Real Dataset* uses the 5 room CSVs; *Synthetic* generates sinusoidal tropical temperatures with Markov occupancy.
2. **Set room count** — 1–5 rooms use real data; 6–10 tile the real occupancy patterns with calibrated synthetic configs.
3. **Select primary mode** — determines which simulation is shown in the room cards. All 4 modes run simultaneously for comparison.
4. **Click Start Run** — the live dashboard polls every second.

### Modes

| Mode | Policy | Communication |
|------|--------|---------------|
| **Raw Central** | Rule-based thermostat on raw readings | Every step, full signal payload |
| **AEO Summary** | LangGraph orchestrator on 3-value summaries | Adaptive: only when summary state changes |
| **RL Summary** | Trained PPO on same 3-value summaries | Adaptive (same channel as AEO) |
| **FL Baseline** | Rule-based on raw; FedAvg feature windows | Sliding windows (every ~60 seconds) |

### Metrics table

After the run completes, the comparison table shows all 7 research metrics side-by-side. Key numbers to look for:

- **Bytes/min/room** — AEO and RL should be 60–90% lower than Raw Central
- **Comfort Error** — RL should be similar to or better than AEO rule-based
- **AoI** — AEO/RL have non-zero AoI (adaptive sending); Raw Central always 0
- **Latency** — LangGraph overhead per step in milliseconds
- **Privacy MSE** — higher is better (harder for the adversary to reconstruct temperature)

### Privacy chart

Shows actual temperature vs the two adversarial reconstruction attempts. If the curves diverge significantly, the summary is privacy-preserving.

---

## Project layout

```
app/
  models.py              — Pydantic schemas (RoomConfig, RunConfig, ModeMetrics, …)
  runtime.py             — ExperimentRun: parallel mode execution, step loop
  main.py                — FastAPI app and API routes
  sim/
    environment.py       — Cooling physics, dataset loader, EpisodePlan
  agents/
    summarizer.py        — ZoneSummarizerAgent: raw signal → (temp_state, trend, occ)
    policy.py            — RoomPolicyAgent (rule-based) + RLPolicyAgent (PPO wrapper)
    orchestrator.py      — AEOOrchestratorGraph: 2-node LangGraph DAG
    federated.py         — FederatedCoordinator: FedAvg over feature windows
    rl_env.py            — RoomCoolingEnv: Gymnasium environment for offline RL training
  eval/
    metrics.py           — ModeAccumulator: AoI, latency, comfort, energy, bandwidth
    privacy.py           — Heuristic and PyTorch reconstruction attackers
  web/
    templates/index.html — Live dashboard
scripts/
  train_rl.py            — Offline PPO training script
dataset/                 — 5 real-room CSVs (Singapore building, tropical climate)
models/                  — rl_cooling_policy.zip (created after training)
```

---

## Simulation physics

```
next_temp = temp
          + thermal_loss_rate × (T_outdoor − T_indoor) × dt   # heat exchange
          − cooler_gain_rate  × dt   (if cooler ON)            # active cooling
          + occupancy_heat_rate × dt (if occupied)             # body heat
          + N(0, 0.006)                                        # thermal noise
```

Typical values (calibrated from dataset where possible):
- `thermal_loss_rate`: 0.07–0.14 per hour
- `cooler_gain_rate`: 0.9–1.8 °C/hour
- `occupancy_heat_rate`: 0.20–0.45 °C/hour
- `cooler_power_kw`: 2.0–4.0 kW

Outdoor temperatures come directly from the dataset's `dry_bulb_temp` column (mean ~28–32°C, Singapore tropical profile).

---

## Typical results

After a 1-day simulation (1440 min, 288 steps at 5-min intervals, 5 rooms):

| Mode | Bytes/min/room | Comfort Error | AoI | Latency |
|------|---------------|--------------|-----|---------|
| Raw Central | ~21 | baseline | 0.0 | — |
| AEO Summary | ~5–8 | ±5–10% of raw | 1–4 | 1–5 ms |
| RL Summary | ~5–8 | comparable/better | 1–4 | <1 ms |
| FL Baseline | ~70–90 | baseline | 1–2 | — |

**Bandwidth reduction**: AEO achieves ~60–80% vs raw, ~85–92% vs FL baseline.
