"""
Offline RL Training Script — AEO Cooling Policy
================================================

Trains a PPO agent that controls room cooling using ONLY the compressed
AEO summary as its observation (temp_state, trend, occupancy).

This demonstrates the core research claim: an effective control policy
can be learned from privacy-preserving summarised data, never requiring
access to raw temperature readings.

Usage:
    python scripts/train_rl.py [--timesteps N] [--seed S]

Output:
    models/rl_cooling_policy.zip  — loadable by the web application
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from app.agents.rl_env import RoomCoolingEnv

DATASET_DIR = Path(__file__).parent.parent / "dataset"
MODELS_DIR = Path(__file__).parent.parent / "models"
STEP_SECONDS = 300  # 5-minute intervals matching dataset


def load_room_data() -> list[tuple[np.ndarray, np.ndarray, float, float]]:
    """
    Load each room CSV and return (outdoor_temps, occupancy, initial_temp, target_temp).
    """
    rooms: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    for i in range(1, 6):
        path = DATASET_DIR / f"combined_Room{i}.csv"
        if not path.exists():
            print(f"  [skip] {path.name} not found")
            continue
        df = pd.read_csv(path, parse_dates=["timestamp"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp").sort_index()

        # Resample to 5-minute resolution
        rs = df.resample(f"{STEP_SECONDS}s").mean(numeric_only=True).interpolate(method="time").ffill().bfill()

        outdoor = rs["dry_bulb_temp"].values.astype(np.float32)
        occupancy = rs["occupant_presence"].values.astype(np.int8)
        initial_temp = float(rs["air_temperature"].iloc[0])
        target_temp = float(rs["temp_setpoint"].median())
        target_temp = round(np.clip(target_temp, 22.0, 28.0), 1)

        rooms.append((outdoor, occupancy, initial_temp, target_temp))
        print(f"  Room {i}: {len(outdoor)} steps | target={target_temp}°C | "
              f"occ={occupancy.mean()*100:.1f}% | outdoor_mean={outdoor.mean():.1f}°C")
    return rooms


def make_env(
    outdoor: np.ndarray,
    occupancy: np.ndarray,
    initial_temp: float,
    target_temp: float,
    seed: int = 0,
):
    """Factory for a single-room gymnasium environment (for DummyVecEnv)."""
    def _init():
        env = RoomCoolingEnv(
            outdoor_temps=outdoor,
            occupancy=occupancy,
            initial_temp=initial_temp,
            target_temp=target_temp,
            thermal_loss_rate=0.10,
            cooler_gain_rate=1.2,
            occupancy_heat_rate=0.35,
            cooler_power_kw=2.5,
            step_seconds=STEP_SECONDS,
            energy_weight=0.05,
            cycling_penalty=0.02,
        )
        return Monitor(env)
    return _init


def train(total_timesteps: int = 150_000, seed: int = 42) -> None:
    print("\n=== AEO Cooling RL Training ===")
    print(f"Timesteps: {total_timesteps:,} | Seed: {seed}")

    print("\nLoading dataset rooms...")
    rooms = load_room_data()
    if not rooms:
        print("ERROR: No dataset files found in dataset/. Cannot train.")
        sys.exit(1)

    print(f"\nCreating {len(rooms)} parallel environments...")
    env_fns = [make_env(*r, seed=seed + i) for i, r in enumerate(rooms)]
    vec_env = DummyVecEnv(env_fns)

    # Evaluation environment (room 1 only, deterministic)
    eval_env = DummyVecEnv([make_env(*rooms[0], seed=seed + 100)])

    MODELS_DIR.mkdir(exist_ok=True)
    best_model_path = str(MODELS_DIR / "rl_cooling_policy_best")
    checkpoint_path = str(MODELS_DIR / "checkpoints")

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=best_model_path,
            log_path=str(MODELS_DIR / "eval_logs"),
            eval_freq=max(1000, total_timesteps // 20),
            n_eval_episodes=3,
            deterministic=True,
            verbose=1,
        ),
        CheckpointCallback(
            save_freq=max(5000, total_timesteps // 5),
            save_path=checkpoint_path,
            name_prefix="rl_ckpt",
            verbose=0,
        ),
    ]

    print("\nInitialising PPO agent...")
    print("  Observation: [temp_state_norm, trend_norm, occupancy] — SUMMARY ONLY")
    print("  Action:      {0: cooler_off, 1: cooler_on}")
    print("  Reward:      -|temp-setpoint| - 0.05*energy - 0.02*cycling\n")

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={"net_arch": [64, 64]},
        verbose=1,
        seed=seed,
    )

    model.learn(total_timesteps=total_timesteps, callback=callbacks, progress_bar=True)

    # Save final model
    final_path = str(MODELS_DIR / "rl_cooling_policy")
    model.save(final_path)
    print(f"\n✓ Final model saved to {final_path}.zip")

    # Also copy the best model if it exists
    best_zip = Path(best_model_path + ".zip")
    if not best_zip.exists():
        best_zip = Path(best_model_path) / "best_model.zip"
    if best_zip.exists():
        import shutil
        shutil.copy(str(best_zip), final_path + ".zip")
        print(f"✓ Best model (by eval reward) used as final policy")

    print("\nEvaluating final policy...")
    _quick_eval(model, rooms[0])
    vec_env.close()
    eval_env.close()


def _quick_eval(model, room_data: tuple) -> None:
    outdoor, occupancy, initial_temp, target_temp = room_data
    env = RoomCoolingEnv(
        outdoor_temps=outdoor,
        occupancy=occupancy,
        initial_temp=initial_temp,
        target_temp=target_temp,
        step_seconds=STEP_SECONDS,
    )
    obs, _ = env.reset(seed=0)
    total_reward = 0.0
    comfort_errors: list[float] = []
    cooler_on_count = 0
    steps = 0
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        total_reward += reward
        comfort_errors.append(abs(info["temp_c"] - target_temp))
        if int(action) == 1:
            cooler_on_count += 1
        steps += 1
        done = terminated or truncated

    print(f"\nEval results (room 1, {steps} steps):")
    print(f"  Avg comfort error : {np.mean(comfort_errors):.3f} °C")
    print(f"  Cooler utilisation: {cooler_on_count / max(steps, 1) * 100:.1f}%")
    print(f"  Total reward      : {total_reward:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AEO cooling RL policy")
    parser.add_argument("--timesteps", type=int, default=150_000, help="Training timesteps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    train(total_timesteps=args.timesteps, seed=args.seed)
