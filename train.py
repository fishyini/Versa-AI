from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from versa_env import VersaStackEnv


def main():
    parser = argparse.ArgumentParser(description="Train Versa in a PyBullet sandbox.")
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--log-dir", default="runs")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    args = parser.parse_args()

    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    def make_env():
        return Monitor(VersaStackEnv(seed=args.seed))

    env = DummyVecEnv([make_env])
    callback = CheckpointCallback(
        save_freq=10_000,
        save_path=args.checkpoint_dir,
        name_prefix="versa_ppo",
    )
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log=args.log_dir,
        seed=args.seed,
    )
    model.learn(total_timesteps=args.timesteps, callback=callback)
    model.save(str(Path(args.checkpoint_dir) / "versa_ppo_final"))
    env.close()


if __name__ == "__main__":
    main()
