from __future__ import annotations

import argparse

from stable_baselines3 import PPO
from versa_env import VersaStackEnv


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained Versa policy.")
    parser.add_argument("--model", default="checkpoints/versa_ppo_final.zip")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()

    env = VersaStackEnv(render_mode="human" if args.gui else None)
    model = PPO.load(args.model)
    scores = []
    for episode in range(args.episodes):
        obs, _ = env.reset(seed=episode)
        done = False
        total = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            done = terminated or truncated
        scores.append(info["placed_blocks"])
        print(
            f"Episode {episode + 1}: placed={info['placed_blocks']} "
            f"reward={total:.2f}"
        )
    print(f"Average blocks placed: {sum(scores) / len(scores):.2f}")
    env.close()


if __name__ == "__main__":
    main()
