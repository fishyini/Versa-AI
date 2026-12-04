# Versa-AI

A physics-based block-stacking learning experiment. Versa learns placement choices inside a **PyBullet simulation**; it does not control a real robot.

## What changed from Echo Lab

- Real rigid-body collisions and gravity through PyBullet.
- A Gymnasium environment with support-contact and stability checks.
- PPO training with Stable-Baselines3.
- Saved checkpoints and an evaluation script.

## Setup

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train

```bash
python train.py --timesteps 100000
```

Checkpoints are written to `checkpoints/`.

## Evaluate

```bash
python evaluate.py --model checkpoints/versa_ppo_final.zip --episodes 5
```

Add `--gui` to watch evaluation in a PyBullet window.

## Project layout

- `versa_env.py` — Gymnasium + PyBullet stacking environment.
- `train.py` — PPO training and checkpoint saving.
- `evaluate.py` — run trained policy episodes.
- `requirements.txt` — Python dependencies.

## Important notes

This is an experimental learning environment, not evidence that an agent has learned general-purpose robotics. Training results depend on the machine, seed, and hyperparameters. The reward checks actual simulated support contact and whether blocks remain upright after settling.

## License

MIT
