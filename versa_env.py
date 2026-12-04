"""A small PyBullet block-stacking environment for reinforcement learning.

The agent selects a target x/z location for one block at a time. Physics,
contact, and settling are simulated by PyBullet. This is a sandbox experiment,
not a real-robot controller.
"""
from __future__ import annotations

import time
from typing import Optional

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
from gymnasium import spaces


class VersaStackEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        max_blocks: int = 6,
        settle_steps: int = 150,
        seed: Optional[int] = None,
    ):
        super().__init__()
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or 'human'")
        self.render_mode = render_mode
        self.max_blocks = int(max_blocks)
        self.settle_steps = int(settle_steps)
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Box(
            low=np.array([-0.8, -0.8], dtype=np.float32),
            high=np.array([0.8, 0.8], dtype=np.float32),
            dtype=np.float32,
        )
        # [target x, target z, current stack height, last success, blocks placed]
        self.observation_space = spaces.Box(
            low=np.array([-1, -1, 0, 0, 0], dtype=np.float32),
            high=np.array([1, 1, 1, 1, 1], dtype=np.float32),
            dtype=np.float32,
        )
        self.client = None
        self.blocks = []
        self.placed = 0
        self.last_success = 0.0
        self.stack_height = 0.0
        self._connect()

    def _connect(self):
        if self.client is not None:
            return
        mode = p.GUI if self.render_mode == "human" else p.DIRECT
        self.client = p.connect(mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)

    def _obs(self):
        return np.array([
            self.target[0] / 0.8,
            self.target[1] / 0.8,
            min(self.stack_height / (self.max_blocks * 0.25), 1.0),
            self.last_success,
            self.placed / self.max_blocks,
        ], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._connect()
        p.resetSimulation(physicsClientId=self.client)
        p.setGravity(0, -9.81, 0, physicsClientId=self.client)
        p.setTimeStep(1 / 240, physicsClientId=self.client)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        p.loadURDF("plane.urdf", physicsClientId=self.client)
        p.setPhysicsEngineParameter(
            numSolverIterations=80, enableConeFriction=1, physicsClientId=self.client
        )
        self.blocks = []
        self.placed = 0
        self.last_success = 0.0
        self.stack_height = 0.0
        self.target = self.rng.uniform(-0.15, 0.15, size=2).astype(np.float32)
        self._create_block(np.array([0.0, 0.125, 0.0]), fixed=True)
        self.blocks.append(self.base_id)
        return self._obs(), {}

    def _create_block(self, pos, fixed=False):
        half = [0.25, 0.125, 0.25]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=self.client)
        vis = p.createVisualShape(
            p.GEOM_BOX, halfExtents=half, rgbaColor=[0.25, 0.55, 0.9, 1],
            physicsClientId=self.client
        )
        body = p.createMultiBody(
            baseMass=0 if fixed else 0.5,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=pos,
            physicsClientId=self.client,
        )
        p.changeDynamics(
            body, -1, lateralFriction=0.8, restitution=0.0,
            linearDamping=0.04, angularDamping=0.08, physicsClientId=self.client
        )
        if fixed:
            self.base_id = body
        return body

    def _support_contact(self, body):
        # A placement counts only if the new body has a real contact with
        # the previous top block (or the base for the first placement).
        below = self.blocks[-1]
        contacts = p.getContactPoints(
            bodyA=body, bodyB=below, physicsClientId=self.client
        )
        return len(contacts) > 0

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).clip(-0.8, 0.8)
        x, z = float(action[0]), float(action[1])
        y = 0.125 + (self.placed + 1) * 0.25
        body = self._create_block([x, y + 0.35, z])
        # Drop from above; let gravity and collisions determine the result.
        for _ in range(self.settle_steps):
            p.stepSimulation(physicsClientId=self.client)
            if self.render_mode == "human":
                time.sleep(1 / 240)

        pos, orn = p.getBasePositionAndOrientation(body, physicsClientId=self.client)
        roll, pitch, _ = p.getEulerFromQuaternion(orn)
        contact = self._support_contact(body)
        upright = abs(roll) < 0.25 and abs(pitch) < 0.25
        on_stack = contact and upright and pos[1] > 0.18
        # Check that the entire existing stack remains upright after the drop.
        stack_ok = True
        for existing in self.blocks[1:]:
            _, q = p.getBasePositionAndOrientation(existing, physicsClientId=self.client)
            r, pi, _ = p.getEulerFromQuaternion(q)
            if abs(r) > 0.35 or abs(pi) > 0.35:
                stack_ok = False
                break

        reward = -1.0
        terminated = False
        if on_stack and stack_ok:
            self.blocks.append(body)
            self.placed += 1
            self.last_success = 1.0
            self.stack_height = max(self.stack_height, float(pos[1] + 0.125))
            reward = 1.0 + 0.5 * self.placed
            terminated = self.placed >= self.max_blocks
        else:
            p.removeBody(body, physicsClientId=self.client)
            self.last_success = 0.0
            terminated = True

        self.target = self.rng.uniform(-0.15, 0.15, size=2).astype(np.float32)
        obs = self._obs()
        info = {
            "placed_blocks": self.placed,
            "supported": bool(on_stack),
            "stack_stable": bool(stack_ok),
            "block_y": float(pos[1]),
        }
        return obs, float(reward), terminated, False, info

    def render(self):
        if self.render_mode == "human":
            p.resetDebugVisualizerCamera(
                cameraDistance=2.2, cameraYaw=45, cameraPitch=-25,
                cameraTargetPosition=[0, 0.8, 0], physicsClientId=self.client
            )

    def close(self):
        if self.client is not None and p.isConnected(self.client):
            p.disconnect(self.client)
            self.client = None
