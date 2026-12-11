"""Partially observed two-state stochastic process, no graphics."""
import random

class Process:
    def __init__(self, seed, horizon=13):
        self.rng = random.Random(seed)
        self.horizon = horizon
        self.clock = 0
        self.state = self.rng.choice((-1, 1))

    def observe(self):
        return self.state if self.rng.random() < 0.8 else -self.state

    def reset(self):
        self.clock = 0
        self.state = self.rng.choice((-1, 1))
        return self.observe()

    def step(self, action):
        reward = 1.0 if action == int(self.state > 0) else -0.25
        if self.rng.random() < 0.18:
            self.state *= -1
        self.clock += 1
        terminal = self.rng.random() < 0.035
        truncated = self.clock == self.horizon and not terminal
        return self.observe(), reward, terminal, truncated
