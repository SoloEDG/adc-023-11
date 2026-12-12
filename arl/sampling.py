"""One actor pins a policy for each fragment; episode memory survives cuts."""
import random
from .environment import Process
from .fragments import Fragment, Transition

class Actor:
    def __init__(self, actor, seed=23, horizon=13, termination_prob=0.035):
        self.actor = actor
        self.env = Process(seed + actor, horizon=horizon,
                            termination_prob=termination_prob)
        self.rng = random.Random(seed + 1000 + actor)
        self.observation = self.env.reset()
        self.hidden = 0.0
        self.episode = 0
        self.position = 0

    def sample(self, policy, length=8):
        if length < 1:
            raise ValueError('positive length required')
        start, initial, episode = self.position, self.hidden, self.episode
        rows = []
        for _ in range(length):
            h, p, _ = policy.forward(self.observation, self.hidden)
            action = int(self.rng.random() < p)
            _, logp, _ = policy.logp(self.observation, self.hidden, action)
            nxt, reward, terminal, truncated = self.env.step(action)
            # Auto-reset supplies the next actor input. The boundary row follows
            # the current collector convention, including its known limitation.
            delivered = self.env.reset() if terminal or truncated else nxt
            rows.append(Transition(self.observation, action, reward, delivered, terminal, truncated, logp))
            self.position += 1
            self.observation, self.hidden = delivered, h
            if terminal or truncated:
                self.episode += 1
                self.position, self.hidden = 0, 0.0
                break
        return Fragment(self.actor, episode, start, policy.version, initial, tuple(rows))
