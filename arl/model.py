"""Immutable scalar recurrent Bernoulli actor and linear value head."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Policy:
    version: int = 0
    theta: tuple = (0.4, 0.55, -0.1, 0.7, 0.1, 0.6, -0.05)

    def __post_init__(self):
        if self.version < 0 or len(self.theta) != 7 or not all(math.isfinite(v) for v in self.theta):
            raise ValueError('invalid policy')
        object.__setattr__(self, 'theta', tuple(self.theta))

    def forward(self, observation, hidden):
        wx, wh, b, wp, bp, wv, bv = self.theta
        h = math.tanh(wx * observation + wh * hidden + b)
        z = wp * h + bp
        p = 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
        return h, p, wv * h + bv

    def logp(self, observation, hidden, action):
        h, p, value = self.forward(observation, hidden)
        z = self.theta[3] * h + self.theta[4]
        # Softplus form preserves log probabilities even when p rounds to 1.
        logp = -max(z, 0) - math.log1p(math.exp(-abs(z))) + action * z
        return h, logp, value
