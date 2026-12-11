"""Single coordinator owns an immutable monotone published policy."""
class Publisher:
    def __init__(self, policy):
        self._policy=policy

    def publish(self, policy):
        if policy.version <= self._policy.version:
            raise ValueError('non-monotone publication')
        self._policy=policy

    def snapshot(self):
        return self._policy
