"""Fragment-local targets: no look-through to subsequently received fragments."""
def construct(rows, values, bootstrap, rho, trace, gamma=0.97):
    if not 0 <= gamma <= 1 or not (len(rows)==len(values)==len(rho)==len(trace)):
        raise ValueError('invalid targets')
    targets = [0.0] * len(rows)
    advantages = [0.0] * len(rows)
    next_target = bootstrap
    for t in range(len(rows)-1, -1, -1):
        discount = 0.0 if rows[t].terminated else gamma
        next_value = values[t+1] if t+1 < len(rows) else bootstrap
        delta = rho[t] * (rows[t].reward + discount * next_value - values[t])
        targets[t] = values[t] + delta + discount * trace[t] * (next_target-next_value)
        advantages[t] = rho[t] * (rows[t].reward + discount * next_target - values[t])
        next_target = targets[t]
    return tuple(targets), tuple(advantages)
