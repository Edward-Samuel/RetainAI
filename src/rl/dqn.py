"""Three-turn masked DQN experiment. Never called by the recommendation API."""

import json
from pathlib import Path

import numpy as np

from src.rl.bandit import context, eligible, rule


class Simulator:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        r = self.rng
        self.customer = dict(
            tenure=int(r.integers(1, 73)),
            monthly=int(r.integers(30, 161)),
            contract=r.choice(["monthly", "annual", "monthly"]),
            complaints=int(r.integers(6)),
        )
        self.intent = r.choice(["Cancellation", "Retention", "Service", "Billing"])
        self.p = r.uniform(0.05, 0.99)
        self.satisfaction = r.uniform(0.1, 0.6)
        self.budget = 1
        self.turn = 0
        self.draws = r.random((3, 2))
        return self.state()

    def state(self):
        allowed = eligible(self.customer, self.p, self.intent)
        if not self.budget and 2 in allowed:
            allowed.remove(2)
        x = context(
            self.customer,
            self.p,
            self.intent,
            "Negative" if self.satisfaction < 0.4 else "Neutral",
        )
        return np.r_[x, self.budget, self.turn / 3, self.satisfaction], np.isin(
            np.arange(4), allowed
        )

    def step(self, a):
        if self.turn >= 3 or not self.state()[1][a]:
            raise ValueError("Masked action or closed episode")
        u, v = self.draws[self.turn]
        self.turn += 1
        response = [
            0.38 if self.intent in ["Billing", "Service"] else 0.05,
            0.28,
            0.53,
            0.32,
        ][a]
        self.budget -= int(a == 2)
        self.satisfaction = min(1.0, self.satisfaction + response - 0.08)
        self.p = np.clip(self.p * (1 - response) + 0.04, 0, 1)
        resolved = u < 0.12 + response + 0.25 * self.satisfaction
        done = resolved or self.turn == 3 or a == 3
        retained = bool(done and v >= self.p)
        reward = (
            float(retained)
            + 0.2 * resolved
            - 0.05 * (a == 2)
            - 0.1 * (self.turn > 1)
            - 0.2 * (a == 3)
        )
        state = self.state()
        if done:
            self.turn = 3
        return state, reward, done, retained


def forward(x, w):
    return np.maximum(x @ w[0], 0) @ w[1]


def masked(q, mask):
    return np.where(mask, q, -np.inf)


def update(w, target, batch):
    x, actions, reward, z, allow, done = map(np.array, zip(*batch))
    best = masked(forward(z, target), allow).max(1)
    y = reward + 0.96 * (1 - done) * best
    hidden = np.maximum(x @ w[0], 0)
    diff = np.zeros((len(batch), 4))
    ix = np.arange(len(batch)), actions
    diff[ix] = np.clip((hidden @ w[1])[ix] - y, -1, 1) / len(batch)
    w[0] -= 0.018 * x.T @ ((diff @ w[1].T) * (hidden > 0))
    w[1] -= 0.018 * hidden.T @ diff


def train(n=6500):
    env = Simulator(31)
    rng = np.random.default_rng(32)
    w = [rng.normal(0, 0.2, (13, 32)), rng.normal(0, 0.1, (32, 4))]
    replay = []
    steps = 0
    for ep in range(n):
        x, mask = env.reset()
        while True:
            if steps % 150 == 0:
                target = [a.copy() for a in w]
            a = (
                rng.choice(np.flatnonzero(mask))
                if rng.random() < max(0.05, 1 - ep / (0.7 * n))
                else masked(forward(x, w), mask).argmax()
            )
            (z, nextmask), r, done, _ = env.step(a)
            row = (x, a, r, z, nextmask, done)
            if len(replay) < 4000:
                replay.append(row)
            else:
                replay[steps % 4000] = row
            steps += 1
            if steps >= 64:
                update(
                    w, target, [replay[i] for i in rng.integers(len(replay), size=48)]
                )
            if done:
                break
            x, mask = z, nextmask
    return w


def evaluate(seed, name, w, n=500):
    env = Simulator(seed)
    rng = np.random.default_rng(seed + 1000)
    results = []
    for _ in range(n):
        x, mask = env.reset()
        total = 0
        turns = 0
        while True:
            allowed = np.flatnonzero(mask)
            if name == "random":
                a = rng.choice(allowed)
            elif name == "rules":
                a = rule(allowed)
            else:
                a = masked(forward(x, w), mask).argmax()
            (x, mask), r, done, retained = env.step(a)
            total += r
            turns += 1
            if done:
                results.append([total, retained, turns, 1 - env.budget, a == 3])
                break
    return np.mean(results, axis=0)


def experiment():
    w = train()
    report = {
        "metrics": ["reward", "retention", "turns", "offer_rate", "escalation_rate"],
        "training_episodes": 6500,
        "evaluation_seeds": [200, 209],
    }
    for name in ("dqn", "rules", "random"):
        values = np.array([evaluate(i, name, w) for i in range(200, 210)])
        report[name] = dict(
            mean=values.mean(0).tolist(),
            ci95=(2.262 * values.std(0, ddof=1) / np.sqrt(10)).tolist(),
        )
    Path("evals/dqn.json").write_text(json.dumps(report, indent=2))
    np.savez("data/dqn.npz", *w)
    print(report)


if __name__ == "__main__":
    experiment()
