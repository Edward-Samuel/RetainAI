import numpy as np

ACTIONS = ["Explain options", "Compare plans", "Offer 10% discount", "Escalate"]


def eligible(c, p, intent):
    allowed = [0, 3]
    if c["contract"] == "monthly" and intent in (
        "Cancellation",
        "Billing",
        "Retention",
    ):
        allowed.append(1)
        if (
            intent in ("Cancellation", "Retention")
            and p >= 0.65
            and c["tenure"] >= 6
            and c["monthly"] <= 150
        ):
            allowed.append(2)
    return allowed


def context(c, p, intent, sentiment):
    return np.array(
        [
            1,
            p,
            c["tenure"] / 72,
            c["monthly"] / 160,
            c["complaints"] / 5,
            float(sentiment == "Negative"),
            *[
                float(intent == s)
                for s in ["Cancellation", "Retention", "Billing", "Service"]
            ],
        ]
    )


def rule(allowed):
    return next(i for i in [1, 0, 3] if i in allowed)


def simulate(seed, n, w, train=False, effect=1.0):
    rng = np.random.default_rng(seed)
    logs = []
    for _ in range(n):
        c = dict(
            tenure=int(rng.integers(1, 73)),
            monthly=int(rng.integers(30, 161)),
            complaints=int(rng.integers(6)),
            contract=rng.choice(["monthly", "monthly", "annual"]),
        )
        p = rng.uniform(0.1, 0.98)
        intent = rng.choice(["Cancellation", "Retention", "Billing", "Service"])
        x = context(c, p, intent, rng.choice(["Negative", "Neutral"]))
        allowed = eligible(c, p, intent)
        best = max(allowed, key=lambda i: w[i] @ x)
        random = int(rng.choice(allowed))
        chosen = random if train and rng.random() < 0.18 else best
        u, v = rng.random(2)

        def outcome(a):
            benefit = [
                0.28 if intent in ["Billing", "Service"] else 0.04,
                0.26 if intent != "Billing" else 0.03,
                0.67 * effect,
                0.1,
            ][a]
            retained = float(u < 1 - p + benefit * p)
            resolved = float(v < 0.47 + benefit * 0.7)
            cost = 0.1 * (a == 2)
            return [
                retained + 0.2 * resolved - 0.5 * cost - 0.2 * (a == 3),
                retained,
                cost,
                float(a == 3),
            ]

        if train:
            r = outcome(chosen)[0]
            w[chosen] += 0.035 * (r - w[chosen] @ x) * x
            logs.append(
                dict(
                    context=x.tolist(),
                    allowed=allowed,
                    action=chosen,
                    propensity=0.18 / len(allowed) + 0.82 * (chosen == best),
                    reward=r,
                )
            )
        else:
            logs.append([outcome(a) for a in [best, rule(allowed), random]])
    return logs if train else np.mean(logs, axis=0)
