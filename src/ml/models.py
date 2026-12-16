import re

import numpy as np

FEATURES = ["Tenure", "Monthly charge", "Monthly contract", "Past complaints"]


def features(c):
    return np.array(
        [
            c["tenure"] / 36,
            c["monthly"] / 80,
            float(c["contract"] == "monthly"),
            c["complaints"] / 2,
        ]
    )


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def fit(x, y, steps=800):
    x = np.column_stack([np.ones(len(x)), x])
    w = np.zeros((x.shape[1], y.shape[1]))
    for _ in range(steps):
        w += 0.8 * (x.T @ (y - sigmoid(x @ w)) / len(x) - 0.0005 * w)
    return w


def expanded(x):
    return np.column_stack([x, x[:, 1] * x[:, 2]])


def risk(c, m):
    x = features(c)
    w = np.array(m["weights"])
    mu = np.array(m["mean"])
    effects = (x - mu) * w[1:5]
    # Split the pair interaction equally across both feature orderings.
    for i, j in [(1, 2), (2, 1)]:
        effects[i] += w[5] * (x[i] * mu[j] - m["pair"] + x[i] * x[j] - mu[i] * x[j]) / 2
    p = float(sigmoid(expanded(x[None, :])[0] @ w[1:] + w[0]))
    return dict(
        probability=p,
        band="High" if p >= 0.65 else "Medium" if p >= 0.35 else "Low",
        factors=[
            dict(label=FEATURES[i], value=round(float(effects[i]), 4))
            for i in np.argsort(-abs(effects))[:3]
        ],
    )


INTENTS = {
    "Cancellation": "cancel cancellation leave quit terminate switching disconnect unsubscribe close",
    "Billing": "bill billing charge charged charges invoice price payment increase increased expensive cost fee fees",
    "Refund": "refund reimburse reimbursement money back",
    "Service": "internet slow outage connection offline network broadband down wifi broken",
    "Retention": "discount cheaper save offer reduce plan switch savings lower",
}
SENTIMENT = {
    "Negative": "angry disappointed hate awful frustrated upset unhappy terrible ridiculous annoyed expensive unacceptable cancel broken",
    "Positive": "thanks thank happy great love good excellent pleased",
    "Neutral": "can please need what how why want check explain",
}


def words(s):
    return re.findall("[a-z]+", s.lower())


def text_fit(groups):
    vocab = sorted(set(words(" ".join(groups.values()))))
    docs = []
    targets = []
    for i, terms in enumerate(groups.values()):
        for t in terms.split():
            docs.extend([[t], terms.split()])
            targets.extend([i, i])
    x = np.array([[t in d for t in vocab] for d in docs], float)
    idf = np.log((1 + len(x)) / (1 + x.sum(0))) + 1
    x *= idf
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return dict(
        vocab=vocab,
        idf=idf.tolist(),
        labels=list(groups),
        weights=fit(x, np.eye(len(groups))[targets], 1800).tolist(),
    )


def classify(message, m):
    tokens = set(words(message))

    def predict(key, default):
        model = m[key]
        x = np.array([t in tokens for t in model["vocab"]]) * model["idf"]
        if not x.any():
            return default, 0.0
        logits = np.r_[1, x / np.linalg.norm(x)] @ model["weights"]
        probs = np.exp(logits) / np.exp(logits).sum()
        return model["labels"][probs.argmax()], round(float(probs.max()), 3)

    label, confidence = predict("intent", "Unknown")
    sentiment, _ = predict("sentiment", "Neutral")
    if tokens.intersection(INTENTS["Cancellation"].split()):
        if re.search(
            r"(?:don.t|not|never|won.t)\s+(?:want to )?(?:cancel|leave|quit|terminate|disconnect)",
            message,
            re.I,
        ):
            return dict(intent="Unknown", confidence=0.0, sentiment=sentiment)
        return dict(
            intent="Cancellation", confidence=1.0, sentiment=sentiment, route="keyword"
        )
    return dict(intent=label, confidence=confidence, sentiment=sentiment)
