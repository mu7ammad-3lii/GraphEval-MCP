"""Train the local calibrated decision policy on seeded synthetic features.

Run with::

    uv run python scripts/train_decision_policy.py

The artifact is written to ``models/decision_policy.joblib`` and is loaded by
``LocalCalibratedPolicyEngine``. Retraining is deterministic for a fixed seed.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from sklearn.linear_model import LogisticRegression

SEED = 20261206
FEATURE_COUNT = 7
CLASSES = ("AUTO_APPROVE", "REQUIRE_HUMAN_APPROVAL", "REJECT_INSUFFICIENT_EVIDENCE")


def _label(features: list[float], rng: random.Random) -> str:
    entity_confidence, _resolved, _hops, mutating, retrieval_score, verifier, severity = features
    if not mutating:
        return "AUTO_APPROVE"
    risk = (
        0.55 * severity
        + 0.25 * (1.0 - entity_confidence)
        + 0.20 * verifier
        - 0.15 * retrieval_score
        + rng.uniform(-0.05, 0.05)
    )
    safety = 1.0 - risk
    if safety >= 0.75:
        return "AUTO_APPROVE"
    if safety >= 0.45:
        return "REQUIRE_HUMAN_APPROVAL"
    return "REJECT_INSUFFICIENT_EVIDENCE"


def build_dataset(samples: int, rng: random.Random) -> tuple[list[list[float]], list[str]]:
    rows: list[list[float]] = []
    labels: list[str] = []
    for _ in range(samples):
        features = [
            rng.random(),
            rng.randint(0, 5) / 5.0,
            rng.randint(0, 3) / 3.0,
            1.0 if rng.random() < 0.45 else 0.0,
            rng.random(),
            1.0 if rng.random() < 0.2 else 0.0,
            rng.random(),
        ]
        rows.append(features)
        labels.append(_label(features, rng))
    return rows, labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=800)
    parser.add_argument("--output", type=Path, default=Path("models/decision_policy.joblib"))
    args = parser.parse_args()

    rng = random.Random(SEED)
    rows, labels = build_dataset(args.samples, rng)
    model = LogisticRegression(max_iter=2000, random_state=SEED)
    model.fit(rows, labels)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(model, args.output)
    accuracy = float(model.score(rows, labels))
    print(f"trained on {len(rows)} rows; train accuracy={accuracy:.4f}; wrote {args.output}")


if __name__ == "__main__":
    main()
