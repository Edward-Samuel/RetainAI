"""Track evaluated artifacts as candidates. Promotion is an explicit operator action."""

import argparse
import json
import os
from pathlib import Path

BUNDLES = {
    "demo": ("data/model.json", "evals/report.json"),
    "ibm": ("data/ibm_models.json", "evals/ibm.json"),
    "dqn": ("data/dqn.npz", "evals/dqn.json"),
    "xgb": ("data/xgb.joblib", "evals/xgb.json"),
}


def numbers(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from numbers(child, (prefix + "." + key).strip("."))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from numbers(child, prefix + "." + str(i))
    elif isinstance(value, (float, int)):
        yield prefix, float(value)


def main():
    import mlflow

    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", choices=BUNDLES)
    parser.add_argument("--approve-version", type=int)
    args = parser.parse_args()
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    client = mlflow.MlflowClient()
    name = "retain-" + args.bundle
    if args.approve_version:
        record = client.get_model_version(name, str(args.approve_version))
        if not client.get_run(record.run_id).data.metrics:
            raise ValueError("Missing evaluation")
        previous = client.get_registered_model(name).aliases.get("champion")
        if previous:
            client.set_registered_model_alias(name, "rollback", previous)
        client.set_registered_model_alias(name, "champion", args.approve_version)
        client.set_model_version_tag(
            name, str(args.approve_version), "approval", "approved"
        )
        return
    mlflow.set_experiment("retain-offline")
    weights, report = BUNDLES[args.bundle]
    meta = json.loads(Path(report).read_text())
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(
            {
                k: meta[k]
                for k in ["version", "sha256", "seed", "training_episodes"]
                if k in meta
            }
        )
        mlflow.log_metrics(dict(numbers(meta)))
        for path in [weights, report, "README.md"]:
            mlflow.log_artifact(path, "bundle")
        if not any(m.name == name for m in client.search_registered_models()):
            client.create_registered_model(name)
        version = client.create_model_version(
            name,
            mlflow.get_artifact_uri("bundle"),
            run.info.run_id,
            tags={"approval": "candidate", "format": "raw-artifacts"},
        )
        print(name, version.version)


if __name__ == "__main__":
    main()
