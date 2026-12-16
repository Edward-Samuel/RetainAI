# RetainAI

A local support and retention prototype based on the December 2026 BRD. Live cases are synthetic. The IBM public dataset is reserved for offline experiments. Approvals only record a decision. The app cannot send messages, apply discounts, or change accounts.

## Run locally

From the project root with Python 3.12, use the existing environment if available or create one.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
```

Open [the workspace](http://127.0.0.1:8000) or [API docs](http://127.0.0.1:8000/docs). Docker users can run `docker compose up --build` instead. SQLite persists in `retain.db` or the Compose state volume. Set `RETAIN_DB` to a fresh file to start a separate demo.

### Guest demo

With all three role keys configured, visitors can choose **Explore live demo** or **Sign in**. The guest workspace starts with five fictional cases. Create a case, mark identity verified and analyze a synthetic cancellation message to see the risk factors and response draft. Refreshing or exiting resets the tab.

The public `GET /guest` response includes the bundled sample customers and offline evaluation reports. Keep those files free of private data. `POST /guest/analyze` processes a message using embedded retrieval and local templates. It never saves the case, calls the configured LLM or exports a trace. Shared workspace routes still require a role key. The no-key local role switcher is for loopback use only.

### Review a case

1. Start as Agent. Case #1048 has a pending discount. Expand the ranking and evidence, inspect risk factors, then open the trace.
2. Switch to Supervisor and approve or reject the offer. Rejection routes it to escalation. Record feedback and leave the eventual outcome unknown until separately established.
3. Switch to Admin. Open Customers and import [the sample CSV](data/import.csv). Duplicate IDs or invalid rows roll back the entire batch. Restrict access to supervisors and admins to exclude the agent.
4. Create a case for TEL-1301 using “My bill increased and I want to cancel.” Mark identity verified and analyze. Try an unverified request or an unrelated question to see escalation.
5. Analytics separates recorded demo events from simulated rewards.

The default role switcher is for a trusted single-user loopback demo only. API clients use bearer keys `demo-agent`, `demo-supervisor` or `demo-admin`. POST /cases needs a unique Idempotency-Key of 8–100 characters. Analysis creates a single recommendation per case. Agents can revise approved opening and closing phrases before review. Approval compares decision IDs and pending status inside a write transaction. Open a new case to reassess.

### Configuration

For role-key sign-in, set all three distinct keys from [.env.example](.env.example). Compose reads .env. For a native launch export variables into the process environment. Do not commit credentials. Each key represents one shared role. All agents share one customer scope. This prototype lacks individual accounts, managed key rotation, TLS termination and retention automation. Keep it local and enter synthetic text only. Case messages are stored in plaintext.

Local traces are always available. To enable optional Langfuse ingestion, configure the instance base URL, public and secret keys and the full project URL ending in /project/PROJECT_ID before initial startup. This includes the seeded analysis. The exporter sends allowlisted metadata, timings and scores. It excludes messages, customer IDs and keys. View trace shows the local record, export status and a project link after successful ingestion. Remote errors leave the local decision available. The adapter has mock coverage only.

## Reproduce and evaluate

```bash
.venv/bin/python -m pytest -q
OPENBLAS_NUM_THREADS=1 .venv/bin/python train.py
.venv/bin/python benchmark.py
```

Training regenerates [model weights](data/model.json), [the comparison](evals/report.json) and [compressed interaction logs](evals/interactions.jsonl.gz). Run it separately from the server and restart to load reviewed weights. There is no online exploration. Historical decisions retain their original version. The report hash covers generated churn features and labels. The model version hashes learned parameters. The feature schema is defined in [schemas.py](apps/api/schemas.py) and [models.py](src/ml/models.py).

* Churn uses 6,000 synthetic subscriptions, seed 42, a fixed random generation order and a 4,800/1,200 train/test split. The interaction model adds monthly spend × contract to logistic regression. This matches the synthetic generator and favors that model. Test average precision was 0.720 vs 0.699 for plain logistic regression and 0.314 prevalence. Recall and F1 use 0.5. Risk bands use 0.35 and 0.65. Exact interventional SHAP values use the empirical training background in log odds. They describe associations.
* The contextual bandit trains with 18% random exploration over eligible actions on 25,000 simulated interactions, seed 12. The [simulator](src/rl/bandit.py) specifies reward and outcome probabilities. The report arrays hold net reward, retained fraction, offer cost and escalation fraction in that order. Each ci95 is a two-sided Student t interval half-width across ten evaluation seeds 100–109 with 2,000 interactions each, conditional on one trained policy. Policies share evaluation draws. Mean paired reward lift over rules was 0.0424 ± 0.0033. Reducing the assumed offer effect to 30% yielded 0.0019 ± 0.0022, consistent with zero. These simulations cannot establish real-world uplift.
* [Benchmark results](evals/benchmark.json) cover [50 regression prompts](evals/requests.json) and [50 distinct held-out prompts](evals/holdout.json). A separate [30-message set](evals/sentiment.json) tests sentiment. The first 50 graph and risk timings exclude storage, network transport and human review. Source recall was 84/90, with abstention on 10/10 unrelated requests. Intent and sentiment macro-F1 were 0.857 and 0.870. These small authored tests share vocabulary with the classifiers. To independently assess the BRD grounding gate, annotate a copy of [the 100 review rows](evals/review.jsonl) with boolean supported labels. Check claims against the cited sources, treating warranted referrals separately in review. Run `python -m experiments.grounding path/to/annotated.jsonl` before changing the underlying benchmark.

## Service-backed mode

The default uses SQLite, embedded Qdrant, LangGraph, a template drafter and local traces. The service overlay starts PostgreSQL, a Qdrant server and MLflow. The overlay uses separate data volumes. It does not migrate an existing SQLite database.

```bash
export POSTGRES_PASSWORD="$(openssl rand -hex 24)"
docker compose -f compose.yaml -f compose.services.yaml up --build
```

Keep the same password when reconnecting to that volume. For repeat launches store it in your private .env before first startup. Both published ports are bound to loopback. The API runs a single writer transaction per change. This prioritizes simple atomic approvals over throughput. The PostgreSQL approval graph stores only decision identifiers and the restriction flag before interrupting, then validates the role and decision on resume. SQLite reconstructs the interrupt from the persisted decision after a restart. Neither path reruns inference on approval.

Use **Offer policy** as Admin to propose tighter caps or disable plan comparisons and discounts. Supervisor can accept or reject the proposal. Approvals against a superseded policy are blocked. Historical recommendations keep their policy revision. Authored evidence lives in [the policy catalog](src/rag/policies.py). Qdrant searches sparse keyword features represented as dense binary vectors with cosine similarity. Retrieved text must match the trusted version. Synonyms outside the vocabulary and complex negations can be missed.

### Optional generation and integrations

- Define LLM_BASE_URL including /v1 and LLM_MODEL for a chat completions endpoint. LLM_REVIEW_MODEL handles restricted offers or multi-source requests. LLM_API_KEY is optional for local servers. The model receives approved text, topic, sentiment and citations without customer records or verbatim requests. It composes the draft using approved phrases. Modified offers, changed citations or invalid output revert to the deterministic draft. Timeouts retry once. Set token prices in .env for cost estimates. Zero defaults mean pricing is unspecified. The app does not provision model weights, provider accounts or Langfuse.
- Run `python -m apps.crm_mcp` as an MCP stdio process from this directory with RETAIN_API and RETAIN_MCP_KEY set for the local API. It exposes customer_profile and case_status through authenticated GET calls. The default key is the demo agent. No model has direct write access.
- Run `python -m experiments.feedback` against a configured demo database to export closed, approved decisions without messages or identifiers. The export distinguishes feedback from retention. A propensity of one describes deterministic serving and provides no support for counterfactual evaluation of other actions.

## Research runs

Use the core Python environment for the following commands.

```bash
python -m src.ml.ibm
python -m experiments.segments
python -m experiments.allocation
python -m src.rl.dqn
```

The [IBM Telco dataset](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) is stored unchanged in data/ibm.csv. The loader verifies its SHA-256. The 7,043 records are stratified into 4,225 training, 1,409 validation and 1,409 test rows. The feature allowlist excludes IDs, sensitive demographics and the outcome. Preprocessing fits only on training rows. Validation fits a sigmoid calibration and selects a threshold with false negatives weighted three times as heavily as false positives. See [model metrics and contract breakdown](evals/ibm.json) and [calibration plot](evals/calibration.svg).

| Offline model | Test average precision |
| --- | ---: |
| Constant prevalence | 0.2654 |
| Logistic regression | 0.6464 |
| Random forest | 0.6459 |
| Gradient boosted regression trees | 0.6559 |

These are NumPy implementations. The IBM feature set includes service details missing from the synthetic API schema, so the models remain offline. [K-means diagnostics](evals/segments.json) compare two seeds and sampled silhouette scores. [Allocation diagnostics](evals/allocation.json) replay the final bandit on training contexts grouped by tenure and spend. They are descriptive, with no independent fairness guarantee.

[Three-turn DQN results](evals/dqn.json) cover 6,500 training episodes and 10 evaluation seeds with 500 episodes each. Exploration and target selection both mask ineligible actions. A single discount exhausts the episode budget. The NumPy network uses experience replay and a target network. Reward averaged 0.766 for DQN, 0.727 for rules and 0.624 for random. This is a separate simulator from the one-step bandit. Neither experiment measures real retention.

### Optional research dependencies

Use a separate Python 3.12 environment to avoid changing the runtime dependency set.

```bash
python3.12 -m venv .research
.research/bin/pip install -r requirements-research.txt
.research/bin/python -m experiments.xgb
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
for bundle in demo ibm dqn xgb; do
  .research/bin/python -m experiments.register "$bundle"
done
```

The optional XGBoost job uses 15 Optuna trials and four stratified training folds. The research environment also includes the Gymnasium adapter in experiments/gym_env.py. The registry tracks raw artifact bundles, metrics, versions and limitations. After manual review, `python -m experiments.register demo --approve-version N` sets the champion alias and preserves the prior champion as rollback. Registry aliases do not replace live model files. For compact transformer comparison, install requirements-transformer.txt in another isolated environment and run `python -m experiments.transformer`. This downloads MiniLM and evaluates frozen embedding centroids.

## Verification boundaries

The core suite covers API authorization, atomic imports, idempotency, escalation, checkpoint resume, stale approvals, role restrictions, MCP reads, masking, trace privacy, Qdrant and mocked model responses. The [CI workflow](.github/workflows/test.yml) includes a Docker service stack, Chromium smoke test and optional XGBoost and registry jobs. The browser script writes demo records and requires a fresh disposable stack.

The build sandbox allowed in-process API and simulated DOM tests and standalone PostgreSQL SQL validation. Docker access, server sockets and Chromium were blocked. Remote Qdrant, PostgreSQL checkpoint persistence, live Langfuse, live LLM calls, Gymnasium, MLflow, Optuna/XGBoost and MiniLM have not been verified there. No independent human grounding score is claimed. This prototype still needs individual authentication, TLS, retention controls and deployment review before handling real data.
