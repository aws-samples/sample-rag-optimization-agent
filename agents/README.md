# DS Agent — Automated RAG Optimization

An automated RAG chatbot optimization system. Takes a ground truth Q&A dataset + source documents on S3, explores the data, builds a Bedrock Knowledge Base RAG chatbot, and iteratively optimizes it using agentic hyperparameter search until a validation accuracy plateau is reached.

## Architecture

Three Strands SDK agents handle reasoning; everything else is deterministic workflow code:

| Agent | Role | Type |
|-------|------|------|
| **EDA Agent** | Data exploration, split recommendation, initial config | SingleTurn |
| **Optimizing Agent** | Picks which experiments to run next | SingleTurn (loop) |
| **Results Agent** | Generates final report from experiment data | SingleTurn |
| **RAG Orchestrator** | Conversational interface, dispatches phases | Conversational |

### Pipeline Phases

```
Phase 1: Initialization     → EDA + data splitting + initial config
Phase 2: Materialization    → Build Bedrock KB + run QA + evaluate baseline
Phase 3: Optimization       → Agentic hyperparameter search (10-30 experiments)
Phase 4: Reporting          → Final report with metrics and recommendations
```

### Retrieval resilience (1 MB Aurora cap)

Bedrock Knowledge Base retrieval runs an internal **Aurora RDS Data API** query that caps any single
response at **1 MB** (the returned chunks plus their 1024-dim vectors). On a content-dense corpus, a
large `retriever_k` can push a question's response past that cap. Instead of aborting, the pipeline
adapts so your run finishes with the best breadth each question can support.

What you get:

- **Per-question breadth shrink.** When a question overflows the 1 MB cap, the pipeline retries just
  that question at a smaller `numberOfResults` (K), stepping down by 10 toward a floor of 5, and
  answers it at the largest breadth that fits. Every other question keeps the full `retriever_k` —
  only the overflowing question's K drops.
- **Every Q/A pair is kept.** No question is dropped for overflowing; each is answered at the breadth
  that fits, and the reduction (`original_number_of_results` → `reduced_to`) is recorded in that
  experiment's `retrieval_resilience`.
- **Skip only at the floor.** If a question still overflows at K=5, it is skipped, counted, and the
  run continues scoring over the answered questions. (Only if *every* question overflows at the floor
  does the phase fail distinctly, rather than reporting a misleading 0.0.)
- **Breadth only, never chunk size.** The fallback changes `numberOfResults` (how many chunks are
  retrieved), never `chunk_size` — chunk size is baked in at ingestion and cannot change mid-run.
- **Visible in results.** Reductions and skips are summarized per experiment, so the optimizer can
  see when a high-`k`/large-chunk config triggered breadth reductions and the final report surfaces
  how many questions were affected and how many were skipped.

## Setup

```bash
cd agents
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Environment

The `.env` file in the `agents/` directory is auto-loaded by `ds-chat` on startup. Required variables:

```bash
# AWS
AWS_REGION=us-east-1
AWS_PROFILE=default
DS_S3_BUCKET=your-bucket-name

# Bedrock KB Infrastructure
BEDROCK_KB_ROLE_ARN=arn:aws:iam::ACCOUNT:role/YourKBRole
BEDROCK_KB_OPENSEARCH_COLLECTION_ARN=arn:aws:aoss:REGION:ACCOUNT:collection/ID
BEDROCK_EVAL_ROLE_ARN=arn:aws:iam::ACCOUNT:role/YourEvalRole

# Optional: Bedrock Data Automation
BDA_PROJECT_ARN=arn:aws:bedrock:REGION:ACCOUNT:data-automation-project/ID
```

## Invocation

### Using Your Own Dataset

DS Agent optimizes a RAG chatbot end-to-end. To get started, provide two inputs:

| Input | Format | Description |
|-------|--------|-------------|
| Source documents | PDF, TXT, HTML, DOCX | The knowledge base your chatbot answers from |
| Ground truth Q&A | JSONL | Question-answer pairs for evaluation |

**Step 1: Upload data to S3**

Upload both your source documents and ground truth dataset to S3:

```bash
# Upload source documents (knowledge base corpus)
aws s3 sync ./my-documents/ s3://amzn-s3-demo-bucket/my-project/docs/

# Upload ground truth Q&A dataset
aws s3 cp ./ground_truth.jsonl s3://amzn-s3-demo-bucket/my-project/qa.jsonl
```

DS Agent supports any document type compatible with Amazon Bedrock Knowledge Bases (PDF, TXT, HTML, DOCX, CSV, MD).

**Step 2: Prepare a ground truth dataset**

Create a JSONL file with one Q&A pair per line. Each row must include the full metadata chain — the question, answer, supporting fact, and the source document the pair was derived from:

```jsonl
{"question": "What was total revenue in Q3 2024?", "ground_truth": "Total revenue was $12.3B in Q3 2024, a 14% increase year-over-year.", "fact": "Q3 2024 total revenue: $12.3B, +14% YoY", "source_document": "s3://amzn-s3-demo-bucket/my-project/docs/2024-Q3-earnings.pdf"}
{"question": "What is the company's return policy?", "ground_truth": "Items can be returned within 30 days of purchase with original receipt.", "fact": "Return window: 30 days with original receipt", "source_document": "s3://amzn-s3-demo-bucket/my-project/docs/customer-policies.pdf"}
```

| Field | Required | Description |
|-------|----------|-------------|
| `question` | Yes | The evaluation question |
| `ground_truth` | Yes | Expected answer grounded in source documents |
| `fact` | Yes | Atomic factual assertion extracted from the source |
| `source_document` | Yes | S3 URI or filename of the document this pair was generated from |

> **Generating pairs at scale:** the four fields above are the whole contract, so any generator that
> emits them one row per line will work. The usual approach is to chunk each source document, prompt a
> model for a question, an answer, and the single atomic fact the answer rests on, then record the
> document's URI alongside. Hand-review a sample before using the set: a wrong ground truth answer
> silently caps every score the optimization can reach, and the search will spend its whole budget
> trying to reach a ceiling that the data, not the configuration, is imposing.

Requirements:
- Minimum 30 Q&A pairs (required for stratified train/validation/test splits)
- Recommended 100+ pairs for statistically meaningful optimization results
- Each answer should be factually grounded in the source documents
- Every row must trace back to a specific source document via `source_document`

**Step 3: Configure and run**

Via Quick Suite (recommended):
```
/config data_source=s3://amzn-s3-demo-bucket/my-project/docs/ ground_truth_dataset=s3://amzn-s3-demo-bucket/my-project/qa.jsonl
/init
```

Via CLI:
```bash
ds-chat --data-source "s3://amzn-s3-demo-bucket/my-project/docs/" --ground-truth "s3://amzn-s3-demo-bucket/my-project/qa.jsonl"
```

Via Terraform (pre-configured container — useful for a team-shared default dataset):
```hcl
# user-terraform.tfvars
data_source    = "s3://amzn-s3-demo-bucket/my-project/docs/"
ground_truth   = "s3://amzn-s3-demo-bucket/my-project/qa.jsonl"
```

When `DS_DATA_SOURCE` and `DS_GROUND_TRUTH` are set in the container environment, sessions start pre-configured and users can run `/init` immediately without `/config`.

### Interactive Mode (ds-chat)

```bash
caffeinate -s ds-chat \
  --project-dir /path/to/local/project \
  --data-source "s3://amzn-s3-demo-bucket/your-docs/" \
  --ground-truth "s3://amzn-s3-demo-bucket/your-qa.jsonl" \
  --task-description "Description of your chatbot's purpose" \
  --score-target 0.90 \
  --max-experiments 30
```

Once in the REPL, use slash commands or natural language:

```
/optimize       Run full pipeline (init → materialize → optimize → report)
/init           Run Phase 1 only (EDA + splitting)
/search         Run Phase 3 only (agentic optimization)
/materialize    Run a single experiment with specific config
/report         Generate final report
/status         Show pipeline progress
/help           List all commands
/quit           Exit
```

### Running a Specific Configuration

After the pipeline has run at least Phase 1, you can test specific configs:

```
> /materialize try chunk_size 768 with HYBRID search and retriever_k 15
> run an experiment with chunking_strategy=HIERARCHICAL, chunk_size_tokens=1024
```

### Batch Mode (ds dispatcher)

```bash
caffeinate -s ds \
  --project-dir /path/to/local/project \
  --data-source "s3://amzn-s3-demo-bucket/your-docs/" \
  --ground-truth "s3://amzn-s3-demo-bucket/your-qa.jsonl" \
  --task-description "Your chatbot purpose" \
  --max-experiments 30
```

No streaming output — returns final result only.

### Resuming a Session

If you kill the process and restart with the same `--project-dir`, it resumes from `pipeline_state.json`:

```bash
ds-chat --project-dir /path/to/existing/project
```

## CLI Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--project-dir` | `.` | Local directory for all artifacts (state, reports, observations) |
| `--data-source` | — | S3 URI prefix for source documents |
| `--ground-truth` | — | S3 URI to ground truth QA JSONL file |
| `--task-description` | — | Description of chatbot purpose (string or path to .md file) |
| `--score-target` | 0.90 | Target composite score (0.0-1.0) |
| `--max-experiments` | 30 | Maximum optimization experiments before budget exhaustion |
| `--session-id` | (auto) | Resume a specific session |

For local CLI runs you supply `--session-id` directly (or let it auto-generate). In the hosted Quick
Suite path the id is caller-supplied on each tool call and the connector mints a fresh UUID v4 per chat
thread — the server trusts it and does not enforce isolation. See `../SECURITY.md` and
`../QUICK_SUITE_USER_GUIDE.md` (Session id).

## Early Stopping Method

The optimization loop uses **EMA-gated adaptive early stopping** to determine when to stop running experiments.

### Two-Phase Design

**Phase 1 — Exploration Lock (no stopping)**

The system computes an Exponential Moving Average (EMA) of validation scores but does NOT make any stopping decisions. The gate stays closed until BOTH conditions are met:
- All exploration requirements satisfied (from `config.json` `agent_priors`: 2+ distinct models, 2+ search types, 2+ chunking strategies, 2+ temperatures with spread ≥ 0.2)
- At least `DS_HARD_MIN_EXPERIMENTS` (default 8) completed

This ensures the agent has genuinely explored the hyperparameter space before any stopping logic can fire.

**Phase 2 — Active Stopping (EMA patience)**

Once the gate opens, parameters are adaptively computed from observed data:
- `min_delta` = 4% of observed score range (what counts as "meaningful improvement")
- `patience` = 1/3 of remaining budget, clamped to [3, 8]

Then: if the EMA has not improved by more than `min_delta` for `patience` consecutive experiments → stop.

### Why EMA Instead of Raw Scores

Raw scores are noisy — a single lucky experiment resets a patience counter. EMA smooths this:

```
EMA = alpha × new_score + (1 - alpha) × previous_EMA
```

With `alpha=0.3`, a single spike only moves the EMA by 30% of the difference. It takes sustained improvement to meaningfully shift the EMA, making patience decisions more reliable.

### Adaptive Calibration

Parameters self-calibrate when the gate opens (no manual tuning per dataset):

| What's Measured | How It Adapts |
|-----------------|---------------|
| Score range of first 8 experiments | Sets `min_delta` (4% of range) |
| Remaining budget after gate opens | Sets `patience` (1/3 of remaining, max 8) |

This means:
- A tight-scoring dataset (0.90-0.95) gets small `min_delta` (0.002) — detects tiny improvements
- A wide-scoring dataset (0.40-0.65) gets large `min_delta` (0.010) — ignores noise
- A 100-experiment budget gets longer patience than a 15-experiment budget

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DS_HARD_MIN_EXPERIMENTS` | 8 | Minimum experiments before gate can open |
| `DS_EMA_PATIENCE` | 5 | Initial patience (overridden by adaptive) |
| `DS_EMA_ALPHA` | 0.3 | EMA smoothing factor (0.0-1.0). Fixed, not adaptive. |
| `DS_EMA_MIN_DELTA` | 0.002 | Initial min improvement (overridden by adaptive) |
| `DS_MAX_EXPERIMENTS` | 30 | Hard budget limit (always respected) |

## Local Artifacts

All output lives in `--project-dir`:

| File | Purpose |
|------|---------|
| `pipeline_state.json` | Full pipeline state, experiment history, scores. Enables resume. |
| `eda_observations.md` | EDA findings from Phase 1. User-editable — edits steer Phases 2-3. |
| `user_instructions.md` | Per-phase steering instructions. Created when user gives feedback. |
| `optimization_report.md` | Final report with metrics table, config, and recommendations. |
| `observability.json` | Per-run token counts, cost, and degradation counters (see below). |

## Token & Cost Observability

`shared/observability.py` records per-run, per-role token counts and cost to
`sessions/{session_id}/observability.json`. Token counts are always AWS-provider-sourced
(the Bedrock Converse `usage` block, or `CountTokens` for the batch judge) — never a local
tokenizer.

Cost is computed from token counts with **litellm's bundled price map**, via
`litellm.cost_per_token(model_id, prompt_tokens, completion_tokens)`. Key points:

- The prices are litellm's **static, bundled list prices** for AWS Bedrock models — not a
  live AWS Price List / Cost Explorer lookup. The reported `cost_usd` is therefore a
  **list-price estimate, not the invoiced bill**.
- The litellm package version is stamped into the rollup (`rollup.litellm_version`) so a
  stale price set is visible.
- A model with no litellm price is **counted but left cost-less** (flagged under
  `unpriced_models`) rather than guessed.
- Costs are reported in two exactness classes kept separate: an **exact** total (RAG
  generation, agents, DSPy, the sync judge — all off provider `usage`) and the **batch
  judge lower bound** (input-only, via `CountTokens`). Embeddings are an exact document
  count, never a fabricated dollar figure.

`DS_METRICS_ENABLED=false` disables the substrate (every record/checkpoint becomes a no-op).

## Project Structure

```
agents/
├── src/
│   ├── ds_agent/                  # CLI layer
│   │   ├── ds_chat.py             # Interactive REPL entry point
│   │   ├── ds_dispatcher.py       # Batch CLI entry point
│   │   ├── context.py             # Pipeline state + local persistence
│   │   ├── agents/                # Strands SDK agent implementations
│   │   │   ├── base.py            # 3-layer hierarchy (LLMAgent → SingleTurn/Conversational)
│   │   │   ├── agent_factory.py   # Creates all agents with consistent config
│   │   │   ├── eda_agent.py       # EDA Agent (split exploration + initial build)
│   │   │   ├── optimizing_agent.py # Optimizing Agent (picks experiments)
│   │   │   ├── results_agent.py   # Results Agent (deterministic tools + LLM narrative)
│   │   │   └── orchestrator.py    # RAG Orchestrator (conversational)
│   │   ├── tools/                 # @tool closures for each agent
│   │   │   ├── orchestrator_tools.py  # Phase dispatch + run_single_experiment
│   │   │   ├── eda_tools.py       # Sampling, BDA, QA analysis, hyperparameter rec
│   │   │   ├── optimization_tools.py # Propose, retrigger, retry, stop, get_state
│   │   │   └── results_tools.py   # Summary, performance, report generation
│   │   ├── config/                # CLIParams, DSConfig adapter
│   │   └── utils/                 # Terminal, progress, status renderer
│   ├── shared/                    # Domain logic (preserved from pre-refactor)
│   │   ├── optimization_orchestrator.py  # Phase 3 agentic engine + early stopping
│   │   ├── materialization_orchestrator.py # Phase 2 KB + eval pipeline
│   │   ├── initialization_orchestrator.py  # Phase 1 splitting + EDA
│   │   ├── ingestion_workflow.py  # Bedrock KB lifecycle (create, sync, reuse, cleanup)
│   │   ├── evaluation.py          # recall_over_words + LLM-judge scoring
│   │   ├── models.py              # ExperimentConfig + SplitRecommendation (Pydantic)
│   │   └── config.py              # DSConfig (model resolution, hyperparameter space)
│   └── config.json                # Per-agent model config + `agent_priors` (hyperparameters, exploration requirements, domain priors)
├── tests/
│   ├── unit/                      # 761 unit tests
│   └── integration/               # E2E tests with real AWS
├── .env                           # Environment variables (auto-loaded by ds-chat)
├── pyproject.toml                 # Package config (ds-chat, ds entry points)
└── requirements.txt               # Python dependencies
```

## Testing

Tests use real AWS resources. No mocking.

```bash
source .venv/bin/activate

# Unit tests (no AWS needed)
python -m pytest tests/unit/ -v

# Integration tests (requires AWS credentials + .env sourced)
set -a && source .env && set +a
python -m pytest tests/integration/ -v
```
