# DS Agent — Quick Suite User Guide

Use DS Agent from Amazon Quick Suite to optimize a RAG chatbot's configuration against your own
documents and ground-truth questions. This guide covers how to talk to it, what you can control,
how to read results, and the behaviors to expect. For deploying and connecting the agent, see
`QUICK_SETUP_RUNBOOK.md`.

## What DS Agent does

DS Agent searches for the RAG configuration that maximizes answer quality on your data. It splits
your ground-truth set, builds knowledge bases, runs experiments across chunking, retrieval, and
prompt choices, uses DSPy to optimize the generator prompt, and scores every candidate with an
LLM judge. It then reports the winning configuration and its scores.

In Quick Suite the connector appears as **DS Agent Model Context Protocol**, with two tools:
`ds-agent-mcp-target___chat` and `ds-agent-mcp-target___get_status`.

## Two ways to interact

**Slash commands are deterministic.** They bypass the language model and run the pipeline logic
directly, so they always do exactly what they say. Use them for anything that must be exact:
starting a phase, setting config, reading status, metrics, or the report.

**Natural language goes to the language model.** It is convenient for describing your data or
asking what the agent can do, but it answers conversationally and is not a reliable source of
facts about a run — especially before a run has completed. For example, asked about prompts on a
fresh session, it may describe prompt templates that the pipeline does not actually use. Treat its
answers as guidance, and confirm specifics with `/report`, `/metrics`, and `/status`.

Rule of thumb: ask in natural language, act with slash commands.

## Getting started

1. Refresh the connector in Quick Suite after any redeploy. Quick Suite caches the tool
   descriptions it reads at connect time, so a newly deployed change is not visible until you
   refresh.
2. Set your data locations:
   ```
   /config data_source=s3://your-bucket/docs/ ground_truth_dataset=s3://your-bucket/qa.jsonl
   ```
3. Run `/init` to analyze and split the data.
4. Run `/optimize` to search for the best configuration, or `/run` to do initialization and
   optimization in one step.
5. Run `/report` for the final summary.

An optimization run typically takes 2 to 5 hours. Start it, then check back with `/status`.

## Commands

| Command | Aliases | What it does |
|---|---|---|
| `/config` | `/set` | View or set configuration (see the next section) |
| `/init` | `/initialize` | Phase 1: exploratory analysis and train/val/test split |
| `/materialize` | `/mat` | Phase 2: build the knowledge base and score the baseline |
| `/optimize` | `/search`, `/opt` | Phases 2 to 3: materialize, then run the full search |
| `/run` | `/full`, `/pipeline` | Initialization and optimization in one step; report after the sweep |
| `/report` | `/reporting` | Phase 4: generate the final report |
| `/status` | | Pipeline progress and whether a run is active |
| `/metrics` | `/stats` | Cost, token counts, response time, and circuit-breaker outcomes |
| `/resume <id>` | | Resume **your own** previous session by ID |
| `/help` | | Show the command list |

You can pass config inline to a phase, for example:
`/optimize max_experiments=30 dspy_copro_breadth=6 dspy_copro_depth=3`.

## One run per chat

Each Quick Suite chat thread is one isolated optimization session. To run another
optimization, **start a new chat** — that creates a new session with its own knowledge bases,
results, and cost. If you try to start a second run in a chat that already finished one, the
agent asks you to open a new chat instead. `/resume` works only for your own session; there is
no command to list or open other sessions. See `SECURITY.md` for the session isolation model.

## Session id

Every tool call carries a `session_id`. It is the key for your run's state — the S3 prefix for its
knowledge bases, data splits, and results — so continuity within a chat depends on reusing the same
value. The server trusts this value and does not derive it from your identity, so the connector is
responsible for giving each chat its own unguessable id.

The connector's system prompt is configured to handle this for you: on the first tool call of a new
chat it generates one fresh UUID v4 and reuses it, byte-for-byte, on every later call in that chat; a
new chat gets a new UUID; and it never falls back to a shared constant such as `ds-agent-session` or
`default`. You do not manage the id yourself.

To **resume** an earlier run, give the agent that run's `session_id` and ask it to `/resume` — it reuses
your id exactly. Ids must match `^[A-Za-z0-9_-]{1,128}$` (a UUID v4 satisfies this). Because the id is
caller-supplied and unenforced, run DS Agent for a single trusted operator; see `SECURITY.md`.

## What you can tune, and what the agent decides

**You set these with `/config`:**

| Key | Meaning | Range |
|---|---|---|
| `data_source` | S3 prefix of your source documents | S3 URI |
| `ground_truth_dataset` | S3 path to your question/answer JSONL | S3 URI |
| `score_target` | Composite validation score to aim for | 0 to 1 |
| `max_experiments` | How many configurations the search may try | 1 to 100 |
| `dspy_copro_breadth` | DSPy prompt candidates per round | 1 to 19 |
| `dspy_copro_depth` | DSPy optimization rounds | 1 to 19 |
| `task_description` | Short description of your use case | free text |

`dspy_copro_breadth` multiplied by `dspy_copro_depth` must be 19 or less. If you set a larger
product the agent warns you and keeps your values.

**The search decides these for you:** chunking strategy, number of retrieved passages
(`retriever_k`), search type (semantic or hybrid), generator model, and the generator prompt
(optimized with DSPy).

**Fixed in the current build:** the embedding model is Amazon Titan Text Embeddings V2
(`amazon.titan-embed-text-v2:0`). The pipeline can run other embedding models, but the current
configuration pins the search to this one, and there is no `/config` key to change it. Do not
expect to select the embedding model from Quick Suite.

## Reading results

**`/report`** gives the winning configuration, its validation and test scores, and the comparison
against the baseline.

**`/metrics`** gives operational detail you can show a customer:
- **Cost** — exact and estimated spend for the run.
- **Tokens** — input and output token counts, broken down by role.
- **Response time** — per-phase durations.
- **Circuit breaker** — whether the run stopped itself, which stage and error class tripped it,
  and recent failures.

The LLM-judge runs as a Bedrock Evaluations batch job, which returns no token counts, and
CloudWatch's Bedrock token metrics cannot be attributed to a specific evaluation job (they are
aggregated per model only). So the judge's **output tokens are reported as 0**. Those tokens are
**still billed** at standard on-demand rates ([Bedrock pricing](https://aws.amazon.com/bedrock/pricing/),
Model evaluation), so the judge token and cost figures are **input-only lower bounds — the actual
judge cost is higher**. `/metrics` states this in a `caveats` note. The non-judge roles (generation,
embeddings) are measured normally.

**Prompts.** After a run completes, the adopted DSPy-optimized prompt is recorded in full and the
report shows its exact text. The baseline run uses a built-in default system prompt; the run record
stores it only as the label `default`, so its full text is not shown in Quick Suite. If you need
the exact baseline text, read `DEFAULT_SYSTEM_PROMPT` in `agents/src/shared/kb_rag.py`.

## Things to expect

- **Before a run completes, trust artifacts over conversation.** Natural-language answers about
  prompts, configuration, or results can be generic or wrong until the run has produced data. Use
  `/report`, `/metrics`, and `/status`.
- **The adopted prompt is visible; the default prompt is not.** This is a recording limitation, not
  a failure. The optimized prompt that actually ships is always shown in the report.
- **Refresh the connector after a redeploy** so Quick Suite picks up the latest tool behavior.

## Troubleshooting

**A run shows paused with a missing-resource error.** The knowledge base for the session is gone.
Run `/materialize` or `/optimize` to rebuild it. Do not run `/init` for this: `/init` only redoes
the analysis and split, it does not rebuild the knowledge base.

**A run stopped itself (circuit breaker tripped).** Check `/metrics`. The circuit breaker stops a
run on repeated non-recoverable errors, most often an IAM permission denial or a service quota
limit. The `reason` and `tripped_error_class` fields name the cause.

**You cannot tell whether a run is active.** Use `/status`. It reports the running phase when a run
is in progress and the last completed phase otherwise.
