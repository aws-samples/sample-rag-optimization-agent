# DS Agent Token Usage Log

## Phase 1: Initialization (session: oz6gg23k3uy1heshkkpyhk)
**Date**: 2026-05-27 14:35–14:45 EDT
**Duration**: ~9 min

| Model | Input Tokens | Output Tokens | Input Cost | Output Cost | Total |
|-------|-------------|---------------|------------|-------------|-------|
| Claude Sonnet 4.5 | 51,343 | 5,946 | $0.154 | $0.089 | $0.243 |
| **Total** | **51,343** | **5,946** | | | **$0.24** |

---

## Phase 2: Materialization (session: 1lg3t5cvkiijuba0nm9p1o)
**Date**: 2026-05-27 15:00–21:52 EDT
**Duration**: ~6h 52min
**Steps**: ingest_kb (pass), execute_experiment (pass), dspy_optimization (fail), compute_evaluation (pass)

| Component | Input Tokens | Output Tokens | Invocations | Cost |
|-----------|-------------|---------------|-------------|------|
| RAG execution (Sonnet 4.5) | ~38.2M | ~780K | 2,126 | ~$126 |
| Claude 3 Haiku (Bedrock Evaluations judge) | ~77.3M | ~760K | 6,308 | ~$20 |
| **Total** | **~115.5M** | **~1.54M** | **~8,434** | **~$147** |

*Source: CloudWatch metrics, account <ACCOUNT_ID>, us-east-1*

### Evaluation Results

| Metric | Training (899) | Validation (220) |
|--------|---------------|-----------------|
| Faithfulness | 0.862 | 0.850 |
| Helpfulness | 0.852 | 0.844 |
| Correctness | 0.579 | 0.603 |
| Completeness | 0.410 | 0.302 |
| **Composite** | **0.587** | **0.602** |

---

## Phase 3: Optimization (session: test-phase-c-c052f91d)
**Date**: 2026-05-28 14:45 – 2026-05-29 17:00 EDT
**Duration**: ~26.3 hours
**Experiments**: 30 (budget fully used)
**DSPy**: 2 retriggers, each ~1,940 internal LLM calls (Sonnet 4.6, 1M context)

| Component | Input Tokens | Output Tokens | Invocations | Cost |
|-----------|-------------|---------------|-------------|------|
| Sonnet 4.5 (RAG execution + Optimizing Agent) | 66.4M | 2.14M | 5,099 | $231 |
| Sonnet 4.6 (DSPy optimization, 2 retriggers) | 491.2M | 0.59M | 3,880 | $1,483 |
| Claude 3 Haiku (Bedrock Evaluations judge) | 179.9M | 2.63M | 22,229 | $48 |
| Haiku 4.5 | 5.5M | 0.19M | 450 | $5 |
| Titan Embed v2 | 8.3M | — | 35,546 | $0.17 |
| **Total** | **~751.3M** | **~5.55M** | **~67,204** | **~$1,767** |

*Source: CloudWatch metrics, account <ACCOUNT_ID>, us-east-1*

### What DSPy Does (and Why It's Expensive)

DSPy optimizes the **system prompt** used by the RAG chatbot's generator LLM. Instead of hand-crafting a prompt, DSPy algorithmically searches for the best instruction text and few-shot examples that maximize answer quality.

**How it works in this system:**
1. DSPy receives 100 training questions with their pre-retrieved document chunks and ground truth answers
2. It generates ~20 candidate prompt variants (different instructions + few-shot example selections)
3. Each candidate is evaluated against all 100 training questions using `recall_over_words` as the metric
4. The winning prompt (best recall score) replaces the current system prompt

**Why it's expensive:** Each candidate evaluation = 100 LLM calls. With 20 candidates, that's ~2,000 LLM calls per DSPy run. The optimizer model (Sonnet 4.6 at $3/MTok) processes the full context window (~126K tokens avg) on every call because it needs to see the retrieved chunks + question + ground truth to judge prompt quality.

**When it runs:** DSPy triggers at 3 strategic points (not every experiment):
1. After initial build — optimize prompt for baseline retrieval
2. After Phase I optimization converges — retrieval quality changed
3. After Phase II completes — chunking/embedding changes altered context

**Cost mitigation:** The `DS_DSPY_MODEL` env var controls which model runs DSPy. Switching from Sonnet 4.6 ($3/MTok) to Nova 2 Lite ($0.08/MTok) reduces DSPy cost from ~$500/retrigger to ~$13/retrigger. Trade-off is potentially lower prompt quality.

### DSPy Cost Breakdown

Each DSPy retrigger runs MIPROv2 optimization internally: ~20 candidate prompts evaluated against 100 training questions = ~1,940 Sonnet 4.6 calls per retrigger. Average 126K input tokens per call (full context window utilization).

### Optimization Progression (validation composite)

| Phase | Best Score | Config |
|-------|-----------|--------|
| Phase 2 baseline | 0.6017 | HIERARCHICAL, k=10, SEMANTIC |
| exp-018 | 0.7741 | FIXED_SIZE 512, k=20, HYBRID, 20% overlap |
| exp-022 | 0.7784 | FIXED_SIZE 512, k=15, HYBRID, 20% overlap |
| DSPy retrigger 2 | 0.7827 | + optimized prompt (v2) |
| exp-027 (best) | 0.7903 | FIXED_SIZE 512, k=18, HYBRID, 20% overlap |

### Final Test Evaluation (276 held-out questions)

| Metric | Score |
|--------|-------|
| Correctness | 0.861 |
| Completeness | 0.634 |
| Faithfulness | 0.905 |
| Helpfulness | 0.858 |
| **Test Composite** | **0.7669** |

### Winning Configuration

```json
{
  "generator_model": "claude-sonnet-v4.5",
  "temperature": 0.1,
  "retriever_k": 18,
  "search_type": "HYBRID",
  "chunking_strategy": "FIXED_SIZE",
  "chunk_size_tokens": 512,
  "chunk_overlap_pct": 20,
  "embedding_model": "amazon.titan-embed-text-v2:0"
}
```

---

## Phase 4: Reporting (session: w6zdw8stjbofmlt7ph3vgq)
**Date**: 2026-06-02 22:00 EDT
**Duration**: ~25 seconds
**Input**: 30 experiments from Phase 3 session (test-phase-c-c052f91d), including test evaluation scores

| Component | Input Tokens | Output Tokens | Invocations | Cost |
|-----------|-------------|---------------|-------------|------|
| MCP tools (deterministic, no LLM) | 0 | 0 | 3 | $0.00 |
| LLM narrative (Sonnet 4.5) | ~8K | ~1K | 1 | $0.04 |
| **Total** | **~8K** | **~1K** | **4** | **~$0.04** |

### Output
- `final_report.json` saved to S3
- `score_progression.png` saved to S3
- Status: PARTIAL_SUCCESS (test composite 0.767 < target 0.90)

---

## End-to-End Run (session: l18fgxw9kbjtu8f54rrcpf)

**Date**: 2026-06-06 15:24 – 2026-06-07 21:18 EDT
**Duration**: ~19 hours (68,568s)
**Mode**: `DS_DSPY_MODE=end_only`, `DS_PLATEAU_WINDOW=5`
**Phases**: 1→2→3→4 fully chained via `DSOrchestrator.run_optimization()`

| Phase | Duration | Key Events |
|-------|----------|------------|
| Phase 1 | ~10 min | EDA + split + initial config |
| Phase 2 | ~5 hours | KB ingest + RAG execution (899 train + 220 val) + evaluation. DSPy skipped. |
| Phase 3 | ~13 hours | 16 experiments (plateau stopped at 5 no-improvement). End-only DSPy on winning KB. |
| Phase 4 | ~30 sec | Results Agent report |

### Optimization Progression

| Experiment | Val Composite | Config Highlights |
|-----------|--------------|-------------------|
| exp-001 (baseline) | 0.6017 | FIXED_SIZE 512, k=10, SEMANTIC |
| Best (exp-?) | 0.7192 | SEMANTIC 1024, k=35, HYBRID, breakpoint=85 |

### Final Results

| Metric | Test Score (276 questions) |
|--------|---------------------------|
| Correctness | 0.7990 |
| Completeness | 0.6060 |
| Faithfulness | 0.8614 |
| Helpfulness | 0.8659 |
| **Test Composite** | **0.7466** |

### Cost Savings vs Original Run

| | This run | Original (test-phase-c) |
|--|--|--|
| Experiments | 16 | 30 |
| DSPy runs | 1 (end-only) | 3 (strategic) |
| Phase 2 DSPy | Skipped | Failed (skipped) |
| Plateau detection | Yes (stopped at 16) | No (exhausted budget) |
| Duration | ~19h | ~26h |
| Estimated total cost | ~$700-900 | ~$1,914 |

---

## Cumulative Total

| Phase | Cost |
|-------|------|
| Phase 1 | $0.24 |
| Phase 2 | ~$147 |
| Phase 3 | ~$1,767 |
| Phase 4 | ~$0.04 |
| **Total** | **~$1,914** |

---

## Experiment: Nova 2 Lite as DSPy Model

**Date**: 2026-06-04 21:30 – 2026-06-05 00:23 EDT
**Duration**: ~170 min
**Purpose**: Test whether Nova 2 Lite ($0.08/MTok) can replace Sonnet 4.6 ($3.00/MTok) for DSPy prompt optimization
**KB**: O8ROEJCIYS (winning KB from Phase 3, reused)
**Session**: dspy-test-nova-2-lite

| Component | Notes | Est. Cost |
|-----------|-------|-----------|
| Nova 2 Lite (DSPy optimization) | 16 candidates × 100 questions, frequent truncation at 32K output | ~$2 |
| Sonnet 4.5 (RAG re-execution) | 100 train + 50 val questions | ~$30 |
| Claude 3 Haiku (Bedrock Evaluations) | 150 questions scored | ~$5 |
| **Total** | | **~$37** |

### Results Comparison

| | Nova 2 Lite DSPy | Sonnet 4.6 DSPy (retrigger 2) | Best experiment (no DSPy) |
|--|--|--|--|
| **Val Composite** | **0.6945** | **0.7827** | **0.7903** |
| recall_over_words | 0.6471 | 0.7098 | 0.7375 |
| correctness | 0.7125 | 0.8974 | 0.9211 |
| completeness | 0.4800 | 0.6850 | 0.6350 |
| faithfulness | 0.9150 | 0.9600 | 0.9600 |
| helpfulness | 0.8600 | 0.8800 | 0.8566 |
| **DSPy cost** | ~$2 | ~$500 | $0 |
| **Optimized prompt** | Generic default (63 chars) | Customized instructions | Inherited from retrigger 1 |

### Findings

1. **Nova 2 Lite failed as a DSPy optimizer.** It produced a generic default prompt ("Answer the question accurately using only the provided context") — no meaningful optimization occurred.
2. **Truncation issues**: Nova 2 Lite generated verbose/repetitive outputs exceeding 32K tokens despite `max_tokens=32000`. Indicates poor instruction-following for concise generation.
3. **Best candidate score**: 69.59% (vs Sonnet 4.6 which achieved 80%+ candidates).
4. **The optimized result (0.6945) is worse than the baseline without any DSPy (0.7903)** — the generic prompt degraded performance.
5. **Key insight**: Hyperparameter tuning (k=18, HYBRID, 20% overlap) contributed more to quality than DSPy prompt optimization. The best experiment with no DSPy (0.7903) outperformed Sonnet 4.6's DSPy retrigger (0.7827).

### Conclusion

Nova 2 Lite is not suitable for DSPy optimization. For `DS_DSPY_MODE=end_only`, keep Sonnet 4.6 as the DSPy model (one run at ~$500) or consider skipping DSPy entirely if hyperparameter optimization alone meets the target.

---

## Pricing Reference
- Claude Sonnet 4.5: $3.00/MTok input, $15.00/MTok output
- Claude Sonnet 4.6: $3.00/MTok input, $15.00/MTok output
- Claude Haiku 4.5: $0.80/MTok input, $4.00/MTok output
- Claude 3 Haiku: $0.25/MTok input, $1.25/MTok output
- Amazon Nova 2 Lite: $0.08/MTok input, $0.32/MTok output
- Titan Embed v2: $0.02/MTok input
- Bedrock Evaluations: Uses judge model pricing (Claude 3 Haiku in Phase 2, mix in Phase 3)
