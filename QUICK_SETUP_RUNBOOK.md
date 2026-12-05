# DS Agent — Quick Setup Runbook

Deploy DS Agent on Bedrock AgentCore and connect it to Quick Suite in ~30 minutes.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Amazon Quick Suite (MCP Client)                                         │
│  Tools: ds-agent-mcp-target___chat, ds-agent-mcp-target___get_status    │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │ OIDC JWT (quicksuite_client_id)
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  AgentCore Gateway                                                       │
│  CUSTOM_JWT authorizer — validates Quick Suite's OIDC token              │
│  Acquires own OIDC JWT (gateway_client_id) for outbound                  │
│  MCP protocol, tool discovery via DYNAMIC listing                        │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │ OIDC JWT (gateway_client_id)
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  AgentCore Runtime                                                       │
│  JWT authorizer: only gateway_client_id accepted                         │
│  Lifecycle: idle_timeout=6h, max_lifetime=12h                            │
│  Network: PUBLIC                                                         │
│                                                                          │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │  DS Agent Container (Python 3.12, ARM64)                            │  │
│  │                                                                    │  │
│  │  FastMCP Server (port 8000)                                        │  │
│  │  ├── chat(message, session_id)                                     │  │
│  │  │   ├── Slash dispatch: /init /materialize /optimize /report /run │  │
│  │  │   └── Natural language → LLM Orchestrator (Strands Agent)       │  │
│  │  ├── get_status(session_id)                                        │  │
│  │  └── GET /health                                                   │  │
│  │                                                                    │  │
│  │  SessionManager (in-memory + S3 fallback)                          │  │
│  │  AsyncJobRunner (daemon threads + heartbeat to S3 every 45s)       │  │
│  │                                                                    │  │
│  │  Background Thread (long-running phases):                          │  │
│  │  └── subprocess: python -m shared.run_single_experiment            │  │
│  │      └── MaterializationOrchestrator                               │  │
│  │          ├── KB creation (Bedrock Agent API)                        │  │
│  │          ├── Data ingestion (11 AMZN EDGAR documents)              │  │
│  │          ├── QA execution (899 train + 220 val, 20 workers)        │  │
│  │          └── LLM Judge evaluation (Bedrock Evaluate API)           │  │
│  │      └── OptimizationOrchestrator (Bayesian, 30 experiments)       │  │
│  └────────────────────────────────────────────────────────────────────┘  │
│                                                                          │
│  Fargate Offload (for /optimize):                                        │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │  MCP Server receives /optimize → ecs:RunTask                        │  │
│  │     → Fargate task (2 vCPU, 8GB RAM, ARM64)                        │  │
│  │     → python -m shared.optimize_cli --session-id X --s3-bucket Y   │  │
│  │     → Writes results to S3 (pipeline_state.json)                   │  │
│  │     → MCP Server polls via get_status (DescribeTasks + S3 state)   │  │
│  │  DSPy: end_only on Fargate (DS_DSPY_MODE=end_only)                  │  │
│  └────────────────────────────────────────────────────────────────────┘  │
└──────────┬────────────┬────────────┬────────────┬───────────────────────┘
           │            │            │            │
           ▼            ▼            ▼            ▼
  ┌─────────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────────┐
  │ S3 Bucket   │ │ Bedrock  │ │ Bedrock  │ │ Aurora pgvector  │
  │ pipeline_   │ │ LLMs     │ │ KB       │ │ (Serverless v2)  │
  │ state.json  │ │ (Sonnet, │ │ (Retrieve│ │ ds-agent-dev     │
  │ splits/     │ │  Haiku)  │ │  + Eval) │ │ (vector store)   │
  │ experiments/│ │          │ │          │ │                  │
  └─────────────┘ └──────────┘ └──────────┘ └──────────────────┘
```

**Auth chain:**
```
Quick Suite → OIDC JWT (quicksuite_client_id: <QUICKSUITE_CLIENT_ID>)
  → Gateway validates, acquires own token (gateway_client_id: <GATEWAY_CLIENT_ID>)
    → Runtime validates gateway's token only
```

**Commands & timing:**

| Command | Duration | What it does |
|---------|----------|--------------|
| `/help` | Instant | Show available commands |
| `/config` | Instant | Set/view configuration (data_source, ground_truth_dataset) |
| `/status` | Instant | Pipeline progress (JSON) |
| `/sessions` | Instant | List all sessions and their status |
| `/init` | 12 min | EDA + data splitting |
| `/materialize` | 2-2.5h | Build KB + baseline evaluation |
| `/optimize` | 5-7h | Materialize + 30 experiment optimization loop (runs on Fargate) |
| `/report` | 1-3 min | Generate final report |
| `/resume` | Varies | Resume an interrupted phase from checkpoint |
| `/run` | 6-8h | Full pipeline (all phases) |

## Prerequisites

| Requirement | How to get it |
|-------------|---------------|
| AWS account with Bedrock AgentCore access | Request via console |
| OIDC admin access | Customer OIDC org |
| AWS CLI v2 | `brew install awscli` |
| Terraform >= 1.0 | `brew install terraform` |
| Docker (running) | Docker Desktop |
| Python 3.12 | `brew install python@3.12` |

## Step 1: Clone and Configure (5 min)

```bash
# Clone the repo (or navigate to your local copy)
cd external_code/ds_agent/agents/deploy/agentcore

# Create your tfvars from the template
cp terraform.tfvars.example user-terraform.tfvars
```

Edit `user-terraform.tfvars` — fill in at minimum:

```hcl
aws_region     = "us-east-1"
aws_account_id = "YOUR_ACCOUNT_ID"
environment    = "dev"
```

## Step 2: Create IAM Role (2 min)

```bash
export AWS_PROFILE=your-profile
export AWS_REGION=us-east-1

bash setup-iam-role.sh
```

This creates `ds-agent-agentcore-role` with permissions for Bedrock, S3, Aurora, ECR, CloudWatch, and auto-updates `user-terraform.tfvars` with the role ARN.

> **Ground truth dataset:** DS Agent requires a JSONL ground truth Q&A dataset for evaluation. Each row
> carries a question, the expected answer, the atomic fact the answer rests on, and the source document
> it came from. See the [DS Agent README](agents/README.md#using-your-own-dataset) for the exact schema,
> upload instructions, and guidance on generating a set at scale.

## Step 3: Deploy Infrastructure (5 min)

```bash
terraform init
terraform apply -var-file=user-terraform.tfvars
```

Creates: S3 bucket, Aurora PostgreSQL (pgvector with auto-provisioned schema via Data API), AgentCore Runtime, ECR repo, Fargate optimization cluster.

Key outputs after apply:

```bash
terraform output gateway_endpoint_url       # MCP URL for Quick Suite
terraform output oidc_token_url             # Token endpoint
terraform output optimize_cluster_arn       # ECS cluster for /optimize
terraform output optimize_task_definition_arn  # Fargate task def
terraform output optimize_subnet_ids        # VPC subnets for Fargate tasks
```

## Step 4: Build and Push Container (3 min)

From the `agents/deploy/agentcore/` directory:

```bash
bash deploy.sh --build-only
```

This builds the Docker image (arm64) and pushes to ECR. Use `--build-only` if you want to deploy Terraform separately, or just `bash deploy.sh` to build + push + terraform apply in one shot.

**Important:** The container runs on ARM64 (Graviton). If building on an x86 machine, Docker Desktop handles cross-compilation via `--platform linux/arm64` (set in deploy.sh). Build times are ~2x slower on x86 due to emulation.

## Step 5: Set Up OIDC (10 min)

Full requirements: `docs/JWT_AUTH_SETUP.md`. This stack uses standard OIDC `client_credentials`
JWTs and works with any OIDC-conformant provider; configure the following at your provider (see its
admin docs for the console steps):

- Custom scope `ds-agent`, issued by default in the access token.
- Two machine-to-machine (client_credentials) OAuth clients — one Gateway-dedicated, one
  Quick-facing — each granted the `ds-agent` scope. Record each client's id and secret; disable
  DPoP/proof-of-possession for them.
- A `client_id` claim in the access token identifying the client (the AgentCore authorizer
  validates it).
- *(Recommended)* an access policy limiting the `ds-agent` scope to those two clients.

Verify: run your provider's documented `client_credentials` token request against its
`token_endpoint` (from the OIDC discovery document) with `scope=ds-agent`, and confirm the decoded
access token carries a `client_id` claim and the `ds-agent` scope.

## Step 6: Deploy Gateway (3 min)

Add OIDC values to `user-terraform.tfvars`:

```hcl
enable_jwt_auth              = true
enable_gateway               = true
oidc_issuer_url                 = "https://YOUR_ORG.example-idp.com"
oidc_auth_server_id = "default"
gateway_client_id            = "..."        # Gateway-dedicated client
quicksuite_client_id         = "..."        # Quick-facing client
gateway_client_secret        = "..."        # Gateway app secret
```

Apply:

```bash
terraform apply -var-file=user-terraform.tfvars
```

Note the outputs:
```bash
terraform output gateway_endpoint_url   # MCP URL for Quick Suite
terraform output oidc_token_url         # Token endpoint
```

## Step 7: Connect Quick Suite (2 min)

In Quick Suite console:

1. **Connectors** → **Add Connector** → **Model Context Protocol**
2. Fill in:
   | Field | Value |
   |-------|-------|
   | MCP Server URL | `terraform output gateway_endpoint_url` |
   | Authentication | Service-to-Service |
   | Client ID | Quick Suite app Client ID |
   | Client Secret | Quick Suite app Client Secret |
   | Token URL | `terraform output oidc_token_url` |
   | Scope | `ds-agent` |
3. Save

## Step 8: Verify

1. Open Quick Suite Chat
2. Confirm **chat** and **get_status** tools appear
3. Test: send `Hello, what can you do?` via the `chat` tool
4. Test: call `get_status` — should return `{"status": "idle"}`

## Using DS Agent via Quick Suite

Once connected, interact through the `chat` tool:

```
# Configure data source and ground truth (required before first run)
chat: "/config data_source=s3://amzn-s3-demo-bucket/docs/ ground_truth_dataset=s3://amzn-s3-demo-bucket/qa.jsonl"

# View current configuration
chat: "/config"

# Run the full pipeline
chat: "/optimize"

# Check progress (runs on Fargate, 5-7 hours)
get_status: {session_id: "your-session-id"}

# List all sessions
chat: "/sessions"

# Resume an interrupted phase
chat: "/resume"

# Run specific phases (inline config also works)
chat: "/init data_source=s3://amzn-s3-demo-bucket/docs/ ground_truth_dataset=s3://amzn-s3-demo-bucket/qa.jsonl"
chat: "/init"           → Phase 1: EDA + data splitting
chat: "/materialize"    → Phase 2: Build KB + evaluate baseline
chat: "/optimize"       → Phase 3: Optimization (offloaded to Fargate)
chat: "/report"         → Phase 4: Final report
```

**Note:** If `DS_DATA_SOURCE` and `DS_GROUND_TRUTH` are set as environment variables in `agentcore.tf`, sessions start pre-configured and `/config` is not required.

## Model Comparison

To compare models, run an end-to-end cycle per model configuration (change the agent/generator/judge model, then `/run`) and compare the resulting composite, cost, and latency across runs. The composite carries run-to-run noise (σ ≈ 0.0102), so treat a difference smaller than a few standard deviations as noise and use replicate runs before concluding one model is better.

## Checking Fargate Optimization Status

When `/optimize` is running, the optimization loop executes on a dedicated Fargate task (2 vCPU, 8GB RAM). The MCP server's `get_status` polls both ECS (task state) and S3 (experiment progress).

**Via Quick Suite:**
```
get_status: {session_id: "your-session-id"}
```

Returns:
```json
{
  "status": "running",
  "running_phase": "optimization",
  "fargate_task": {
    "state": "RUNNING",
    "experiments_completed": 15,
    "total_budget": 30,
    "best_score_so_far": 0.653
  }
}
```

**Via AWS CLI (direct ECS check):**
```bash
# List running tasks
aws ecs list-tasks --cluster ds-agent-optimize-dev --desired-status RUNNING --region us-east-1

# Describe task details
aws ecs describe-tasks --cluster ds-agent-optimize-dev --tasks TASK_ARN --region us-east-1 \
  --query 'tasks[0].{status:lastStatus,startedAt:startedAt,memory:memory}'

# Check S3 state directly
aws s3 cp s3://<YOUR_BUCKET>/sessions/<SESSION_ID>/pipeline_state.json - | python3 -m json.tool
```

**Task states:**
| State | Meaning |
|-------|---------|
| PROVISIONING → RUNNING | Task is executing experiments |
| STOPPED (exit 0) | Optimization completed successfully |
| STOPPED (exit 1/137) | Failed (OOM or error) — check CloudWatch logs |

**Self-healing:** If a previous Fargate task died (OOM, timeout), the next `/optimize` call automatically detects the STOPPED task, clears the stale ARN, and launches a fresh task that resumes from the last checkpoint.

**DSPy note:** DSPy prompt optimization runs in `end_only` mode on Fargate, which the task definition sets explicitly (`DS_DSPY_MODE=end_only`). It runs once at the end of the optimization phase, against the winning knowledge base, not during the report phase.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| Quick Suite "Auth failed" | Verify Client ID/Secret and Token URL in connector |
| `tools/list` returns empty | Container cold start — wait 30s and retry |
| Gateway 401 | Check `quicksuite_client_id` matches the OIDC app |
| Gateway 403 | Verify `ds-agent` scope is assigned and policy active |
| Runtime 401 via Gateway | Verify `gateway_client_id` in tfvars matches OIDC gateway app |
| `invalid_dpop_proof` | Disable DPoP/proof-of-possession for both OIDC clients at your provider |
| Container exits after 15 min | Verify `idle_runtime_session_timeout=21600` in agentcore.tf |
| AWS `ExpiredToken` | Refresh your AWS credentials for the target account and retry. |

## File Reference

```
agents/deploy/agentcore/
├── agentcore.tf              # Runtime config (JWT, env vars, lifecycle)
├── gateway.tf                # Gateway + OAuth2 Credential Provider
├── optimize-fargate.tf       # Fargate cluster, task def, IAM for /optimize
├── aurora.tf                 # Aurora PostgreSQL (pgvector, auto-schema via Data API)
├── s3.tf                     # S3 bucket for pipeline data
├── iam.tf                    # IAM roles
├── main.tf                   # Provider, backend
├── variables.tf              # All input variables
├── outputs.tf                # Gateway URL, token URL, runtime ID, Fargate outputs
├── user-terraform.tfvars     # YOUR values (gitignored, contains secrets)
├── terraform.tfvars.example  # Template to copy
├── deploy.sh                 # Build + push + apply (all-in-one)
├── setup-iam-role.sh         # IAM role creation
├── docs/JWT_AUTH_SETUP.md        # Detailed OIDC walkthrough
└── DEPLOY.md                 # Full deployment guide (verbose)
```

## Security Notes

- `user-terraform.tfvars` is gitignored — never commit it
- Gateway credentials stored via AgentCore Identity (OAuth2 Credential Provider)
- Both Gateway and Runtime are JWT-protected (Quick Suite cannot bypass Gateway)
- Configure the Quick Suite connector's system prompt with the session-id guidance (a fresh UUID v4
  per chat, reused verbatim) — see `QUICK_SUITE_USER_GUIDE.md` (Session id). The server does not enforce
  this; per-chat isolation depends on it. Run single-tenant (one trusted operator); see `SECURITY.md`.
- For production: switch `network_mode = "VPC"` in agentcore.tf
