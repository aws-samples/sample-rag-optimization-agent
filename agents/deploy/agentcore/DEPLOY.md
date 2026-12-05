# DS Agent — Deployment Guide

Deploy DS Agent on Bedrock AgentCore with Quick Suite MCP integration via OIDC OAuth + AgentCore Gateway.

## Architecture

```
Quick Suite → (OIDC JWT, quicksuite_client_id) → AgentCore Gateway → (OIDC JWT, gateway_client_id via OAuth2 Credential Provider) → AgentCore Runtime (MCP)
                                                                                                                                          │
                                                                                                                                  DS Agent Container
                                                                                                                                  (chat + get_status tools)
```

## Prerequisites

- AWS account with Bedrock AgentCore access
- OIDC admin access (to create OAuth apps)
- Terraform >= 1.0 (tested with ~> 6.18 AWS provider)
- AWS CLI v2
- Docker (for container builds)
- `envsubst` (ships with gettext; standard on Linux, `brew install gettext` on macOS) — `setup-iam-role.sh` uses it to render the account id and region into the IAM policies
- ECR repository `ds-agent` (deploy.sh creates it if missing)

## Step 1: Infrastructure Base (S3, Aurora, Runtime)

If deploying for the first time (no existing tfstate):

```bash
cd agents/deploy/agentcore
cp terraform.tfvars.example user-terraform.tfvars
```

Edit `user-terraform.tfvars` with your values:

```hcl
aws_region         = "us-east-1"
aws_account_id     = "YOUR_ACCOUNT_ID"
execution_role_arn = "arn:aws:iam::YOUR_ACCOUNT:role/ds-agent-agentcore-role"
environment        = "dev"
```

Create the IAM execution role first. The script requires `AWS_PROFILE` and `AWS_REGION` and
resolves your account id from `aws sts get-caller-identity`, then renders the account/region into
each policy in `policies/` before attaching them (so no account id is hardcoded):

```bash
export AWS_PROFILE=your-profile
export AWS_REGION=us-east-1
bash setup-iam-role.sh
```

Then deploy everything, including the first container image:

```bash
terraform init
bash deploy.sh
```

**Production note:** Terraform state holds sensitive values (secrets, ARNs) in plaintext. Do not
keep the default local `terraform.tfstate` for a real deployment — configure an encrypted remote
backend before the first apply, for example an S3 backend with `encrypt = true` (SSE-KMS), a
restrictive bucket policy, and a DynamoDB lock table:

```hcl
terraform {
  backend "s3" {
    bucket         = "YOUR_TFSTATE_BUCKET"
    key            = "ds-agent/terraform.tfstate"
    region         = "us-east-1"
    encrypt        = true
    dynamodb_table = "YOUR_TFSTATE_LOCK_TABLE"
  }
}
```

This creates: S3 bucket, Aurora PostgreSQL (pgvector), IAM roles, AgentCore Runtime, and it builds
and pushes the image the Runtime points at.

`deploy.sh` is the only supported way to apply, because it is the only caller that knows which
image tag to pass. `image_tag` is a required variable with no default: a bare
`terraform apply -var-file=user-terraform.tfvars` now fails immediately rather than replacing the
deployed image with whatever the default happened to resolve to.

To apply a configuration change without touching the image, pass the tag that is already deployed:

```bash
terraform apply -var-file=user-terraform.tfvars \
  -var="image_tag=$(terraform output -raw deployed_image_tag)"
```

## Step 2: Verify the Container

Verify the Runtime is healthy:

```bash
# Check logs (container starts on first invocation)
aws logs tail /aws/vendedlogs/bedrock-agentcore/runtime/APPLICATION_LOGS/$(terraform output -raw runtime_id) --follow
```

## Step 3: OIDC Setup (~10 min)

This stack uses standard OIDC `client_credentials` JWTs and works with any OIDC-conformant
provider. Configure these at your provider (see its admin docs for the console steps, and
`docs/JWT_AUTH_SETUP.md` for the full requirements):

- A `client_credentials` authorization server that publishes an OIDC discovery document.
- A custom scope `ds-agent`, issued by default in the access token.
- A `client_id` claim in the access token (the AgentCore authorizer validates the caller by it).
- Two machine-to-machine OAuth clients — one Gateway-dedicated, one Quick-facing — each granted the
  `ds-agent` scope. Record each client's id and secret.
- *(Recommended)* an access policy limiting the `ds-agent` scope to those two clients.

Then verify the server issues a usable token: perform your provider's documented
`client_credentials` token request (against the `token_endpoint` from its discovery document) with
`scope=ds-agent`, and confirm the decoded access token carries a `client_id` claim and the
`ds-agent` scope.

## Step 4: Deploy Gateway + JWT Auth

`enable_jwt_auth` and `enable_gateway` now **default to `true`** (`variables.tf`), so a default apply
provisions the JWT authorizer and Gateway — and fails fast with a clear message if the OIDC inputs
below are missing. Set the OIDC values; keep the two flags set explicitly to make the posture
obvious. Add the OIDC values to `user-terraform.tfvars`:

```hcl
# --- Quick Suite Integration (OAuth + Gateway) ---
enable_jwt_auth              = true
enable_gateway               = true

oidc_issuer_url                 = "https://YOUR_ORG.example-idp.com"
oidc_auth_server_id = "default"
gateway_client_id            = "..."       # Gateway-dedicated client ID
quicksuite_client_id         = "..."       # Quick-facing client ID
gateway_client_secret        = "..."       # Gateway app Client Secret (sensitive)
```

**Production note:** do not put the client secret in `user-terraform.tfvars`. Leave
`gateway_client_secret` out of the file and pass it at apply time through the environment instead,
so it is never written to disk or state in plaintext:

```bash
export TF_VAR_gateway_client_secret="..."   # from your secrets manager / CI secret store
```

Apply. Pass the deployed tag so enabling the Gateway does not also change the container image:

```bash
terraform plan  -var-file=user-terraform.tfvars -var="image_tag=$(terraform output -raw deployed_image_tag)"
terraform apply -var-file=user-terraform.tfvars -var="image_tag=$(terraform output -raw deployed_image_tag)"
```

This creates:
- AgentCore Gateway (CUSTOM_JWT authorizer, validates Quick Suite client's JWT)
- Gateway Target (MCP server, OAuth outbound via credential provider)
- OAuth2 Credential Provider (Gateway's OIDC client for outbound auth)
- IAM role for Gateway (InvokeAgentRuntime + GetWorkloadAccessToken + GetResourceOauth2Token + SecretsManager)
- Updates Runtime with JWT authorizer (only accepts the Gateway client ID)

Note the outputs:

```bash
terraform output gateway_endpoint_url   # → Gateway MCP URL for Quick Suite
terraform output oidc_token_url         # → Token endpoint for Quick Suite connector
```

## Step 5: Quick Suite MCP Connector (~2 min)

In the Quick Suite console:

1. Go to **Connectors** → **Add Connector** → **"Model Context Protocol"**
2. Fill in:
   - **MCP Server URL:** paste `gateway_endpoint_url` output
   - **Authentication:** Service-to-Service
   - **Client ID:** the Quick Suite app's Client ID (`quicksuite_client_id`)
   - **Client Secret:** the Quick Suite app's Client Secret
   - **Token URL:** paste `oidc_token_url` output
   - **Scope:** `ds-agent`
3. Save

## Step 6: Verify

1. Open Quick Suite chat
2. Confirm `chat` and `get_status` tools appear in available tools
3. Test: send "Hello, what can you do?" via the `chat` tool
4. Test: call `get_status` with any session_id — should return JSON with `status: "idle"`

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| Quick Suite connector shows "Auth failed" | Wrong client secret or token URL | Verify Quick Suite app credentials and token URL |
| `tools/list` returns empty `[]` | Container cold start or wrong image | Wait 30s and retry; check container logs |
| Gateway returns 401 | JWT missing or wrong client_id | Verify the Quick Suite client ID is in Gateway's `allowed_clients` |
| Gateway returns 403 | Scope mismatch | Verify `ds-agent` scope is assigned to the app and in the access policy |
| Runtime returns 401 via Gateway | Gateway client not in Runtime's `jwt_allowed_clients` | Verify `gateway_client_id` in tfvars matches the OIDC gateway app |
| `invalid_dpop_proof` error on token request | DPoP enabled on the OIDC client | Disable DPoP/proof-of-possession for the client at your provider |
| `tools/list` returns tools but invocation fails | Container crashed or image tag wrong | Check `terraform output` for correct image tag; check CloudWatch logs |

## Security Notes

- `user-terraform.tfvars` is gitignored — contains secrets, never commit
- `enable_jwt_auth` and `enable_gateway` default to `true`, so a default apply is JWT-protected; a default apply without the OIDC inputs fails fast rather than deploying SigV4-only (which would collapse every caller onto one identity)
- Gateway credentials stored via AgentCore Identity (OAuth2 Credential Provider)
- Gateway endpoint is publicly routable but JWT-protected (only Quick Suite client accepted)
- Runtime is publicly routable but JWT-protected (only Gateway client ID accepted — Quick Suite cannot reach Runtime directly)
- The Gateway→Runtime hop is OAuth2 client-credentials, so the identity reaching the container is the single Gateway client, not a per-end-user identity — session isolation between end users is not enforced at the Runtime today (tracked separately)
- Session isolation depends on the connector sending a unique `session_id` per chat thread; configure the Quick Suite connector's system prompt accordingly (see `QUICK_SUITE_USER_GUIDE.md`, Session id). The server does not enforce it. Deploy single-tenant for a single trusted operator; see `SECURITY.md`
- **Network posture (reference deployment):** no custom VPC is provisioned — the stack uses the account's **default VPC**. The optimization Fargate task runs in default-VPC public subnets with a public IP behind an **egress-only** security group (no ingress; HTTPS out to AWS services only). Aurora PostgreSQL is **private** (`publicly_accessible = false`), reachable on 5432 only from within the VPC CIDR. The AgentCore Runtime and Gateway run in managed **PUBLIC** mode — publicly routable but protected by the JWT authorizer + IAM. Isolation is enforced at the identity/authorization layer, not the network.
- **For production:** move the compute into a **dedicated VPC with private subnets** (`network_mode = "VPC"`, optimization task pinned to private subnets with the public IP disabled), and add an S3 gateway endpoint plus interface endpoints for Bedrock, Secrets Manager, and STS so the workload needs no public egress.

## File Reference

| File | Purpose |
|------|---------|
| `agentcore.tf` | Runtime config (JWT authorizer toggle) |
| `gateway.tf` | Gateway + Target + IAM + Secrets Manager |
| `variables.tf` | All input variables (includes OAuth vars) |
| `outputs.tf` | Exported values (Gateway URL, OIDC URLs) |
| `user-terraform.tfvars` | Your values (gitignored, contains secrets) |
| `terraform.tfvars.example` | Template to copy |
| `docs/JWT_AUTH_SETUP.md` | Detailed OIDC configuration guide |
| `deploy.sh` | Container build + push + terraform apply |
