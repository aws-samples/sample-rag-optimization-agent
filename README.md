# Self-Optimizing RAG Chatbot with Strands Agents and Amazon Bedrock AgentCore

This sample builds and automatically tunes a Retrieval-Augmented Generation (RAG) chatbot for your
documents. Given a document corpus and a ground-truth question-and-answer set, it explores the data,
builds an Amazon Bedrock Knowledge Base, and runs a Bayesian hyperparameter search until validation
accuracy plateaus — then returns the best configuration together with an auditable trace of every
experiment.

Four agents built with the Strands Agents SDK handle the reasoning — an exploration agent, an
optimizing agent, a results agent, and an orchestrator that routes between them. Everything that must
be reproducible, auditable, or cost-bounded (the pipeline control flow, the scoring, and every
decision to stop or continue) is deterministic Python rather than an agent decision.

## Architecture

An MCP client (for example Amazon Quick Suite) calls an Amazon Bedrock AgentCore Gateway protected by
a JSON Web Token (JWT) authorizer. The gateway forwards to an AgentCore Runtime that hosts an MCP
server exposing two tools, `chat` and `get_status`. The multi-hour optimization sweep runs as an
Amazon SageMaker Processing Job. Retrieval uses Amazon Bedrock Knowledge Bases backed by Amazon
Aurora PostgreSQL with the `pgvector` extension, and candidate configurations are scored with Amazon
Bedrock Evaluations combined with a deterministic recall metric.

## Prerequisites

- An AWS account with access to Amazon Bedrock AgentCore and the required foundation models
- [Terraform](https://developer.hashicorp.com/terraform/downloads) >= 1.9
- AWS CLI v2
- Docker
- An OpenID Connect (OIDC) identity provider that issues `client_credentials` access tokens, for the
  gateway and runtime JWT authorizer

## Deployment

See [`agents/deploy/agentcore/DEPLOY.md`](agents/deploy/agentcore/DEPLOY.md) for the full guide. In
brief, from `agents/deploy/agentcore`:

1. Copy `terraform.tfvars.example` to `user-terraform.tfvars` and set your account ID, Region, and
   OIDC values.
2. Create the execution role: `bash setup-iam-role.sh`.
3. Deploy: `terraform init && bash deploy.sh` — this builds and pushes the container image, then
   applies the Terraform stack (S3 bucket, Aurora PostgreSQL, IAM roles, and the AgentCore Runtime).

Configure the OIDC/JWT authorizer as described in
[`agents/deploy/agentcore/docs/JWT_AUTH_SETUP.md`](agents/deploy/agentcore/docs/JWT_AUTH_SETUP.md).

## Usage

Connect an MCP client to the AgentCore Gateway endpoint, then call the `chat` tool with your source
documents, ground-truth dataset, task description, and score target. Poll progress with `get_status`.
A full optimization run takes several hours and runs in the background as a SageMaker Processing Job;
start it and check back with `get_status`.

## Cleanup

```bash
cd agents/deploy/agentcore
terraform destroy -var-file=user-terraform.tfvars
```

## Security

This is a single-tenant reference implementation. Read [`SECURITY.md`](SECURITY.md) before deploying —
it covers the trust model, the caller-supplied `session_id` guidance, the network posture, and the
steps to harden the deployment for production. See
[CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for how to report a security issue.

## License

This library is licensed under the MIT-0 License. See the [LICENSE](LICENSE) file.
