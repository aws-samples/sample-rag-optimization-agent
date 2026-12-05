# =============================================================================
# Input Variables
# =============================================================================

variable "aws_region" {
  type        = string
  description = "AWS region for deployment"
  default     = "us-east-1"
}

variable "aws_profile" {
  type        = string
  description = "AWS CLI profile name (leave empty for default credentials)"
  default     = ""
}

variable "aws_account_id" {
  type        = string
  description = "AWS account ID for ECR and resource naming"
}

variable "environment" {
  type        = string
  description = "Environment name (dev, staging, prod)"
  default     = "dev"
  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "Environment must be one of: dev, staging, prod."
  }
}

# -----------------------------------------------------------------------------
# AgentCore Runtime
# -----------------------------------------------------------------------------

variable "execution_role_arn" {
  type        = string
  description = "ARN of the AgentCore execution role (must already exist)"
}

variable "ecr_repository_name" {
  type        = string
  description = "ECR repository name for the DS Agent container"
  default     = "ds-agent"
}

variable "image_tag" {
  type        = string
  description = "Docker image tag to deploy. Required: pass -var=\"image_tag=...\", or let deploy.sh supply it."

  # No default, on purpose. This value becomes the runtime's immutable container_uri, so a default
  # would let any apply that forgot the tag silently replace the running image with a different
  # one. That is not a hypothetical: an apply with a stale tag rolled the runtime and the ECS
  # optimize task definition back by a month while reporting success, because nothing about the
  # apply looked wrong. An unset tag now fails before touching anything.
  validation {
    condition     = var.image_tag != "" && var.image_tag != "latest"
    error_message = "image_tag must name an immutable tag. Empty is rejected, and so is 'latest': it moves, so the runtime version would stop describing the code it was built from. Run deploy.sh, or pass the tag from the deployed_image_tag output to keep the current image."
  }
}

# -----------------------------------------------------------------------------
# Aurora PostgreSQL
# -----------------------------------------------------------------------------

variable "aurora_master_username" {
  type        = string
  description = "Master username for Aurora cluster"
  default     = "ds_agent_admin"
}

variable "aurora_min_capacity" {
  type        = number
  description = "Minimum Aurora Serverless v2 ACU (0.5 = scale to near-zero)"
  default     = 0.5
}

variable "aurora_max_capacity" {
  type        = number
  description = "Maximum Aurora Serverless v2 ACU"
  default     = 4
}

variable "vpc_cidr" {
  type        = string
  description = "VPC CIDR block for Aurora security group ingress (Bedrock KB access)"
  default     = "172.31.0.0/16"
}

variable "vpc_id" {
  type        = string
  description = "VPC ID for security groups. Defaults to the default VPC."
  default     = null
}

variable "aurora_subnet_ids" {
  type        = list(string)
  description = "Subnet IDs for Aurora DB subnet group. Empty = auto-discover from VPC."
  default     = []
}

# -----------------------------------------------------------------------------
# Pipeline Settings
# -----------------------------------------------------------------------------

variable "max_experiments" {
  type        = number
  description = "Default maximum optimization experiments"
  default     = 30
}

variable "dspy_copro_breadth" {
  type        = number
  description = "DSPy COPRO candidates per round on the optimization sweep. Use 2 for test runs."
  default     = 6
}

variable "dspy_copro_depth" {
  type        = number
  description = "DSPy COPRO rounds on the optimization sweep. Use 1 for test runs."
  default     = 3
}

variable "log_level" {
  type        = string
  description = "Application log level"
  default     = "INFO"
}

variable "data_source" {
  type        = string
  description = "Default S3 URI for source documents (optional, can be set per session)"
  default     = ""
}

variable "ground_truth" {
  type        = string
  description = "Default S3 URI for ground truth QA file (optional, can be set per session)"
  default     = ""
}

# -----------------------------------------------------------------------------
# OAuth / JWT Authorization (OIDC)
# -----------------------------------------------------------------------------

variable "enable_jwt_auth" {
  type        = bool
  description = "Enable JWT authorizer on AgentCore Runtime (required for Gateway + Quick Suite)"
  default     = true
}

variable "oidc_issuer_url" {
  type        = string
  description = "OIDC org URL (e.g. https://YOUR_ORG.example-idp.com). Used to construct OIDC discovery URL."
  default     = ""
}

variable "oidc_auth_server_id" {
  type        = string
  description = "OIDC custom authorization server ID. Use 'default' for the org default server."
  default     = "default"
}

# Explicit OIDC endpoint overrides. Leave empty to derive the endpoints from
# oidc_issuer_url / oidc_auth_server_id. Set these to the exact URLs from your
# provider's discovery document to use any OIDC-conformant provider without
# assuming a provider-specific URL shape (see docs/JWT_AUTH_SETUP.md).

variable "oidc_discovery_url" {
  type        = string
  description = "Full OIDC discovery URL ({issuer}/.well-known/openid-configuration). Overrides the derived value when set."
  default     = ""
}

variable "oidc_issuer" {
  type        = string
  description = "Full OIDC issuer URL. Overrides the derived value when set."
  default     = ""
}

variable "oidc_authorization_endpoint" {
  type        = string
  description = "Full OIDC authorization endpoint. Overrides the derived value when set."
  default     = ""
}

variable "oidc_token_endpoint" {
  type        = string
  description = "Full OIDC token endpoint. Overrides the derived value when set."
  default     = ""
}

variable "oidc_allowed_audience" {
  type        = list(string)
  description = "Accepted JWT audience(s) for the JWT authorizer. Set to your provider's token audience; the default matches the reference setup."
  default     = ["api://default"]
}

variable "gateway_client_id" {
  type        = string
  description = "OIDC client ID for the Gateway-dedicated app (Gateway → Runtime auth). This is the only client allowed to call the Runtime directly."
  default     = ""
}

variable "quicksuite_client_id" {
  type        = string
  description = "OIDC client ID for the Quick Suite-facing app (Quick Suite → Gateway auth). Used by the Gateway's inbound JWT authorizer."
  default     = ""
}

# -----------------------------------------------------------------------------
# AgentCore Gateway
# -----------------------------------------------------------------------------

variable "enable_gateway" {
  type        = bool
  description = "Deploy an AgentCore Gateway in front of the Runtime (required for Quick Suite MCP)"
  default     = true
}

variable "gateway_name" {
  type        = string
  description = "Name for the AgentCore Gateway resource"
  default     = "ds-agent-gateway"
}

variable "gateway_description" {
  type        = string
  description = "Description for the AgentCore Gateway"
  default     = "DS Agent MCP Gateway — Quick Suite entry point (OIDC JWT inbound)"
}

variable "gateway_client_secret" {
  type        = string
  description = "OIDC client secret for the Gateway-dedicated app (used by OAuth2 Credential Provider)"
  sensitive   = true
  default     = ""
}

variable "runtime_log_retention_days" {
  type        = number
  description = "CloudWatch log retention (days) for the AgentCore Runtime logs"
  default     = 30
}
