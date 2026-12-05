# =============================================================================
# DS Agent — AgentCore Deployment (Terraform Root)
# =============================================================================
# Provisions all infrastructure for the DS Agent RAG optimization pipeline:
#   - S3 bucket (session data, documents, results)
#   - Aurora PostgreSQL Serverless v2 (pgvector for Bedrock KB)
#   - IAM roles (KB execution, Eval execution)
#   - AgentCore Runtime (MCP protocol, FastMCP container)
#
# Usage:
#   cp terraform.tfvars.example user-terraform.tfvars
#   # Edit with your values
#   terraform init
#   terraform plan -var-file=user-terraform.tfvars
#   terraform apply -var-file=user-terraform.tfvars
# =============================================================================

terraform {
  required_version = ">= 1.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.18"
    }
    null = {
      source  = "hashicorp/null"
      version = ">= 3.0"
    }
    random = {
      source  = "hashicorp/random"
      version = ">= 3.0"
    }
    time = {
      source  = "hashicorp/time"
      version = ">= 0.9.0"
    }
  }
}

provider "aws" {
  region  = var.aws_region
  profile = var.aws_profile != "" ? var.aws_profile : null
}

# -----------------------------------------------------------------------------
# Data Sources
# -----------------------------------------------------------------------------

data "aws_caller_identity" "current" {}
data "aws_region" "current" {}

locals {
  account_id    = data.aws_caller_identity.current.account_id
  region        = var.aws_region
  name_prefix   = "ds-agent"
  container_uri = "${var.aws_account_id}.dkr.ecr.${var.aws_region}.amazonaws.com/${var.ecr_repository_name}:${var.image_tag}"

  # OIDC endpoints used by the JWT authorizer (Runtime + Gateway) and the Gateway's
  # outbound credential provider. Each prefers its explicit override variable; when
  # that is empty it falls back to the endpoints derived from oidc_issuer_url /
  # oidc_auth_server_id, so a provider that does not use that URL shape can set the
  # full URLs instead (see docs/JWT_AUTH_SETUP.md).
  oidc_derived_base  = var.oidc_issuer_url != "" ? "${var.oidc_issuer_url}/oauth2/${var.oidc_auth_server_id}" : ""
  oidc_discovery_url = var.oidc_discovery_url != "" ? var.oidc_discovery_url : (local.oidc_derived_base != "" ? "${local.oidc_derived_base}/.well-known/openid-configuration" : "")
  oidc_token_url     = var.oidc_token_endpoint != "" ? var.oidc_token_endpoint : (local.oidc_derived_base != "" ? "${local.oidc_derived_base}/v1/token" : "")
  oidc_issuer        = var.oidc_issuer != "" ? var.oidc_issuer : local.oidc_derived_base
  oidc_authz_url     = var.oidc_authorization_endpoint != "" ? var.oidc_authorization_endpoint : (local.oidc_derived_base != "" ? "${local.oidc_derived_base}/v1/authorize" : "")

  # Derive KB S3 prefix from data_source URI (s3://amzn-s3-demo-bucket/prefix/ → prefix/)
  # Used for BEDROCK_KB_S3_PREFIX env var so the KB data source has the correct inclusionPrefixes
  data_source_prefix = var.data_source != "" ? trimprefix(replace(var.data_source, "s3://${aws_s3_bucket.ds_agent.id}/", ""), "/") : ""

  common_tags = {
    Project     = "DS-Agent"
    Environment = var.environment
    ManagedBy   = "Terraform"
  }
}
