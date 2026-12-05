# =============================================================================
# AgentCore Gateway — Quick Suite Entry Point (OIDC JWT inbound + outbound)
# =============================================================================
# Gateway sits between Quick Suite and the Runtime:
#   Quick Suite → (OIDC JWT, quicksuite_client_id) → Gateway → (OIDC JWT, gateway_client_id) → Runtime
#
# The Gateway:
#   1. Validates inbound JWT from Quick Suite (OIDC discovery URL)
#   2. Acquires its own OIDC JWT (gateway_client_id via OAuth2 Credential Provider)
#   3. Calls the Runtime's MCP endpoint with that JWT for tool discovery + invocation
#
# Resources created:
#   - aws_bedrockagentcore_oauth2_credential_provider (Gateway's OIDC client)
#   - aws_bedrockagentcore_gateway (CUSTOM_JWT authorizer)
#   - aws_bedrockagentcore_gateway_target (mcp_server target + oauth credential)
#   - aws_iam_role (Gateway execution role)
# =============================================================================

# -----------------------------------------------------------------------------
# OAuth2 Credential Provider — Gateway's OIDC Identity (Custom OAuth2)
# -----------------------------------------------------------------------------
# This managed resource stores the Gateway's OIDC client credentials and handles
# the client_credentials token exchange. Its ARN is referenced by the Gateway Target.

resource "aws_bedrockagentcore_oauth2_credential_provider" "gateway_oidc" {
  count = var.enable_gateway ? 1 : 0

  name                       = "${local.name_prefix}-gateway-oidc"
  credential_provider_vendor = "CustomOauth2"

  oauth2_provider_config {
    custom_oauth2_provider_config {
      client_id     = var.gateway_client_id
      client_secret = var.gateway_client_secret

      oauth_discovery {
        authorization_server_metadata {
          issuer                 = local.oidc_issuer
          authorization_endpoint = local.oidc_authz_url
          token_endpoint         = local.oidc_token_url
        }
      }
    }
  }

  tags = merge(local.common_tags, {
    Component = "AgentCore-Gateway"
  })
}

# -----------------------------------------------------------------------------
# AgentCore Gateway
# -----------------------------------------------------------------------------

resource "aws_bedrockagentcore_gateway" "this" {
  count = var.enable_gateway ? 1 : 0

  name            = var.gateway_name
  description     = var.gateway_description
  role_arn        = aws_iam_role.gateway_execution[0].arn
  authorizer_type = "CUSTOM_JWT"
  # exception_level is optional and omitted so verbose DEBUG detail is not returned.

  # Inbound auth: validate JWT from Quick Suite
  authorizer_configuration {
    custom_jwt_authorizer {
      discovery_url    = local.oidc_discovery_url
      allowed_clients  = [var.quicksuite_client_id]
      allowed_scopes   = ["ds-agent"]
      allowed_audience = var.oidc_allowed_audience
    }
  }

  # MCP protocol configuration
  protocol_configuration {
    mcp {
      supported_versions = ["2025-03-26"]
    }
  }

  tags = merge(local.common_tags, {
    Component = "AgentCore-Gateway"
  })
}

# -----------------------------------------------------------------------------
# Gateway Target — MCP server pointing at the Runtime (OAuth outbound)
# -----------------------------------------------------------------------------

resource "aws_bedrockagentcore_gateway_target" "ds_agent" {
  count = var.enable_gateway ? 1 : 0

  name               = "${local.name_prefix}-mcp-target"
  gateway_identifier = aws_bedrockagentcore_gateway.this[0].gateway_id
  description        = "DS Agent Runtime MCP endpoint (OAuth outbound via OIDC)"

  # MCP server target — Gateway performs tool discovery (tools/list) and aggregation
  target_configuration {
    mcp {
      mcp_server {
        # Runtime's MCP endpoint URL (JWT auth, stateless streamable-HTTP)
        endpoint     = "https://bedrock-agentcore.${var.aws_region}.amazonaws.com/runtimes/${urlencode(module.ds_agent_runtime.agent_runtime_arn)}/invocations?qualifier=DEFAULT"
        listing_mode = "DYNAMIC"
      }
    }
  }

  # Outbound auth: Gateway acquires its own OIDC JWT via client_credentials grant
  credential_provider_configuration {
    oauth {
      provider_arn = aws_bedrockagentcore_oauth2_credential_provider.gateway_oidc[0].credential_provider_arn
      grant_type   = "CLIENT_CREDENTIALS"
      scopes       = ["ds-agent"]
    }
  }
}

# -----------------------------------------------------------------------------
# IAM Role for Gateway
# -----------------------------------------------------------------------------

resource "aws_iam_role" "gateway_execution" {
  count = var.enable_gateway ? 1 : 0

  name = "${local.name_prefix}-gateway-execution-${var.environment}"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "bedrock-agentcore.amazonaws.com" }
      # F-5 confused-deputy guard: aws:SourceAccount pins this account (the baseline control).
      # aws:SourceArn is intentionally omitted — it is not confirmed that AgentCore populates
      # aws:SourceArn when assuming this role, and an unsatisfiable ArnLike would deny AssumeRole
      # and break the Gateway. Add SourceArn once AgentCore support is confirmed.
      Condition = {
        StringEquals = {
          "aws:SourceAccount" = data.aws_caller_identity.current.account_id
        }
      }
    }]
  })

  tags = merge(local.common_tags, {
    Component = "AgentCore-Gateway"
  })
}

resource "aws_iam_role_policy" "gateway_execution_policy" {
  count = var.enable_gateway ? 1 : 0

  name = "${local.name_prefix}-gateway-policy"
  role = aws_iam_role.gateway_execution[0].id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "InvokeRuntime"
        Effect = "Allow"
        Action = [
          "bedrock-agentcore:InvokeAgentRuntime",
          "bedrock-agentcore:InvokeAgentRuntimeCommand"
        ]
        Resource = [module.ds_agent_runtime.agent_runtime_arn]
      },
      {
        Sid    = "GetWorkloadAccessToken"
        Effect = "Allow"
        Action = [
          "bedrock-agentcore:GetWorkloadAccessToken",
          "bedrock-agentcore:GetWorkloadAccessTokenForJWT",
          "bedrock-agentcore:GetResourceOauth2Token"
        ]
        Resource = [
          "arn:aws:bedrock-agentcore:${var.aws_region}:${local.account_id}:workload-identity-directory/default",
          "arn:aws:bedrock-agentcore:${var.aws_region}:${local.account_id}:workload-identity-directory/default/*",
          "arn:aws:bedrock-agentcore:${var.aws_region}:${local.account_id}:token-vault/default",
          "arn:aws:bedrock-agentcore:${var.aws_region}:${local.account_id}:token-vault/default/*",
          aws_bedrockagentcore_oauth2_credential_provider.gateway_oidc[0].credential_provider_arn
        ]
      },
      {
        Sid    = "ReadOAuthCredentialSecret"
        Effect = "Allow"
        Action = ["secretsmanager:GetSecretValue"]
        Resource = [
          "arn:aws:secretsmanager:${var.aws_region}:${local.account_id}:secret:bedrock-agentcore-identity!default/oauth2/${aws_bedrockagentcore_oauth2_credential_provider.gateway_oidc[0].name}-*"
        ]
      }
    ]
  })
}
