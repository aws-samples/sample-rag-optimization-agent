# =============================================================================
# AgentCore Runtime — MCP Server Deployment
# =============================================================================

module "ds_agent_runtime" {
  source = "./modules/bedrock-agentcore-runtime"

  agent_runtime_name = "ds_agent"
  description        = "DS Agent — Automated RAG optimization pipeline"
  role_arn           = var.execution_role_arn
  container_uri      = local.container_uri
  region             = var.aws_region

  # MCP protocol — Quick Suite connects via this
  server_protocol = "MCP"

  # PUBLIC network — v2 switches to VPC for Aurora private access
  network_mode = "PUBLIC"

  # Lifecycle: keep container alive for long-running optimization (2-6h).
  # max_lifetime = absolute ceiling — the session dies here regardless of activity.
  # idle_runtime_session_timeout = max gap between EXTERNAL inbound requests.
  # Only external requests reset this timer; in-container work (a background
  # optimization thread, a localhost self-ping) does not. So this must exceed the
  # longest expected gap between get_status() polls, not the job duration.
  idle_runtime_session_timeout = 21600 # 6 hours
  max_lifetime                 = 28800 # 8 hours (AgentCore platform max)

  # JWT auth — required for Gateway + Quick Suite MCP connection
  # Only the Gateway-dedicated client is allowed to call the Runtime directly.
  # Quick Suite's JWT goes through the Gateway, which uses its own token for outbound.
  enable_custom_jwt_authorizer = var.enable_jwt_auth
  jwt_discovery_url            = var.enable_jwt_auth ? local.oidc_discovery_url : ""
  jwt_allowed_clients          = var.enable_jwt_auth ? [var.gateway_client_id] : []
  jwt_allowed_audience         = var.enable_jwt_auth ? var.oidc_allowed_audience : []

  # Create endpoint for external access
  create_endpoint = true
  endpoint_name   = "ds_agent_endpoint"

  # Logging
  enable_log_delivery       = true
  enable_usage_log_delivery = true
  log_retention_days        = var.runtime_log_retention_days
  kms_key_arn               = aws_kms_key.ds_agent.arn

  # Environment variables injected into the container
  environment_variables = {
    AWS_REGION                               = var.aws_region
    AWS_DEFAULT_REGION                       = var.aws_region
    LOG_LEVEL                                = var.log_level
    DS_S3_BUCKET                             = aws_s3_bucket.ds_agent.id
    S3_BUCKET_NAME                           = aws_s3_bucket.ds_agent.id
    BEDROCK_KB_S3_BUCKET                     = aws_s3_bucket.ds_agent.id
    BEDROCK_KB_S3_PREFIX                     = local.data_source_prefix
    BEDROCK_KB_ROLE_ARN                      = aws_iam_role.kb_execution.arn
    BEDROCK_KB_AURORA_CLUSTER_ARN            = aws_rds_cluster.ds_agent.arn
    BEDROCK_KB_AURORA_CREDENTIALS_SECRET_ARN = aws_secretsmanager_secret.aurora.arn
    BEDROCK_KB_AURORA_DATABASE_NAME          = "ds_agent"
    BEDROCK_KB_AURORA_TABLE_NAME             = "bedrock_integration.bedrock_kb_vectors"
    BEDROCK_EVAL_ROLE_ARN                    = aws_iam_role.eval_execution.arn
    DS_MAX_EXPERIMENTS                       = tostring(var.max_experiments)
    DS_PLATEAU_WINDOW                        = "8"
    DS_DSPY_MODE                             = "end_only"
    DS_DATA_SOURCE                           = var.data_source
    DS_GROUND_TRUTH                          = var.ground_truth
    FASTMCP_STATELESS_HTTP                   = "true"
    FASTMCP_JSON_RESPONSE                    = "true"
    DS_AGENT_MODE                            = "mcp"
    # Fargate optimization offload — set when optimize_vpc_id is configured
    DS_OPTIMIZE_CLUSTER                      = aws_ecs_cluster.optimize.arn
    DS_OPTIMIZE_TASK_DEF                     = "ds-agent-optimize"
    DS_OPTIMIZE_SUBNETS                      = join(",", local.optimize_subnets)
    DS_OPTIMIZE_SG                           = length(aws_security_group.optimize) > 0 ? aws_security_group.optimize[0].id : ""
    DS_OPTIMIZE_CONTAINER                    = "ds-agent-optimize"
    DS_OPTIMIZE_ASSIGN_PUBLIC_IP             = local.optimize_assign_public_ip
  }

  tags = merge(local.common_tags, {
    Component = "AgentCore-Runtime"
  })
}
