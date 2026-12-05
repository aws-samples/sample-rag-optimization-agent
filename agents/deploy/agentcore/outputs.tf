# =============================================================================
# Outputs
# =============================================================================

output "s3_bucket_name" {
  description = "S3 bucket for pipeline data and sessions"
  value       = aws_s3_bucket.ds_agent.id
}

output "aurora_cluster_endpoint" {
  description = "Aurora cluster endpoint (for local testing)"
  value       = aws_rds_cluster.ds_agent.endpoint
}

output "aurora_cluster_arn" {
  description = "Aurora cluster ARN (for Bedrock KB rdsConfiguration)"
  value       = aws_rds_cluster.ds_agent.arn
}

output "aurora_secret_arn" {
  description = "Secrets Manager ARN (for Bedrock KB credentialsSecretArn)"
  value       = aws_secretsmanager_secret.aurora.arn
}

output "kb_role_arn" {
  description = "IAM role ARN for Bedrock KB ingestion"
  value       = aws_iam_role.kb_execution.arn
}

output "eval_role_arn" {
  description = "IAM role ARN for Bedrock evaluations"
  value       = aws_iam_role.eval_execution.arn
}

output "runtime_id" {
  description = "AgentCore runtime ID"
  value       = module.ds_agent_runtime.agent_runtime_id
}

output "runtime_endpoint_url" {
  description = "AgentCore runtime endpoint URL (for Quick Suite MCP connector)"
  value       = module.ds_agent_runtime.endpoint_arn
}

output "quicksuite_role_arn" {
  description = "IAM role ARN for Quick Suite to invoke AgentCore runtime"
  value       = aws_iam_role.quicksuite_invocation.arn
}

output "deployed_image_tag" {
  description = "Image tag currently deployed. Pass this back as image_tag on any apply that should not change the image."
  value       = var.image_tag
}

output "deployed_container_uri" {
  description = "Full ECR URI the runtime and the optimize task definition are running"
  value       = local.container_uri
}

# -----------------------------------------------------------------------------
# Gateway Outputs (when enabled)
# -----------------------------------------------------------------------------

output "gateway_id" {
  description = "AgentCore Gateway ID (for Quick Suite MCP connector URL)"
  value       = var.enable_gateway ? aws_bedrockagentcore_gateway.this[0].gateway_id : null
}

output "gateway_endpoint_url" {
  description = "Gateway MCP endpoint URL (configure this in Quick Suite MCP connector)"
  value       = var.enable_gateway ? aws_bedrockagentcore_gateway.this[0].gateway_url : null
}

output "oidc_discovery_url" {
  description = "OIDC OIDC discovery URL (for reference)"
  value       = local.oidc_discovery_url
}

output "oidc_token_url" {
  description = "OIDC token endpoint URL (for Quick Suite connector config)"
  value       = local.oidc_token_url
}
