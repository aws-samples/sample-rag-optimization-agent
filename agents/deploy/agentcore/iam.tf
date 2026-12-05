# =============================================================================
# IAM Roles — KB Execution + Eval Execution
# =============================================================================
# These roles are ASSUMED BY BEDROCK (not the container). They grant Bedrock
# permission to access Aurora, S3, and invoke models during KB operations.

# -----------------------------------------------------------------------------
# KB Execution Role — assumed by Bedrock for KB ingestion
# -----------------------------------------------------------------------------

resource "aws_iam_role" "kb_execution" {
  name = "${local.name_prefix}-kb-execution-${var.environment}"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "bedrock.amazonaws.com" }
      Condition = {
        StringEquals = {
          "aws:SourceAccount" = data.aws_caller_identity.current.account_id
        }
        ArnLike = {
          "aws:SourceArn" = "arn:aws:bedrock:${var.aws_region}:${data.aws_caller_identity.current.account_id}:knowledge-base/*"
        }
      }
    }]
  })

  tags = local.common_tags
}

resource "aws_iam_role_policy" "kb_execution_policy" {
  name = "${local.name_prefix}-kb-policy"
  role = aws_iam_role.kb_execution.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "S3ReadWriteAccess"
        Effect = "Allow"
        Action = ["s3:GetObject", "s3:PutObject", "s3:ListBucket", "s3:DeleteObject"]
        Resource = [
          aws_s3_bucket.ds_agent.arn,
          "${aws_s3_bucket.ds_agent.arn}/*"
        ]
      },
      {
        Sid    = "BedrockInvokeModel"
        Effect = "Allow"
        Action = ["bedrock:InvokeModel"]
        Resource = [
          "arn:aws:bedrock:${var.aws_region}::foundation-model/*",
          "arn:aws:bedrock:${var.aws_region}:${var.aws_account_id}:inference-profile/*"
        ]
      },
      {
        Sid    = "AuroraAccess"
        Effect = "Allow"
        Action = [
          "rds-data:ExecuteStatement",
          "rds-data:BatchExecuteStatement",
          "rds:DescribeDBClusters"
        ]
        Resource = [aws_rds_cluster.ds_agent.arn]
      },
      {
        Sid      = "SecretsManagerAccess"
        Effect   = "Allow"
        Action   = ["secretsmanager:GetSecretValue"]
        Resource = [aws_secretsmanager_secret.aurora.arn]
      },
      {
        # Required so this role can decrypt the CMK-encrypted Aurora secret
        # (CKV_AWS_149). Scoped to the DS Agent CMK only. Without this the
        # Bedrock KB fails to read the secret / connect to Aurora at runtime.
        Sid      = "AuroraSecretCmkDecrypt"
        Effect   = "Allow"
        Action   = ["kms:Decrypt", "kms:GenerateDataKey"]
        Resource = [aws_kms_key.ds_agent.arn]
      }
    ]
  })
}

# -----------------------------------------------------------------------------
# Eval Execution Role — assumed by Bedrock for evaluation jobs
# -----------------------------------------------------------------------------

resource "aws_iam_role" "eval_execution" {
  name = "${local.name_prefix}-eval-execution-${var.environment}"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "bedrock.amazonaws.com" }
      Condition = {
        StringEquals = {
          "aws:SourceAccount" = data.aws_caller_identity.current.account_id
        }
        ArnLike = {
          "aws:SourceArn" = "arn:aws:bedrock:${var.aws_region}:${data.aws_caller_identity.current.account_id}:evaluation-job/*"
        }
      }
    }]
  })

  tags = local.common_tags
}

resource "aws_iam_role_policy" "eval_execution_policy" {
  name = "${local.name_prefix}-eval-policy"
  role = aws_iam_role.eval_execution.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "S3ReadWriteAccess"
        Effect = "Allow"
        Action = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"]
        Resource = [
          aws_s3_bucket.ds_agent.arn,
          "${aws_s3_bucket.ds_agent.arn}/*"
        ]
      },
      {
        # Resource "*" retained (deliberate IAM least-privilege exception): evaluation
        # jobs invoke arbitrary generator/judge models chosen at runtime, so a fixed
        # model-ARN allowlist would break evaluation.
        Sid      = "BedrockInvokeModel"
        Effect   = "Allow"
        Action   = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream", "bedrock:GetInferenceProfile"]
        Resource = ["*"]
      }
    ]
  })
}

# -----------------------------------------------------------------------------
# Quick Suite Invocation Role — assumed by QuickSight to invoke AgentCore
# -----------------------------------------------------------------------------

resource "aws_iam_role" "quicksuite_invocation" {
  name = "${local.name_prefix}-quicksuite-invocation-${var.environment}"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "quicksight.amazonaws.com" }
      # F-5 confused-deputy guard: aws:SourceAccount pins this account. aws:SourceArn is
      # intentionally omitted — QuickSight / Quick Suite is not confirmed to populate
      # aws:SourceArn on this AssumeRole call, and an unsatisfiable condition would break
      # invocation. SourceAccount already blocks the cross-account deputy; add SourceArn
      # once QuickSight support is confirmed.
      Condition = {
        StringEquals = {
          "aws:SourceAccount" = data.aws_caller_identity.current.account_id
        }
      }
    }]
  })

  tags = local.common_tags
}

resource "aws_iam_role_policy" "quicksuite_invocation_policy" {
  name = "${local.name_prefix}-quicksuite-invoke-policy"
  role = aws_iam_role.quicksuite_invocation.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "InvokeAgentRuntime"
        Effect = "Allow"
        Action = [
          "bedrock-agentcore:InvokeAgentRuntime",
          "bedrock-agentcore:InvokeAgentRuntimeCommand"
        ]
        Resource = [module.ds_agent_runtime.agent_runtime_arn]
      }
    ]
  })
}

# -----------------------------------------------------------------------------
# AgentCore Fargate Launch Policy — allows MCP server to launch optimization tasks
# Attached to the AgentCore execution role (passed as var.execution_role_arn)
# -----------------------------------------------------------------------------

resource "aws_iam_role_policy" "agentcore_fargate_launch" {
  name = "${local.name_prefix}-fargate-launch-${var.environment}"
  role = element(split("/", var.execution_role_arn), length(split("/", var.execution_role_arn)) - 1)

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "EcsRunTask"
        Effect   = "Allow"
        Action   = ["ecs:RunTask"]
        Resource = ["arn:aws:ecs:${var.aws_region}:${var.aws_account_id}:task-definition/ds-agent-optimize:*"]
        Condition = {
          ArnEquals = {
            "ecs:cluster" = aws_ecs_cluster.optimize.arn
          }
        }
      },
      {
        Sid    = "EcsDescribeTasks"
        Effect = "Allow"
        Action = ["ecs:DescribeTasks"]
        # Resource must be "*" — DescribeTasks requires task ARN which is unknown
        # until after RunTask returns. Condition restricts to our cluster only.
        Resource = ["*"]
        Condition = {
          ArnEquals = {
            "ecs:cluster" = aws_ecs_cluster.optimize.arn
          }
        }
      },
      {
        Sid    = "PassRoleForFargate"
        Effect = "Allow"
        Action = ["iam:PassRole"]
        Resource = [
          aws_iam_role.optimize_execution.arn,
          aws_iam_role.optimize_task.arn
        ]
      },
      {
        # The batch judge uses CountTokens to bound its token usage. The in-container
        # baseline judge runs under this runtime role, so it needs CountTokens too —
        # granted here via Terraform rather than as an external prerequisite.
        Sid      = "BedrockCountTokens"
        Effect   = "Allow"
        Action   = ["bedrock:CountTokens"]
        Resource = ["*"]
      },
      {
        # On a judge failure, the circuit breaker stops the sibling split's still-running
        # evaluation jobs rather than leaving them to run to completion. The in-container
        # baseline judge runs under this runtime role, so it needs StopEvaluationJob too.
        Sid      = "BedrockStopEvaluationJob"
        Effect   = "Allow"
        Action   = ["bedrock:StopEvaluationJob"]
        Resource = ["arn:aws:bedrock:${var.aws_region}:${var.aws_account_id}:evaluation-job/*"]
      }
    ]
  })
}
