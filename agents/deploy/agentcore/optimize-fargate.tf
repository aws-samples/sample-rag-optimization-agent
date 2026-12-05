# =============================================================================
# Fargate Optimization Task — Long-Running Phase 3 Offload
# =============================================================================
# Runs the optimization loop (2-6h) as a standalone Fargate task.
# The AgentCore MCP server launches this via ecs:RunTask and polls status.
#
# Architecture:
#   Quick Suite → AgentCore (MCP) → /optimize → ecs:RunTask → Fargate Task
#                                   /status  ← ecs:DescribeTasks + S3
#
# Uses the same Docker image as AgentCore but with a different command:
#   python -m shared.optimize_cli --session-id X --s3-bucket Y --region Z
# =============================================================================

# -----------------------------------------------------------------------------
# ECS Cluster (shared — one per environment)
# -----------------------------------------------------------------------------

resource "aws_ecs_cluster" "optimize" {
  name = "${local.name_prefix}-optimize-${var.environment}"

  # CKV_AWS_224: send ECS Exec (execute-command) session logs to an encrypted
  # CloudWatch log group instead of the default (unencrypted, unmanaged) config.
  configuration {
    execute_command_configuration {
      kms_key_id = aws_kms_key.ds_agent.arn
      logging    = "OVERRIDE"

      log_configuration {
        cloud_watch_encryption_enabled = true
        cloud_watch_log_group_name     = aws_cloudwatch_log_group.optimize_exec.name
      }
    }
  }

  setting {
    name  = "containerInsights"
    value = "enabled"
  }

  tags = merge(local.common_tags, {
    Component = "Fargate-Optimize"
  })
}

# -----------------------------------------------------------------------------
# CloudWatch Log Group
# -----------------------------------------------------------------------------

resource "aws_cloudwatch_log_group" "optimize" {
  # CKV_AWS_338: retain one year. In-place attribute change, no resource replacement.
  name              = "/ecs/${local.name_prefix}-optimize"
  retention_in_days = 365
  kms_key_id        = aws_kms_key.ds_agent.arn

  tags = merge(local.common_tags, {
    Component = "Fargate-Optimize"
  })
}

# Encrypted log group for ECS Exec (execute-command) session logs — CKV_AWS_224.
resource "aws_cloudwatch_log_group" "optimize_exec" {
  # CKV_AWS_338: retain one year. In-place attribute change, no resource replacement.
  name              = "/ecs/${local.name_prefix}-optimize-exec"
  retention_in_days = 365
  kms_key_id        = aws_kms_key.ds_agent.arn

  tags = merge(local.common_tags, {
    Component = "Fargate-Optimize"
  })
}

# -----------------------------------------------------------------------------
# IAM — Task Execution Role (ECR pull + CloudWatch logs)
# -----------------------------------------------------------------------------

resource "aws_iam_role" "optimize_execution" {
  name = "${local.name_prefix}-optimize-execution-${var.environment}"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      # Confused-deputy guard: only ECS in this account may assume the role.
      Condition = {
        StringEquals = { "aws:SourceAccount" = var.aws_account_id }
      }
    }]
  })

  tags = local.common_tags
}

resource "aws_iam_role_policy" "optimize_execution_policy" {
  name = "${local.name_prefix}-optimize-execution-policy"
  role = aws_iam_role.optimize_execution.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "EcrPull"
        Effect = "Allow"
        Action = [
          "ecr:GetDownloadUrlForLayer",
          "ecr:BatchGetImage",
          "ecr:BatchCheckLayerAvailability"
        ]
        Resource = [
          "arn:aws:ecr:${var.aws_region}:${var.aws_account_id}:repository/${var.ecr_repository_name}"
        ]
      },
      {
        # Resource "*" required: ecr:GetAuthorizationToken does not support
        # resource-level permissions (AWS-documented). Cannot be scoped.
        Sid      = "EcrAuth"
        Effect   = "Allow"
        Action   = ["ecr:GetAuthorizationToken"]
        Resource = ["*"]
      },
      {
        Sid    = "CloudWatchLogs"
        Effect = "Allow"
        Action = [
          "logs:CreateLogStream",
          "logs:PutLogEvents"
        ]
        Resource = ["${aws_cloudwatch_log_group.optimize.arn}:*"]
      }
    ]
  })
}

# -----------------------------------------------------------------------------
# IAM — Task Role (what the running container can do)
# Same permissions as the AgentCore execution role: Bedrock, S3, KB, Aurora
# -----------------------------------------------------------------------------

resource "aws_iam_role" "optimize_task" {
  name = "${local.name_prefix}-optimize-task-${var.environment}"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      # Confused-deputy guard: only ECS in this account may assume the role.
      Condition = {
        StringEquals = { "aws:SourceAccount" = var.aws_account_id }
      }
    }]
  })

  tags = local.common_tags
}

resource "aws_iam_role_policy" "optimize_task_policy" {
  name = "${local.name_prefix}-optimize-task-policy"
  role = aws_iam_role.optimize_task.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "S3ReadWrite"
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
          "s3:ListBucket"
        ]
        Resource = [
          aws_s3_bucket.ds_agent.arn,
          "${aws_s3_bucket.ds_agent.arn}/*"
        ]
      },
      {
        Sid    = "BedrockKnowledgeBase"
        Effect = "Allow"
        Action = [
          "bedrock:CreateKnowledgeBase",
          "bedrock:UpdateKnowledgeBase",
          "bedrock:DeleteKnowledgeBase",
          "bedrock:GetKnowledgeBase",
          "bedrock:ListKnowledgeBases",
          "bedrock:AssociateAgentKnowledgeBase",
          "bedrock:CreateDataSource",
          "bedrock:UpdateDataSource",
          "bedrock:DeleteDataSource",
          "bedrock:GetDataSource",
          "bedrock:StartIngestionJob",
          "bedrock:GetIngestionJob",
          "bedrock:ListIngestionJobs",
          "bedrock:Retrieve",
          "bedrock:RetrieveAndGenerate"
        ]
        Resource = [
          "arn:aws:bedrock:${var.aws_region}:${var.aws_account_id}:knowledge-base/*",
          "arn:aws:bedrock:${var.aws_region}:${var.aws_account_id}:data-source/*"
        ]
      },
      {
        # Resource "*" retained deliberately (IAM least-privilege exception): the
        # optimizer tests arbitrary Bedrock foundation models / inference
        # profiles at runtime, so a fixed model-ARN allowlist would break the
        # optimization loop. Actions are bounded to Bedrock
        # invoke/converse/inference-profile reads.
        Sid    = "BedrockInvokeModel"
        Effect = "Allow"
        Action = [
          "bedrock:InvokeModel",
          "bedrock:InvokeModelWithResponseStream",
          "bedrock:CountTokens",
          "bedrock:CreateEvaluationJob",
          "bedrock:GetEvaluationJob",
          "bedrock:ListEvaluationJobs",
          "bedrock:StopEvaluationJob",
          "bedrock:GetInferenceProfile",
          "bedrock:ListInferenceProfiles"
        ]
        Resource = ["*"]
      },
      # A separate "BedrockEvaluation" statement used to sit here granting
      # CreateEvaluationJob / GetEvaluationJob / ListEvaluationJobs /
      # StopEvaluationJob on Resource "*". All four are already granted by
      # BedrockInvokeModel above, same Effect and same Resource, so it was a
      # duplicate that cost an extra wildcard finding and no permission.
      {
        Sid    = "AuroraDataAPI"
        Effect = "Allow"
        Action = [
          "rds-data:ExecuteStatement",
          "rds-data:BatchExecuteStatement",
          "rds:DescribeDBClusters"
        ]
        Resource = [aws_rds_cluster.ds_agent.arn]
      },
      {
        Sid      = "SecretsManager"
        Effect   = "Allow"
        Action   = ["secretsmanager:GetSecretValue"]
        Resource = [aws_secretsmanager_secret.aurora.arn]
      },
      {
        # Required to decrypt the CMK-encrypted Aurora secret (CKV_AWS_149).
        # Scoped to the DS Agent CMK only. Without this the optimize task's
        # secret read (materialization) fails at runtime.
        Sid      = "AuroraSecretCmkDecrypt"
        Effect   = "Allow"
        Action   = ["kms:Decrypt", "kms:GenerateDataKey"]
        Resource = [aws_kms_key.ds_agent.arn]
      },
      {
        Sid    = "PassRoleForKB"
        Effect = "Allow"
        Action = ["iam:PassRole"]
        Resource = [
          aws_iam_role.kb_execution.arn,
          aws_iam_role.eval_execution.arn
        ]
      }
    ]
  })
}

# -----------------------------------------------------------------------------
# Security Group — egress-only (HTTPS to Bedrock, S3, ECR)
# -----------------------------------------------------------------------------

# Auto-discover the default VPC if optimize_vpc_id is not explicitly set
data "aws_vpc" "default" {
  count   = var.optimize_vpc_id == "" ? 1 : 0
  default = true
}

data "aws_subnets" "default" {
  count = var.optimize_vpc_id == "" ? 1 : 0
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default[0].id]
  }
  filter {
    name   = "default-for-az"
    values = ["true"]
  }
}

locals {
  # Use explicit VPC/subnets if provided, otherwise fall back to default VPC
  optimize_vpc_id  = var.optimize_vpc_id != "" ? var.optimize_vpc_id : (length(data.aws_vpc.default) > 0 ? data.aws_vpc.default[0].id : "")
  optimize_subnets = length(var.optimize_subnet_ids) > 0 ? var.optimize_subnet_ids : (length(data.aws_subnets.default) > 0 ? data.aws_subnets.default[0].ids : [])
  # Public IP needed when using public subnets (default VPC); disabled for private subnets
  optimize_assign_public_ip = var.optimize_vpc_id == "" ? "ENABLED" : "DISABLED"
}

resource "aws_security_group" "optimize" {
  count = local.optimize_vpc_id != "" ? 1 : 0

  name_prefix = "${local.name_prefix}-optimize-"
  description = "DS Agent Fargate optimization task - egress only"
  vpc_id      = local.optimize_vpc_id

  # No ingress rules — task doesn't receive traffic

  egress {
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
    description = "HTTPS to AWS services (Bedrock, S3, ECR, CloudWatch)"
  }

  tags = merge(local.common_tags, {
    Name      = "${local.name_prefix}-optimize-sg"
    Component = "Fargate-Optimize"
  })

  lifecycle {
    create_before_destroy = true
  }
}

# -----------------------------------------------------------------------------
# ECS Task Definition — same image, different command
# -----------------------------------------------------------------------------

resource "aws_ecs_task_definition" "optimize" {
  family                   = "${local.name_prefix}-optimize"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = var.optimize_cpu
  memory                   = var.optimize_memory
  execution_role_arn       = aws_iam_role.optimize_execution.arn
  task_role_arn            = aws_iam_role.optimize_task.arn

  # Match the Docker image platform (built as linux/arm64)
  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "ARM64"
  }

  container_definitions = jsonencode([
    {
      name  = "ds-agent-optimize"
      image = local.container_uri

      # Default command — overridden at RunTask time with session-specific args
      command = ["python", "-m", "shared.optimize_cli", "--help"]

      environment = [
        # Unbuffered stdout so early logs flush and survive a crash — without this a
        # startup failure leaves an empty CloudWatch stream and is undiagnosable.
        { name = "PYTHONUNBUFFERED", value = "1" },
        { name = "AWS_REGION", value = var.aws_region },
        { name = "AWS_DEFAULT_REGION", value = var.aws_region },
        { name = "DS_S3_BUCKET", value = aws_s3_bucket.ds_agent.id },
        { name = "LOG_LEVEL", value = var.log_level },
        { name = "BEDROCK_KB_S3_BUCKET", value = aws_s3_bucket.ds_agent.id },
        { name = "BEDROCK_KB_S3_PREFIX", value = local.data_source_prefix },
        { name = "BEDROCK_KB_ROLE_ARN", value = aws_iam_role.kb_execution.arn },
        { name = "BEDROCK_KB_AURORA_CLUSTER_ARN", value = aws_rds_cluster.ds_agent.arn },
        { name = "BEDROCK_KB_AURORA_CREDENTIALS_SECRET_ARN", value = aws_secretsmanager_secret.aurora.arn },
        { name = "BEDROCK_KB_AURORA_DATABASE_NAME", value = "ds_agent" },
        { name = "BEDROCK_KB_AURORA_TABLE_NAME", value = "bedrock_integration.bedrock_kb_vectors" },
        { name = "BEDROCK_EVAL_ROLE_ARN", value = aws_iam_role.eval_execution.arn },
        { name = "DS_MAX_EXPERIMENTS", value = tostring(var.max_experiments) },
        { name = "DS_PLATEAU_WINDOW", value = "8" },
        { name = "DS_DSPY_MODE", value = "end_only" },
        { name = "DS_DSPY_COPRO_BREADTH", value = tostring(var.dspy_copro_breadth) },
        { name = "DS_DSPY_COPRO_DEPTH", value = tostring(var.dspy_copro_depth) },
      ]

      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.optimize.name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = "optimize"
        }
      }

      essential = true
    }
  ])

  tags = merge(local.common_tags, {
    Component = "Fargate-Optimize"
  })
}

# -----------------------------------------------------------------------------
# Variables for Fargate optimization
# -----------------------------------------------------------------------------

variable "optimize_vpc_id" {
  type        = string
  description = "VPC ID for Fargate optimization tasks (must have NAT gateway for AWS API access)"
  default     = ""
}

variable "optimize_subnet_ids" {
  type        = list(string)
  description = "Private subnet IDs for Fargate tasks (must route to NAT gateway)"
  default     = []
}

variable "optimize_cpu" {
  type        = number
  description = "CPU units for optimization Fargate task (1024 = 1 vCPU)"
  default     = 2048
}

variable "optimize_memory" {
  type        = number
  description = "Memory (MiB) for optimization Fargate task"
  default     = 8192
}

# -----------------------------------------------------------------------------
# Outputs — used by AgentCore env vars to discover Fargate resources
# -----------------------------------------------------------------------------

output "optimize_cluster_arn" {
  description = "ECS cluster ARN for optimization tasks"
  value       = aws_ecs_cluster.optimize.arn
}

output "optimize_task_definition_arn" {
  description = "Task definition ARN for optimization"
  value       = aws_ecs_task_definition.optimize.arn
}

output "optimize_security_group_id" {
  description = "Security group ID for optimization tasks"
  value       = length(aws_security_group.optimize) > 0 ? aws_security_group.optimize[0].id : ""
}

output "optimize_subnet_ids" {
  description = "Subnet IDs used for optimization tasks"
  value       = local.optimize_subnets
}

output "optimize_assign_public_ip" {
  description = "Whether Fargate tasks get a public IP (ENABLED for default VPC, DISABLED for private subnets)"
  value       = local.optimize_assign_public_ip
}
