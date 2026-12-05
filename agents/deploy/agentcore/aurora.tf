# =============================================================================
# Aurora PostgreSQL Serverless v2 — pgvector for Bedrock KB
# =============================================================================

# Random password for Aurora master user
resource "random_password" "aurora" {
  length           = 32
  special          = true
  override_special = "!#$%&*()-_=+[]{}<>:?"
}

# Secrets Manager — Aurora credentials (used by Bedrock KB for RDS access)
resource "aws_secretsmanager_secret" "aurora" {
  name                    = "${local.name_prefix}-aurora-credentials-${var.environment}"
  description             = "Aurora PostgreSQL credentials for DS Agent Bedrock KB"
  recovery_window_in_days = 0

  # CKV_AWS_149: encrypt the secret with the customer-managed key. In-place
  # change (ARN unchanged). NOTE: reader roles (kb_execution, optimize_task)
  # are granted kms:Decrypt on this CMK in the SAME apply — without that grant
  # the KB / optimize secret read fails at runtime.
  kms_key_id = aws_kms_key.ds_agent.arn

  tags = local.common_tags
}

resource "aws_secretsmanager_secret_version" "aurora" {
  secret_id = aws_secretsmanager_secret.aurora.id
  secret_string = jsonencode({
    username = var.aurora_master_username
    password = random_password.aurora.result
    host     = aws_rds_cluster.ds_agent.endpoint
    port     = 5432
    dbname   = "ds_agent"
  })
}

# Security Group — allow inbound PostgreSQL from Bedrock service (VPC-internal)
resource "aws_security_group" "aurora" {
  name        = "${local.name_prefix}-aurora-${var.environment}"
  description = "Allow PostgreSQL access for DS Agent Aurora cluster"
  vpc_id      = var.vpc_id != null ? var.vpc_id : data.aws_vpc.aurora.id

  ingress {
    from_port   = 5432
    to_port     = 5432
    protocol    = "tcp"
    self        = true
    description = "PostgreSQL from within the same security group"
  }

  ingress {
    from_port   = 5432
    to_port     = 5432
    protocol    = "tcp"
    cidr_blocks = [var.vpc_cidr]
    description = "PostgreSQL from VPC (Bedrock KB service)"
  }

  # No egress. The cluster ENI never initiates outbound connections: pgvector bootstrap
  # arrives over the RDS Data API, the Bedrock Knowledge Base connects inbound on 5432,
  # and monitoring/logs/IAM-auth all travel the RDS service plane rather than this ENI.
  # Security groups are stateful, so replies to inbound connections flow without an
  # egress rule. This must be the explicit empty list, not an omitted block: `egress`
  # is Optional+Computed, so omitting it leaves the existing rule unmanaged in place.
  egress = []

  tags = merge(local.common_tags, {
    Name = "${local.name_prefix}-aurora-${var.environment}"
  })
}

# DB Subnet Group — uses default VPC subnets (or explicit var.aurora_subnet_ids)
data "aws_subnets" "aurora" {
  filter {
    name   = "vpc-id"
    values = [coalesce(var.vpc_id, data.aws_vpc.aurora.id)]
  }
}

data "aws_vpc" "aurora" {
  default = true
}

resource "aws_db_subnet_group" "aurora" {
  name       = "${local.name_prefix}-aurora-${var.environment}"
  subnet_ids = length(var.aurora_subnet_ids) > 0 ? var.aurora_subnet_ids : data.aws_subnets.aurora.ids

  tags = merge(local.common_tags, {
    Name = "${local.name_prefix}-aurora-${var.environment}"
  })
}

# Aurora Cluster — Serverless v2, PostgreSQL 15 with pgvector
resource "aws_rds_cluster" "ds_agent" {
  cluster_identifier = "${local.name_prefix}-${var.environment}"
  engine             = "aurora-postgresql"
  engine_mode        = "provisioned"
  engine_version     = "15.17"
  database_name      = "ds_agent"

  master_username = var.aurora_master_username
  master_password = random_password.aurora.result

  vpc_security_group_ids = [aws_security_group.aurora.id]
  db_subnet_group_name   = aws_db_subnet_group.aurora.name

  # Serverless v2 scaling
  serverlessv2_scaling_configuration {
    min_capacity = var.aurora_min_capacity
    max_capacity = var.aurora_max_capacity
  }

  enable_http_endpoint = true

  iam_database_authentication_enabled = true

  # checkov:skip=CKV_AWS_327: Dev KB cluster (ds-agent-dev) encrypted with the
  # AWS-managed aws/rds key. Switching to a CMK is ForceNew on aws_rds_cluster
  # (destroys the deployed cluster + pgvector data). Vectors are regenerable
  # from S3, but this is deferred to a snapshot->copy-with-CMK->restore migration
  # if this stack is promoted to a customer production deployment. See spec D2/VF2.
  storage_encrypted   = true
  deletion_protection = false # dev environment

  backup_retention_period = 7
  copy_tags_to_snapshot   = true

  skip_final_snapshot = true

  tags = merge(local.common_tags, {
    Name = "${local.name_prefix}-${var.environment}"
  })
}

# Aurora Instance — Serverless v2
resource "aws_rds_cluster_instance" "ds_agent" {
  identifier          = "${local.name_prefix}-instance-${var.environment}"
  cluster_identifier  = aws_rds_cluster.ds_agent.id
  instance_class      = "db.serverless"
  engine              = aws_rds_cluster.ds_agent.engine
  engine_version      = aws_rds_cluster.ds_agent.engine_version
  publicly_accessible = false

  # checkov:skip=CKV_AWS_354: Performance Insights is enabled and encrypted, but
  # with the AWS-managed aws/rds key — performance_insights_kms_key_id is left
  # unset on purpose. RDS forbids changing an existing instance's PI KMS key in
  # place (ModifyDBInstance returns InvalidParameterCombination: "You can't change
  # your Performance Insights KMS key"), so moving to a customer-managed CMK
  # requires an instance replace. Deferred to the same prod-promotion migration as
  # the cluster CMK (CKV_AWS_327, spec D2/VF2). Not an oversight.
  performance_insights_enabled = true

  tags = merge(local.common_tags, {
    Name = "${local.name_prefix}-instance-${var.environment}"
  })
}

# Wait for cluster to be available before running pgvector setup
resource "time_sleep" "wait_for_aurora" {
  depends_on      = [aws_rds_cluster_instance.ds_agent]
  create_duration = "30s"
}

# NOTE: pgvector extension + table schema are created automatically via Data API
# after Aurora cluster + instance are ready. No VPC connectivity needed.
resource "null_resource" "pgvector_setup" {
  depends_on = [time_sleep.wait_for_aurora, aws_secretsmanager_secret_version.aurora]

  triggers = {
    cluster_arn = aws_rds_cluster.ds_agent.arn
    secret_arn  = aws_secretsmanager_secret.aurora.arn
    table_name  = "bedrock_kb_vectors"
  }

  provisioner "local-exec" {
    command = "python3 ${path.module}/scripts/setup_pgvector_data_api.py --cluster-arn ${aws_rds_cluster.ds_agent.arn} --secret-arn ${aws_secretsmanager_secret.aurora.arn} --database ds_agent --region ${var.aws_region}"
  }
}
