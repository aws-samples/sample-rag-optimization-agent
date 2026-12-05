# =============================================================================
# KMS — Encryption keys for DS Agent resources
# =============================================================================

resource "aws_kms_key" "ds_agent" {
  description             = "DS Agent encryption key for logs, secrets, and data"
  deletion_window_in_days = 7
  enable_key_rotation     = true

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid       = "AllowAccountRoot"
        Effect    = "Allow"
        Principal = { AWS = "arn:aws:iam::${var.aws_account_id}:root" }
        Action    = "kms:*"
        Resource  = "*"
      },
      {
        Sid       = "AllowCloudWatchLogs"
        Effect    = "Allow"
        Principal = { Service = "logs.${var.aws_region}.amazonaws.com" }
        Action = [
          "kms:Encrypt",
          "kms:Decrypt",
          "kms:ReEncrypt*",
          "kms:GenerateDataKey*"
        ]
        Resource = "*"
        # Confined to this account's log groups (confused-deputy prevention). The
        # kms:EncryptionContext:aws:logs:arn key is the form CloudWatch Logs reliably
        # populates on KMS calls (aws:SourceArn is not), per the CloudWatch Logs KMS docs.
        # StringLike (not ArnLike): kms:EncryptionContext:* is a String-typed condition
        # key, not an ARN-typed one (IAM Access Analyzer TYPE_MISMATCH).
        Condition = {
          StringLike = {
            "kms:EncryptionContext:aws:logs:arn" = "arn:aws:logs:${var.aws_region}:${var.aws_account_id}:log-group:*"
          }
        }
      },
      {
        # kms:DescribeKey does not support the kms:EncryptionContext condition key, so it
        # sits in its own statement rather than silently ignoring the condition (IAM
        # Access Analyzer UNSUPPORTED_ACTION_FOR_CONDITION_KEY). DescribeKey returns only
        # key metadata to the CloudWatch Logs service principal.
        Sid       = "AllowCloudWatchLogsDescribeKey"
        Effect    = "Allow"
        Principal = { Service = "logs.${var.aws_region}.amazonaws.com" }
        Action    = "kms:DescribeKey"
        Resource  = "*"
      }
    ]
  })

  tags = local.common_tags
}

resource "aws_kms_alias" "ds_agent" {
  name          = "alias/${local.name_prefix}-${var.environment}"
  target_key_id = aws_kms_key.ds_agent.key_id
}
