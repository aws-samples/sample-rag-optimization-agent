# =============================================================================
# S3 Bucket — Pipeline Data, Sessions, Documents
# =============================================================================

resource "aws_s3_bucket" "ds_agent" {
  bucket        = "${local.name_prefix}-${var.aws_account_id}-${var.aws_region}"
  force_destroy = false

  tags = merge(local.common_tags, {
    Name = "${local.name_prefix}-${var.aws_account_id}-${var.aws_region}"
  })
}

resource "aws_s3_bucket_public_access_block" "ds_agent" {
  bucket = aws_s3_bucket.ds_agent.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "ds_agent" {
  bucket = aws_s3_bucket.ds_agent.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "ds_agent" {
  bucket = aws_s3_bucket.ds_agent.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

# Access logging bucket
resource "aws_s3_bucket" "logging" {
  bucket        = "${local.name_prefix}-logs-${var.aws_account_id}-${var.aws_region}"
  force_destroy = false
  tags          = local.common_tags
}

resource "aws_s3_bucket_public_access_block" "logging" {
  bucket = aws_s3_bucket.logging.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "logging" {
  bucket = aws_s3_bucket.logging.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_logging" "ds_agent" {
  bucket        = aws_s3_bucket.ds_agent.id
  target_bucket = aws_s3_bucket.logging.id
  target_prefix = "access-logs/"
}

# Logging bucket encryption. SSE-S3 (AES256), not the CMK: S3 server-access-log
# delivery cannot write to a CMK-encrypted target without extra key grants.
resource "aws_s3_bucket_server_side_encryption_configuration" "logging" {
  bucket = aws_s3_bucket.logging.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

# Deny any non-TLS access to the data bucket.
resource "aws_s3_bucket_policy" "ds_agent" {
  bucket = aws_s3_bucket.ds_agent.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "DenyInsecureTransport"
      Effect    = "Deny"
      Principal = "*"
      Action    = "s3:*"
      Resource = [
        aws_s3_bucket.ds_agent.arn,
        "${aws_s3_bucket.ds_agent.arn}/*",
      ]
      Condition = {
        Bool = { "aws:SecureTransport" = "false" }
      }
    }]
  })
}

# Expire old noncurrent versions and clean up abandoned multipart uploads.
# Current objects are never expired.
resource "aws_s3_bucket_lifecycle_configuration" "ds_agent" {
  bucket = aws_s3_bucket.ds_agent.id

  rule {
    id     = "expire-noncurrent-and-abort-mpu"
    status = "Enabled"

    filter {}

    noncurrent_version_expiration {
      noncurrent_days = 30
    }

    abort_incomplete_multipart_upload {
      days_after_initiation = 7
    }
  }
}
