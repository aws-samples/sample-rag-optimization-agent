#!/usr/bin/env python3
"""Setup pgvector extension and table for Bedrock KB on Aurora PostgreSQL via Data API.

Uses the RDS Data API (rds-data) instead of direct psycopg2 connection.
Works from any machine with AWS credentials — no VPC connectivity needed.

Idempotent — safe to run multiple times. Creates:
  1. pgvector extension
  2. bedrock_integration schema
  3. bedrock_kb_vectors table with correct schema for Bedrock KB RDS integration
  4. HNSW index for vector cosine similarity search
  5. GIN index on text column for full-text search (required by Bedrock KB)

Requires: boto3 (standard AWS SDK, no psycopg2 needed)

Usage:
  python3 setup_pgvector_data_api.py \
    --cluster-arn arn:aws:rds:us-east-1:ACCOUNT:cluster:ds-agent-dev \
    --secret-arn arn:aws:secretsmanager:us-east-1:ACCOUNT:secret:ds-agent-aurora-credentials-dev-XXXXX \
    --database ds_agent \
    --region us-east-1

Or via environment variables:
  AURORA_CLUSTER_ARN, AURORA_SECRET_ARN, AURORA_DATABASE, AWS_REGION
"""

import argparse
import os
import re
import sys

import boto3


# Allowed characters for schema/table names (prevent SQL injection)
_IDENTIFIER_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,62}$")


def _validate_identifier(name: str, label: str) -> None:
    """Validate a SQL identifier against a strict allowlist pattern."""
    if not _IDENTIFIER_RE.match(name):
        print(f"ERROR: Invalid {label}: '{name}'. Must match [a-zA-Z_][a-zA-Z0-9_]{{0,62}}")
        sys.exit(1)


def _quote_identifier(name: str) -> str:
    """Quote a SQL identifier using PostgreSQL double-quote escaping.

    Escapes embedded double quotes by doubling them, then wraps in double quotes.
    Combined with _validate_identifier(), this provides defense-in-depth against
    SQL injection: validation rejects anything outside [a-zA-Z_][a-zA-Z0-9_]*,
    and quoting neutralizes any residual special characters.
    """
    return '"' + name.replace('"', '""') + '"'


def execute_sql(client, cluster_arn: str, secret_arn: str, database: str, sql: str) -> dict:
    """Execute a SQL statement via RDS Data API."""
    try:
        return client.execute_statement(
            resourceArn=cluster_arn,
            secretArn=secret_arn,
            database=database,
            sql=sql,
        )
    except Exception as e:
        print(f"ERROR executing SQL: {e}")
        print(f"  Statement: {sql[:200]}")
        raise


def main():
    parser = argparse.ArgumentParser(description="Setup pgvector via RDS Data API")
    parser.add_argument("--cluster-arn", default=os.environ.get("AURORA_CLUSTER_ARN", ""))
    parser.add_argument("--secret-arn", default=os.environ.get("AURORA_SECRET_ARN", ""))
    parser.add_argument("--database", default=os.environ.get("AURORA_DATABASE", "ds_agent"))
    parser.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    parser.add_argument("--table-name", default="bedrock_kb_vectors")
    args = parser.parse_args()

    if not args.cluster_arn or not args.secret_arn:
        print("ERROR: --cluster-arn and --secret-arn are required")
        print("  Set AURORA_CLUSTER_ARN and AURORA_SECRET_ARN env vars, or pass as arguments")
        sys.exit(1)

    schema_name = "bedrock_integration"
    table_name = args.table_name

    # Validate identifiers to prevent SQL injection (CWE-89)
    _validate_identifier(schema_name, "schema_name")
    _validate_identifier(table_name, "table_name")

    print(f"Connecting via Data API: cluster={args.cluster_arn.split(':')[-1]}, db={args.database}")

    client = boto3.client("rds-data", region_name=args.region)

    # Use quoted identifiers for all SQL statements (defense-in-depth against CWE-89)
    q_schema = _quote_identifier(schema_name)
    q_table = _quote_identifier(table_name)
    q_fqn = f"{q_schema}.{q_table}"

    # 1. Enable pgvector extension
    print("Creating pgvector extension...")
    execute_sql(client, args.cluster_arn, args.secret_arn, args.database,
                "CREATE EXTENSION IF NOT EXISTS vector;")

    # 2. Create dedicated schema for Bedrock KB
    print(f"Creating schema: {schema_name}...")
    execute_sql(client, args.cluster_arn, args.secret_arn, args.database,
                f"CREATE SCHEMA IF NOT EXISTS {q_schema};")

    # 3. Create table with Bedrock KB expected schema
    print(f"Creating table: {schema_name}.{table_name}...")
    execute_sql(client, args.cluster_arn, args.secret_arn, args.database, f"""
        CREATE TABLE IF NOT EXISTS {q_fqn} (
            id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            embedding vector(1024),
            chunks TEXT NOT NULL DEFAULT '',
            metadata JSONB
        )
    """)

    # 4. Create HNSW index for fast cosine similarity search
    print("Creating HNSW vector index...")
    execute_sql(client, args.cluster_arn, args.secret_arn, args.database, f"""
        CREATE INDEX IF NOT EXISTS {_quote_identifier(f"{table_name}_embedding_idx")}
        ON {q_fqn}
        USING hnsw (embedding vector_cosine_ops)
    """)

    # 5. Create GIN index on text column (required by Bedrock KB)
    print("Creating GIN text search index...")
    execute_sql(client, args.cluster_arn, args.secret_arn, args.database, f"""
        CREATE INDEX IF NOT EXISTS {_quote_identifier(f"{table_name}_chunks_idx")}
        ON {q_fqn}
        USING gin (to_tsvector('simple', chunks))
    """)

    print(f"\npgvector setup complete: {args.database}.{schema_name}.{table_name}")
    print(f"  - pgvector extension: OK")
    print(f"  - Schema: {schema_name}")
    print(f"  - Table: {table_name} (id UUID, embedding vector(1024), chunks TEXT, metadata JSONB)")
    print(f"  - HNSW index: {table_name}_embedding_idx")
    print(f"  - GIN index: {table_name}_chunks_idx")


if __name__ == "__main__":
    main()
