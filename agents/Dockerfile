# DS Agent MCP Server — AgentCore Container
#
# Build context: agents/ directory (this package root)
#
# Build:
#   docker build --platform linux/arm64 -t ds-agent:latest .
#
# Run (local dev):
#   docker run -p 8000:8000 --env-file env.properties ds-agent:latest

FROM public.ecr.aws/docker/library/python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

# Only curl needed at runtime (health checks). No compiler toolchain.
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Install Python dependencies. Every one resolves from public PyPI: the vendored private wheels
# that used to be installed ahead of this step are gone, because nothing under src/ imports them.
COPY deploy/agentcore/requirements-prod.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source. This carries src/config.json, which is the model catalogue both
# loaders resolve: each derives the path from its own __file__, landing on /app/src/config.json.
# A second copy used to be placed at /app/config.json, which nothing read and which had drifted a
# month stale against this one, so it is no longer shipped.
COPY src/ ./src/

# Environment variables (overridden by AgentCore at runtime)
ENV MCP_HOST=0.0.0.0
ENV MCP_PORT=8000
ENV LOG_LEVEL=info

EXPOSE 8000

# Required for AgentCore security — non-root user
RUN useradd -m -u 1000 bedrock_agentcore
USER bedrock_agentcore

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Entry point: OpenTelemetry-instrumented MCP server
CMD ["opentelemetry-instrument", "python", "-m", "ds_agent.mcp_server"]
