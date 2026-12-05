#!/bin/bash
set -e

# DS Agent — Build, Push, Deploy to AgentCore
#
# Usage:
#   ./deploy.sh                    # Build + push + terraform apply
#   ./deploy.sh --build-only       # Build + push (no terraform)
#   ./deploy.sh --tag v1.2.3       # Use explicit tag instead of git SHA
#
# Prerequisites:
#   - AWS credentials configured for the target account/region
#   - Docker running
#   - Terraform initialized (terraform init in this directory)
#   - user-terraform.tfvars populated

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AGENTS_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
TERRAFORM_DIR="$SCRIPT_DIR"
TFVARS_FILE="user-terraform.tfvars"

# Defaults
BUILD_ONLY=false
EXPLICIT_TAG=""
PLATFORM="linux/arm64"

# Parse args
while [[ $# -gt 0 ]]; do
    case $1 in
        --build-only) BUILD_ONLY=true; shift ;;
        --tag) EXPLICIT_TAG="$2"; shift 2 ;;
        --platform) PLATFORM="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Validate inputs (CWE-78: prevent command injection via arguments)
if [[ -n "$EXPLICIT_TAG" && ! "$EXPLICIT_TAG" =~ ^[a-zA-Z0-9._-]+$ ]]; then
    echo "Error: --tag must contain only alphanumeric characters, dots, hyphens, and underscores"
    exit 1
fi
if [[ ! "$PLATFORM" =~ ^[a-z0-9/]+$ ]]; then
    echo "Error: --platform must be a valid Docker platform (e.g., linux/arm64)"
    exit 1
fi

# Read account/region from tfvars
if [ ! -f "$TERRAFORM_DIR/$TFVARS_FILE" ]; then
    echo "Error: $TFVARS_FILE not found in $TERRAFORM_DIR"
    echo "Copy terraform.tfvars.example to $TFVARS_FILE and fill in values."
    exit 1
fi

AWS_ACCOUNT_ID=$(grep 'aws_account_id' "$TERRAFORM_DIR/$TFVARS_FILE" | sed 's/.*= *"\(.*\)"/\1/' | head -n 1)
AWS_REGION=$(grep 'aws_region' "$TERRAFORM_DIR/$TFVARS_FILE" | sed 's/.*= *"\(.*\)"/\1/' | head -n 1)
ECR_REPO=$(grep 'ecr_repository_name' "$TERRAFORM_DIR/$TFVARS_FILE" | sed 's/.*= *"\(.*\)"/\1/' | head -n 1)

# Fallback defaults
AWS_REGION="${AWS_REGION:-us-east-1}"
ECR_REPO="${ECR_REPO:-ds-agent}"

# Validate account ID (required, no default)
if [ -z "$AWS_ACCOUNT_ID" ]; then
    echo "Error: could not parse aws_account_id from $TFVARS_FILE"
    exit 1
fi

ECR_URI="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}"

# Generate image tag from git SHA + timestamp
if [ -n "$EXPLICIT_TAG" ]; then
    IMAGE_TAG="$EXPLICIT_TAG"
else
    GIT_SHA=$(cd "$AGENTS_DIR" && git rev-parse --short HEAD 2>/dev/null || echo "unknown")
    TIMESTAMP=$(date +%Y%m%d-%H%M%S)
    IMAGE_TAG="${GIT_SHA}-${TIMESTAMP}"
fi

echo "=== DS Agent Deploy ==="
echo "  Account:  $AWS_ACCOUNT_ID"
echo "  Region:   $AWS_REGION"
echo "  ECR:      $ECR_URI"
echo "  Tag:      $IMAGE_TAG"
echo "  Platform: $PLATFORM"
echo ""

# Validate prerequisites
command -v docker >/dev/null 2>&1 || { echo "Error: docker is required"; exit 1; }
command -v aws >/dev/null 2>&1 || { echo "Error: aws CLI is required"; exit 1; }

echo "Validating AWS credentials..."
aws sts get-caller-identity --region "$AWS_REGION" >/dev/null 2>&1 || {
    echo "Error: AWS credentials invalid or expired"
    echo "Configure valid AWS credentials for account $AWS_ACCOUNT_ID and retry."
    exit 1
}

# Step 1: Create ECR repo if it doesn't exist
echo "Ensuring ECR repository exists..."
aws ecr describe-repositories --repository-names "$ECR_REPO" --region "$AWS_REGION" >/dev/null 2>&1 || \
    aws ecr create-repository --repository-name "$ECR_REPO" --region "$AWS_REGION" \
        --image-scanning-configuration scanOnPush=true \
        --encryption-configuration encryptionType=AES256 >/dev/null

# Step 2: ECR login
echo "Logging in to ECR..."
aws ecr get-login-password --region "$AWS_REGION" | \
    docker login --username AWS --password-stdin "${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

# Step 3: Build
echo "Building container image..."

docker build \
    --platform "$PLATFORM" \
    -f "$AGENTS_DIR/Dockerfile" \
    -t "${ECR_REPO}:${IMAGE_TAG}" \
    -t "${ECR_REPO}:latest" \
    "$AGENTS_DIR"

# Step 4: Tag and push
echo "Pushing to ECR..."
docker tag "${ECR_REPO}:${IMAGE_TAG}" "${ECR_URI}:${IMAGE_TAG}"
docker tag "${ECR_REPO}:latest" "${ECR_URI}:latest"
docker push "${ECR_URI}:${IMAGE_TAG}"
docker push "${ECR_URI}:latest"

echo "Pushed: ${ECR_URI}:${IMAGE_TAG}"

if [ "$BUILD_ONLY" = true ]; then
    echo ""
    echo "Build complete (--build-only). To deploy:"
    echo "  cd $TERRAFORM_DIR"
    echo "  terraform apply -var-file=$TFVARS_FILE -var=\"image_tag=$IMAGE_TAG\""
    exit 0
fi

# Step 5: Terraform apply with new image tag
echo ""
echo "Deploying via Terraform..."
cd "$TERRAFORM_DIR"
terraform apply -var-file="$TFVARS_FILE" -var="image_tag=${IMAGE_TAG}" -auto-approve

echo ""
echo "=== Deploy Complete ==="
echo "  Image:    ${ECR_URI}:${IMAGE_TAG}"
echo "  Runtime:  $(terraform output -raw runtime_id 2>/dev/null || echo 'see terraform output')"
echo "  Endpoint: $(terraform output -raw runtime_endpoint_url 2>/dev/null || echo 'see terraform output')"
echo ""
echo "  Next: register the Quick Suite MCP connector in the Quick Suite console."
echo "        See DEPLOY.md Step 5 for the fields to fill in."
