#!/bin/bash
# =============================================================================
# Setup IAM Role for DS Agent — AgentCore Runtime
# =============================================================================
#
# Creates or updates the IAM role required for the DS Agent on AgentCore
# Runtime. If the role exists, policies are added/updated without removing
# existing ones. If the role doesn't exist, it is created with the trust policy.
#
# USAGE:
#   cd deploy/agentcore
#   ./setup-iam-role.sh
#
# ENVIRONMENT VARIABLES:
#   ROLE_NAME   - IAM role name (default: ds-agent-agentcore-role)
#   AWS_PROFILE - AWS CLI profile (required)
#   AWS_REGION  - AWS region (required)
#
# =============================================================================

set -euo pipefail

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# =============================================================================
# Configuration
# =============================================================================
ROLE_NAME="${ROLE_NAME:-ds-agent-agentcore-role}"
AWS_PROFILE="${AWS_PROFILE:-}"
AWS_REGION="${AWS_REGION:-}"
POLICIES_DIR="policies"

# =============================================================================
# Helper Functions
# =============================================================================

log_info()    { echo -e "${BLUE}ℹ️  $1${NC}"; }
log_success() { echo -e "${GREEN}✅ $1${NC}"; }
log_warning() { echo -e "${YELLOW}⚠️  $1${NC}"; }
log_error()   { echo -e "${RED}❌ $1${NC}"; }

# Render ${ACCOUNT_ID}/${AWS_REGION} in a policy JSON file to stdout (F-4). Only these two
# vars are substituted, so no other text in the document is touched.
render_policy() {
    envsubst '${ACCOUNT_ID} ${AWS_REGION}' < "$1"
}

check_prerequisites() {
    log_info "Checking prerequisites..."

    local missing_vars=()
    [ -z "$AWS_PROFILE" ] && missing_vars+=("AWS_PROFILE")
    [ -z "$AWS_REGION" ]  && missing_vars+=("AWS_REGION")

    if [ ${#missing_vars[@]} -gt 0 ]; then
        log_error "Missing required environment variables:"
        for var in "${missing_vars[@]}"; do
            echo "  - $var"
        done
        echo ""
        echo "Example usage:"
        echo "  export AWS_PROFILE=your-profile"
        echo "  export AWS_REGION=us-east-1"
        echo "  export ROLE_NAME=ds-agent-agentcore-role  # optional"
        echo "  ./setup-iam-role.sh"
        exit 1
    fi

    if ! command -v aws &> /dev/null; then
        log_error "AWS CLI not found. Please install AWS CLI v2."
        exit 1
    fi

    # envsubst renders ${ACCOUNT_ID}/${AWS_REGION} in the policy JSON so no account id is
    # baked into the files (F-4). It ships with gettext (standard on Linux; `brew install
    # gettext` on macOS).
    if ! command -v envsubst &> /dev/null; then
        log_error "envsubst not found (gettext). Install it (Linux: gettext package; macOS: brew install gettext)."
        exit 1
    fi

    if ! aws sts get-caller-identity --profile "$AWS_PROFILE" --region "$AWS_REGION" &> /dev/null; then
        log_error "AWS credentials not configured or invalid for profile: $AWS_PROFILE"
        exit 1
    fi

    if [ ! -d "$POLICIES_DIR" ]; then
        log_error "Policies directory not found: $POLICIES_DIR"
        exit 1
    fi

    log_success "Prerequisites check passed"
}

role_exists() {
    aws iam get-role --role-name "$ROLE_NAME" --profile "$AWS_PROFILE" &> /dev/null
}

create_role() {
    log_info "Creating IAM role: $ROLE_NAME"

    if [ ! -f "$POLICIES_DIR/trust-policy.json" ]; then
        log_error "Trust policy not found: $POLICIES_DIR/trust-policy.json"
        exit 1
    fi

    aws iam create-role \
        --role-name "$ROLE_NAME" \
        --assume-role-policy-document "$(render_policy "$POLICIES_DIR/trust-policy.json")" \
        --description "IAM role for AgentCore Runtime - DS Agent (RAG optimization pipeline)" \
        --profile "$AWS_PROFILE" \
        --output json > /dev/null

    log_success "Role created: $ROLE_NAME"
}

update_trust_policy() {
    # Re-apply the (F-5 confused-deputy) trust policy on an existing role so a re-run
    # tightens a role created before the condition was added.
    log_info "Updating trust policy on existing role: $ROLE_NAME"
    aws iam update-assume-role-policy \
        --role-name "$ROLE_NAME" \
        --policy-document "$(render_policy "$POLICIES_DIR/trust-policy.json")" \
        --profile "$AWS_PROFILE"
    log_success "Trust policy updated"
}

attach_inline_policy() {
    local policy_name="$1"
    local policy_file="$2"

    if [ ! -f "$policy_file" ]; then
        log_warning "Policy file not found, skipping: $policy_file"
        return
    fi

    log_info "Attaching policy: $policy_name"

    aws iam put-role-policy \
        --role-name "$ROLE_NAME" \
        --policy-name "$policy_name" \
        --policy-document "$(render_policy "$policy_file")" \
        --profile "$AWS_PROFILE"

    log_success "Attached: $policy_name"
}

list_attached_policies() {
    echo ""
    log_info "Listing attached inline policies:"
    aws iam list-role-policies \
        --role-name "$ROLE_NAME" \
        --profile "$AWS_PROFILE" \
        --output table

    echo ""
    log_info "Listing attached managed policies:"
    aws iam list-attached-role-policies \
        --role-name "$ROLE_NAME" \
        --profile "$AWS_PROFILE" \
        --output table 2>/dev/null || echo "  (none)"
}

get_role_arn() {
    aws iam get-role \
        --role-name "$ROLE_NAME" \
        --profile "$AWS_PROFILE" \
        --query 'Role.Arn' \
        --output text
}

# =============================================================================
# Main
# =============================================================================

main() {
    echo "============================================================"
    echo "DS Agent — AgentCore IAM Role Setup"
    echo "============================================================"
    echo ""
    echo "Configuration:"
    echo "  Role Name:    $ROLE_NAME"
    echo "  AWS Profile:  $AWS_PROFILE"
    echo "  AWS Region:   $AWS_REGION"
    echo "  Policies Dir: $POLICIES_DIR"
    echo ""

    check_prerequisites

    # Account id for policy rendering (F-4); region comes from the required env var.
    ACCOUNT_ID=$(aws sts get-caller-identity --profile "$AWS_PROFILE" --query Account --output text)
    export ACCOUNT_ID AWS_REGION
    log_info "Rendering policies for account $ACCOUNT_ID in $AWS_REGION"

    if role_exists; then
        log_info "Role already exists: $ROLE_NAME"
        log_info "Adding/updating policies (existing policies will not be removed)"
        update_trust_policy
    else
        log_info "Role does not exist. Creating..."
        create_role
    fi

    echo ""
    log_info "Attaching inline policies..."
    echo ""

    # Core infrastructure policies
    attach_inline_policy "ECRAccess"        "$POLICIES_DIR/ecr-policy.json"
    attach_inline_policy "BedrockAccess"    "$POLICIES_DIR/bedrock-policy.json"
    attach_inline_policy "CloudWatchAccess" "$POLICIES_DIR/cloudwatch-policy.json"
    attach_inline_policy "S3Access"         "$POLICIES_DIR/s3-policy.json"
    attach_inline_policy "RDSAccess"        "$POLICIES_DIR/rds-policy.json"
    attach_inline_policy "IAMPassRole"      "$POLICIES_DIR/iam-passrole-policy.json"

    list_attached_policies

    local role_arn
    role_arn=$(get_role_arn)

    # Auto-update user-terraform.tfvars if it exists
    local tfvars_file="user-terraform.tfvars"
    if [ -f "$tfvars_file" ]; then
        if grep -q 'execution_role_arn' "$tfvars_file"; then
            sed -i.bak "s|execution_role_arn.*=.*\".*\"|execution_role_arn = \"$role_arn\"|" "$tfvars_file" && rm -f "${tfvars_file}.bak"
            log_success "Updated execution_role_arn in $tfvars_file"
        else
            echo "" >> "$tfvars_file"
            echo "execution_role_arn = \"$role_arn\"" >> "$tfvars_file"
            log_success "Added execution_role_arn to $tfvars_file"
        fi
    fi

    echo ""
    echo "============================================================"
    echo "🎉 IAM Role Setup Complete!"
    echo "============================================================"
    echo ""
    echo "Role ARN:"
    echo "  $role_arn"
    echo ""
    if [ -f "$tfvars_file" ]; then
        echo "✅ $tfvars_file has been updated automatically."
        echo ""
        echo "Next steps:"
        echo "  1. Run: terraform init"
        echo "  2. Run: bash deploy.sh    (builds the image and applies; it supplies image_tag)"
    else
        echo "Next steps:"
        echo "  1. Copy terraform.tfvars.example to $tfvars_file"
        echo "  2. Set execution_role_arn to the role ARN above"
        echo "  3. Run: terraform init"
        echo "  4. Run: bash deploy.sh    (builds the image and applies; it supplies image_tag)"
    fi
    echo ""
}

main "$@"
