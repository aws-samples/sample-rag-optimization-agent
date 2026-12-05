# OIDC / JWT Setup for Quick Suite → AgentCore Gateway → Runtime

This stack authenticates with standard OpenID Connect (OIDC) JWTs. It is provider-agnostic: use
any OIDC-conformant identity provider that can issue `client_credentials` access tokens. This
document states the **requirements** your provider must satisfy and the values the Terraform stack
needs. For the console steps to create apps, scopes, and claims, follow your own provider's
administration documentation.

## Architecture

```
Quick Suite → (OIDC JWT, scope: ds-agent) → AgentCore Gateway → (OIDC JWT) → AgentCore Runtime (MCP)
```

Two OAuth clients are required, both using the `client_credentials` grant (machine-to-machine, no
user interaction):

| Client | Purpose | Used by |
|--------|---------|---------|
| **Quick-facing client** | Quick Suite authenticates with this to call the Gateway | Quick Suite MCP connector config |
| **Gateway-dedicated client** | Gateway authenticates with this to call the Runtime | AgentCore Identity OAuth client (outbound auth) |

## Requirements your OIDC provider must satisfy

Configure these at your provider (see its admin docs for how):

1. **A `client_credentials`-capable authorization server** that publishes a standard OIDC discovery
   document at `.../.well-known/openid-configuration`. The stack reads the `token_endpoint` and
   issuer from that document; it does not assume any provider-specific URL shape.
2. **A custom scope `ds-agent`**, issued in the access token for both clients. Make it a default
   scope (or otherwise ensure tokens carry it without an explicit per-request grant).
3. **A `client_id` claim in the access token.** The AgentCore JWT authorizer validates the calling
   client by this claim. Many providers omit it from `client_credentials` access tokens by default;
   configure your authorization server to include a claim named `client_id` whose value is the
   authenticated client's identifier.
4. **Two OAuth clients** as in the table above (Quick-facing and Gateway-dedicated), each granted
   the `ds-agent` scope. If your provider requires proof-of-possession (DPoP/mTLS) on token
   requests, disable it for these machine-to-machine clients — AgentCore uses bearer tokens.
5. *(Recommended)* **An access policy** that restricts the `ds-agent` scope to only these two
   clients.

## Values to collect for Terraform

After the provider side is configured, set these in `user-terraform.tfvars`:

```hcl
enable_jwt_auth     = true
enable_gateway      = true

oidc_issuer_url      = "https://YOUR_OIDC_ISSUER"  # your authorization server's issuer URL
oidc_auth_server_id  = "default"                   # or your provider's server identifier
gateway_client_id    = "..."                       # Gateway-dedicated client id
quicksuite_client_id = "..."                       # Quick-facing client id
oidc_allowed_audience = ["api://default"]          # the JWT audience your provider issues
```

Pass the Gateway-dedicated client secret through the environment at apply time rather than writing
it to the tfvars file:

```bash
export TF_VAR_gateway_client_secret="..."
```

The Quick-facing client secret is entered directly in the Quick Suite MCP connector, not in
Terraform.

**Endpoints.** By default the stack derives the discovery, issuer, authorization, and token
endpoints from `oidc_issuer_url` + `oidc_auth_server_id`. That derivation assumes a common
`{issuer}/oauth2/{server_id}/...` layout, which not every provider uses. If your provider's URLs
differ, set the full URLs explicitly and leave `oidc_issuer_url` empty — each override takes
precedence over the derived value:

```hcl
oidc_discovery_url          = "https://YOUR_OIDC_ISSUER/.well-known/openid-configuration"
oidc_issuer                 = "https://YOUR_OIDC_ISSUER"
oidc_authorization_endpoint = "https://YOUR_OIDC_ISSUER/authorize"
oidc_token_endpoint         = "https://YOUR_OIDC_ISSUER/token"
```

Take the exact paths from your provider's discovery document (`authorization_endpoint`,
`token_endpoint`, `issuer`). The `audience` the authorizer accepts is `oidc_allowed_audience`; set
it to the audience your provider stamps into the access token.

**Audience.** Set `oidc_allowed_audience` to the audience your provider places in the access
token's `aud` claim (the default `["api://default"]` matches an Okta custom authorization server).
For Amazon Cognito, whose access tokens carry no `aud` claim, set `oidc_allowed_audience = []`; the
authorizer then validates the token by the client allow-list (`client_id`) and the `ds-agent` scope.

## Verify token issuance

After Terraform applies, confirm the authorization server issues a usable token. Use your
provider's documented `client_credentials` token request against its `token_endpoint` (from the
discovery document), requesting `scope=ds-agent`, then decode the returned access token and confirm
it contains a `client_id` claim and the `ds-agent` scope. The AgentCore authorizer rejects tokens
missing either.

## Troubleshooting

| Issue | Cause | Fix |
|-------|-------|-----|
| `invalid_client` on token request | Wrong client id/secret | Verify the client credentials at your provider |
| Token missing `client_id` claim | Claim not configured | Add the `client_id` claim per requirement 3 |
| Gateway 401 on Runtime call | `jwt_allowed_clients` excludes the gateway client | Check `gateway_client_id` in tfvars matches the client |
| Quick Suite "auth failed" | Wrong token URL or client creds in connector | Verify the connector's token endpoint and client credentials |
| `invalid_scope` error | `ds-agent` scope not granted to the client | Grant the `ds-agent` scope to the client |
