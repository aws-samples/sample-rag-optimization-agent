# Security Model and Limitations

DS Agent is a **reference/POC implementation**. It is designed to run **single-tenant** — one trusted
trust boundary, where every caller reaches it through a gateway or client you control. Single-tenant
refers to the trust boundary, not the user count; but note this release does **not** enforce isolation
between users or threads. The server trusts the caller-supplied `session_id` and does not bind it to an
identity, so isolation holds only if the client gives each thread a unique, unguessable `session_id`
(see Trust model). Absent that, callers share one server session. Deploy it for a **single trusted
operator**, or a trusted group that accepts shared-session behavior. **Multi-tenant** — mutually
distrusting users or organizations sharing one deployment, where the application itself must enforce
isolation between them — is out of scope for this release. Read this before deploying it.

## Trust model

- **`session_id` is caller-supplied and trusted.** The MCP `chat`/`get_status` tools take
  `session_id` as an argument; the server does not derive a per-end-user identity from it. All
  session state lives under `sessions/{session_id}/` in S3.
- **Your gateway or client MUST supply a unique, unguessable `session_id` per authenticated thread.**
  The server does not enforce this. For Quick Suite the `session_id` is whatever the connector's model
  emits for the `chat` tool argument; configure the connector's system prompt to mint a fresh UUID per
  chat thread and reuse it within that thread. When not configured this way it has been observed to
  default to a static id, which collapses all threads onto one shared server session. This guidance is
  advisory (model-reliant), not an enforced control.
- **Do NOT expose the MCP to callers who can set `session_id` freely.** A caller who can choose an
  arbitrary `session_id` can address another session (see Known Limitations).

## What the interim hardening closes (defense in depth)

- Session listing is removed — there is no command to enumerate sessions in the bucket.
- `/health` exposes no session ids.
- Malformed `session_id`s (path traversal, nested keys) are rejected before any S3 read.
- `/resume` works only for your own `session_id`; cross-session resume is refused.
- The orchestrator's `read_artifact` tool can only read within the configured bucket and the caller's
  own `sessions/{session_id}/` prefix, and local reads are confined to the session's project
  directory — so a prompt-injected document cannot exfiltrate host files or other sessions' data.
- One optimization run per chat thread; a new run means a new chat.

## Known Limitations (accepted for this release)

- **A caller who already knows a valid foreign `session_id` can still read that session (`/status`)
  and overwrite its configuration (`/config`).** There is no per-end-user identity to distinguish the
  owner from any other caller, so these paths cannot be closed without the structural fix below. Under
  single trusted-operator operation where each thread carries a unique, unguessable `session_id`, the
  only actor who can supply a foreign `session_id` is a holder of the gateway credential — a trusted
  boundary. If the client supplies a shared or guessable id, callers can reach each other's sessions;
  this is why the release is scoped to a single trusted operator.

## Productionizing (multi-tenant)

To run DS Agent multi-tenant, add, in order:

1. **Collision-resistant session short id** — the pipeline currently derives resource names from
   `session_id[:12]`; distinct sessions sharing a 12-character prefix can collide. Hash the id instead.
2. **Server-derived session identity** — stop trusting the caller-supplied `session_id`; derive the
   session key from whatever authenticated per-caller signal your production gateway or identity
   provider supplies, so a caller cannot address a session they did not open. Keep this
   identity-provider-agnostic: do **not** couple it to any single IdP (for example OIDC) or to a
   transport-specific value such as the AgentCore runtime-session id, which is per-connection, not
   per-thread. The concrete design is gated on the production authentication architecture, which is
   not yet decided. This closes the `/status`/`/config` residual.

## Productionizing (dependency and content hardening)

Independent of the multi-tenant work above, a production deployment should also:

1. **Track a current litellm.** This reference pins `litellm==1.95.0` (the version the reference
   environment requires; the `import dspy` / `import litellm` ordering constraint is why it is
   pinned). A production deployment not bound to that pin should move to **litellm >= 1.100.4**,
   which carries later security fixes, and re-test the import ordering after upgrading.
2. **Consider Amazon Bedrock Guardrails.** Optionally attach a Bedrock Guardrail to the generator
   and judge model calls to filter harmful content and redact PII in prompts and responses. It is
   off by default in this reference.

## Reporting

Found an issue? Open a private report to the maintainers rather than a public issue.

## For contributors

Do not commit secrets, OIDC URLs, AWS account ids, runtime ARNs, or real bucket names. Use
placeholders. The repository's secret-scan gate (detect-secrets) must pass
before any release.
