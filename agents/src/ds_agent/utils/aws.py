"""DS Agent — AWS and logging utilities.

The six functions ds_agent needs from the deprecated ``legacy_common`` wheel, owned here
and built on boto3, botocore, and the standard library only (design D2, §6.2):

- :func:`get_logger` — a named logger, honoring ``LOG_LEVEL``
- :func:`get_boto3_session` — a process-wide cached session, STS assume-role aware (D8)
- :func:`get_boto3_client_config` — a ``botocore`` ``Config`` built from ``BOTO3_*`` env vars
- :func:`get_aws_region_name` — the effective region
- :func:`get_iso_timestamp` — an ISO 8601 timestamp in the configured timezone
- :func:`get_session_id` — a random session id

Importing this module configures the root logger (see below), which is load-bearing: without it
every INFO record is dropped and container logs go silent.
"""

import json
import logging
import os
import secrets
import string
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import boto3
from botocore.config import Config

# Reproduce legacy_common.logging_helper's import-time side effect (NFR-1, D9).
# The root logger must be configured before any module-level get_logger() call emits a record.
logging.basicConfig(
    format="[%(levelname)s] [%(name)s] %(message)s",
    datefmt="%d-%b-%y %H:%M",
    force=True,
)


def get_logger(name: str) -> logging.Logger:
    """Return a logger for ``name``, with its level taken from ``LOG_LEVEL`` when set.

    Args:
        name: Logger name, conventionally ``__name__`` or ``f"{__name__}.ClassName"``.

    Returns:
        The configured logger.
    """
    logger = logging.getLogger(name)

    env_log_level = os.environ.get("LOG_LEVEL", None)
    if env_log_level:
        try:
            logger.setLevel(env_log_level.upper())
        except ValueError:
            logger.setLevel(logging.INFO)

    return logger


_logger = get_logger(__name__)


# ── Region ────────────────────────────────────────────────────────────────────────────────

_DEFAULT_REGION: str = "us-east-1"


def get_aws_region_name() -> str:
    """Return the AWS region from ``AWS_REGION``, defaulting to ``us-east-1``.

    Returns:
        The region name, for example ``us-east-1``.
    """
    region_name = os.environ.get("AWS_REGION", None)
    if region_name:
        return region_name

    _logger.warning("AWS_REGION environment variable is not set.  %s is used", _DEFAULT_REGION)
    return _DEFAULT_REGION


# ── Timestamps ────────────────────────────────────────────────────────────────────────────

_DEFAULT_TIME_ZONE: str = "US/Eastern"


def _resolve_timezone() -> str:
    """Return the timezone named by ``TZ``, or the default when ``TZ`` is unset or unsupported."""
    tz = os.environ.get("TZ", None)
    if not tz:
        return _DEFAULT_TIME_ZONE

    try:
        ZoneInfo(tz)
    except Exception:
        _logger.warning(
            "Timezone %s is not supported.  Falling back to default timezone %s", tz, _DEFAULT_TIME_ZONE
        )
        return _DEFAULT_TIME_ZONE

    return tz


# Resolved once at import, matching legacy_common.time_helper: a later change to TZ has no effect.
_CURRENT_TIME_ZONE: str = _resolve_timezone()


def get_iso_timestamp() -> str:
    """Return the current date and time in ISO 8601 format, with the configured timezone offset.

    Returns:
        An ISO 8601 string, for example ``2026-08-25T14:03:11.482913-04:00``.
    """
    return datetime.now(tz=ZoneInfo(_CURRENT_TIME_ZONE)).isoformat()


# ── Session ids ───────────────────────────────────────────────────────────────────────────

_SESSION_ID_ALPHABET: str = string.ascii_lowercase + string.digits


def get_session_id(session_length: int = 22) -> str:
    """Return a randomly generated session id of lowercase letters and digits.

    Args:
        session_length: Number of characters to generate.

    Returns:
        The session id.
    """
    return "".join(secrets.choice(_SESSION_ID_ALPHABET) for _ in range(session_length))


# ── boto3 client configuration ────────────────────────────────────────────────────────────


def _parse_proxies() -> dict:
    """Return the proxy map from ``BOTO3_PROXIES``, or an empty dict when unset or unparseable.

    The value is JSON with either quoting style, for example
    ``{'http': 'foo.bar:3128', 'http://hostname': 'foo.bar:4012'}``.
    """
    proxies_string = os.environ.get("BOTO3_PROXIES", None)
    if not proxies_string:
        return {}

    try:
        return json.loads(proxies_string.replace("'", '"'))
    except (ValueError, TypeError):
        # A malformed value must not break client creation; fall back to no proxies.
        return {}


def _parse_retries() -> dict:
    """Return the ``retries`` config from ``BOTO3_TOTAL_MAX_ATTEMPTS``, ``BOTO3_MAX_ATTEMPTS``, ``BOTO3_RETRY_MODE``."""
    retries: dict = {}

    total_max_attempts = os.environ.get("BOTO3_TOTAL_MAX_ATTEMPTS", None)
    if total_max_attempts:
        retries["total_max_attempts"] = int(total_max_attempts)

    retries["max_attempts"] = int(os.environ.get("BOTO3_MAX_ATTEMPTS", "5"))
    retries["mode"] = os.environ.get("BOTO3_RETRY_MODE", "standard")

    return retries


def get_boto3_client_config(config: Config | None = None) -> Config:
    """Return a ``botocore`` client config assembled from the ``BOTO3_*`` environment variables.

    Pass the result to ``session.client(..., config=...)`` to control timeouts, proxies, and
    retry behavior of the underlying HTTP calls. Recognized variables:
    ``BOTO3_CONNECT_TIMEOUT``, ``BOTO3_READ_TIMEOUT``, ``BOTO3_PROXIES``, ``BOTO3_PROXY_CA_BUNDLE``,
    ``BOTO3_PROXY_CLIENT_CERT``, ``BOTO3_PROXY_USE_FORWARDING_FOR_HTTPS``,
    ``BOTO3_TOTAL_MAX_ATTEMPTS``, ``BOTO3_MAX_ATTEMPTS``, ``BOTO3_RETRY_MODE``.

    See https://botocore.amazonaws.com/v1/documentation/api/latest/reference/config.html

    Args:
        config: A caller-supplied config merged over the environment-derived one, so the
            caller's values take precedence.

    Returns:
        The assembled config.
    """
    kwargs: dict = {}

    connect_timeout = os.environ.get("BOTO3_CONNECT_TIMEOUT", None)
    if connect_timeout:
        kwargs["connect_timeout"] = float(connect_timeout)

    read_timeout = os.environ.get("BOTO3_READ_TIMEOUT", None)
    if read_timeout:
        kwargs["read_timeout"] = float(read_timeout)

    proxies = _parse_proxies()
    if proxies:
        kwargs["proxies"] = proxies

    proxies_config = {
        "proxy_ca_bundle": os.environ.get("BOTO3_PROXY_CA_BUNDLE", None),
        "proxy_client_cert": os.environ.get("BOTO3_PROXY_CLIENT_CERT", None),
        "proxy_use_forwarding_for_https": os.environ.get("BOTO3_PROXY_USE_FORWARDING_FOR_HTTPS", None),
    }
    proxies_config = {k: v for k, v in proxies_config.items() if v is not None}
    if proxies_config:
        kwargs["proxies_config"] = proxies_config

    retries = _parse_retries()
    if retries:
        kwargs["retries"] = retries

    client_config = Config(**kwargs)

    if config:
        client_config = client_config.merge(config)

    return client_config


# ── boto3 session ─────────────────────────────────────────────────────────────────────────


def _is_dev_container() -> bool:
    """Return True when running inside a VS Code devcontainer."""
    return os.environ.get("REMOTE_CONTAINERS", None) == "true"


def _is_local() -> bool:
    """Return True when running on a developer machine (macOS, Windows, or a devcontainer)."""
    if sys.platform in ("win32", "darwin"):
        return True

    return _is_dev_container()


def _assume_role_credentials(role_arn: str, role_session_name: str) -> dict:
    """Return temporary credentials for ``role_arn`` via STS ``AssumeRole``.

    For a regional STS endpoint, set ``AWS_DEFAULT_REGION`` and
    ``AWS_STS_REGIONAL_ENDPOINTS=regional``.

    Args:
        role_arn: Role to assume.
        role_session_name: Session name recorded on the assumed session.

    Returns:
        The ``Credentials`` block from the STS response.
    """
    sts_client = boto3.client("sts")
    response = sts_client.assume_role(RoleArn=role_arn, RoleSessionName=role_session_name)
    return response["Credentials"]


def _new_session() -> boto3.Session:
    """Build a boto3 session.

    Resolution order (NFR-3): ``AWS_ROLE_ARN`` together with ``AWS_ROLE_SESSION_NAME`` selects
    the STS assume-role path; a failure there warns and falls through rather than raising. On a
    developer machine the ``AWS_PROFILE`` profile is used, defaulting to ``default``. Otherwise
    the standard credential chain applies.

    Returns:
        The session.
    """
    role_arn = os.environ.get("AWS_ROLE_ARN", None)
    role_session_name = os.environ.get("AWS_ROLE_SESSION_NAME", None)
    if role_arn is not None and role_session_name is not None:
        try:
            credentials = _assume_role_credentials(role_arn, role_session_name)
            return boto3.Session(
                aws_access_key_id=credentials["AccessKeyId"],
                aws_secret_access_key=credentials["SecretAccessKey"],
                aws_session_token=credentials["SessionToken"],
                region_name=get_aws_region_name(),
            )
        except Exception as e:
            _logger.warning(
                "Failed to assume role '%s' with session name '%s'.  Exception: %s",
                role_arn,
                role_session_name,
                e,
            )
            _logger.warning("Proceeding with default session")

    # Only read a profile from the AWS credentials file on a developer machine.
    if _is_local():
        profile_name = os.environ.get("AWS_PROFILE", None) or "default"
        if not os.environ.get("AWS_PROFILE", None):
            _logger.debug("AWS_PROFILE environment variable is not set.  %s is used", profile_name)

        return boto3.Session(profile_name=profile_name, region_name=get_aws_region_name())

    return boto3.Session()


# Process-wide cached session (D8). This absorbs the caching half of the monkeypatch the legacy
# migration deletes: 20 concurrent workers each building their own Session resolved credentials via
# IMDS simultaneously and exhausted the metadata endpoint. Safe to share because credential
# resolution is internally locked and RefreshableCredentials refresh at signing time.
_CACHED_SESSION: boto3.Session | None = None


def get_boto3_session() -> boto3.Session:
    """Return the process-wide cached boto3 session, creating it on first call.

    Returns:
        The session.
    """
    global _CACHED_SESSION
    if _CACHED_SESSION is None:
        _CACHED_SESSION = _new_session()
    return _CACHED_SESSION


def reset_boto3_session() -> None:
    """Drop the cached session so the next :func:`get_boto3_session` rebuilds it. For tests."""
    global _CACHED_SESSION
    _CACHED_SESSION = None
