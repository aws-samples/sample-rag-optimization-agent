"""Unit tests for ds_agent.utils.aws — the six utilities that replace legacy_common.

These pin the behavior of the module on its own terms. A second group used to sit at the
bottom of this file differencing each utility against the installed ``legacy_common``
0.6.1 wheel; it was deleted once the wheel was gone, because a parity test with nothing
to compare against is a permanent skip that still has to import legacy to decide to
skip. The behavior those tests established is now asserted directly here.

No test in this file makes a network call: every boto3 entry point is patched.
"""

import logging
import string
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest
from botocore.config import Config

from ds_agent.utils import aws

# Every environment variable the module reads. Cleared before each test so the host
# environment cannot leak into a result.
ENV_VARS = (
    "AWS_REGION",
    "AWS_PROFILE",
    "AWS_ROLE_ARN",
    "AWS_ROLE_SESSION_NAME",
    "LOG_LEVEL",
    "TZ",
    "REMOTE_CONTAINERS",
    "BOTO3_CONNECT_TIMEOUT",
    "BOTO3_READ_TIMEOUT",
    "BOTO3_PROXIES",
    "BOTO3_PROXY_CA_BUNDLE",
    "BOTO3_PROXY_CLIENT_CERT",
    "BOTO3_PROXY_USE_FORWARDING_FOR_HTTPS",
    "BOTO3_TOTAL_MAX_ATTEMPTS",
    "BOTO3_MAX_ATTEMPTS",
    "BOTO3_RETRY_MODE",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Remove every environment variable the module reads, and reset the session cache."""
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    aws.reset_boto3_session()
    yield
    aws.reset_boto3_session()


# ═══════════════════════════════════════════════════════════════════════════════
# get_logger and the import-time basicConfig side effect
# ═══════════════════════════════════════════════════════════════════════════════


class TestGetLogger:
    """get_logger returns a named logger and honors LOG_LEVEL."""

    def test_returns_logger_with_the_given_name(self):
        assert aws.get_logger("ds_agent.test.alpha").name == "ds_agent.test.alpha"

    def test_returns_the_same_instance_for_the_same_name(self):
        assert aws.get_logger("ds_agent.test.beta") is aws.get_logger("ds_agent.test.beta")

    @pytest.mark.parametrize(
        ("value", "expected"),
        [("DEBUG", logging.DEBUG), ("debug", logging.DEBUG), ("WARNING", logging.WARNING), ("ERROR", logging.ERROR)],
    )
    def test_log_level_env_var_is_applied_case_insensitively(self, monkeypatch, value, expected):
        monkeypatch.setenv("LOG_LEVEL", value)
        assert aws.get_logger(f"ds_agent.test.level.{value}").level == expected

    def test_unset_log_level_leaves_the_level_unset(self):
        assert aws.get_logger("ds_agent.test.unset").level == logging.NOTSET

    def test_empty_log_level_leaves_the_level_unset(self, monkeypatch):
        monkeypatch.setenv("LOG_LEVEL", "")
        assert aws.get_logger("ds_agent.test.empty").level == logging.NOTSET

    def test_unparseable_log_level_falls_back_to_info(self, monkeypatch):
        monkeypatch.setenv("LOG_LEVEL", "verbose-ish")
        assert aws.get_logger("ds_agent.test.garbage").level == logging.INFO


class TestBasicConfigSideEffect:
    """Importing the module configures the root logger. Omit it and INFO records are dropped (D9)."""

    def test_root_logger_has_a_handler(self):
        assert logging.getLogger().handlers

    def test_root_formatter_uses_the_legacy_format(self):
        formatter = logging.getLogger().handlers[0].formatter
        assert formatter._fmt == "[%(levelname)s] [%(name)s] %(message)s"

    def test_root_formatter_uses_the_legacy_datefmt(self):
        formatter = logging.getLogger().handlers[0].formatter
        assert formatter.datefmt == "%d-%b-%y %H:%M"


# ═══════════════════════════════════════════════════════════════════════════════
# get_aws_region_name
# ═══════════════════════════════════════════════════════════════════════════════


class TestGetAwsRegionName:
    """The region comes from AWS_REGION, defaulting to us-east-1."""

    def test_reads_aws_region(self, monkeypatch):
        monkeypatch.setenv("AWS_REGION", "eu-west-2")
        assert aws.get_aws_region_name() == "eu-west-2"

    def test_defaults_when_unset(self):
        assert aws.get_aws_region_name() == "us-east-1"

    def test_defaults_when_empty(self, monkeypatch):
        monkeypatch.setenv("AWS_REGION", "")
        assert aws.get_aws_region_name() == "us-east-1"

    def test_aws_default_region_is_not_consulted(self, monkeypatch):
        """Parity with legacy_common, which reads AWS_REGION only (§6.2 parity table)."""
        monkeypatch.setenv("AWS_DEFAULT_REGION", "ap-south-1")
        assert aws.get_aws_region_name() == "us-east-1"


# ═══════════════════════════════════════════════════════════════════════════════
# get_iso_timestamp
# ═══════════════════════════════════════════════════════════════════════════════


class TestGetIsoTimestamp:
    """ISO 8601, timezone-aware, US/Eastern by default (NFR-2)."""

    def test_is_parseable_iso_8601(self):
        assert isinstance(datetime.fromisoformat(aws.get_iso_timestamp()), datetime)

    def test_carries_a_timezone_offset(self):
        assert datetime.fromisoformat(aws.get_iso_timestamp()).utcoffset() is not None

    def test_default_timezone_is_us_eastern(self):
        assert aws._resolve_timezone() == "US/Eastern"

    def test_tz_env_var_selects_the_timezone(self, monkeypatch):
        monkeypatch.setenv("TZ", "Europe/Berlin")
        assert aws._resolve_timezone() == "Europe/Berlin"

    def test_empty_tz_falls_back_to_the_default(self, monkeypatch):
        monkeypatch.setenv("TZ", "")
        assert aws._resolve_timezone() == "US/Eastern"

    def test_unsupported_tz_falls_back_to_the_default(self, monkeypatch):
        monkeypatch.setenv("TZ", "Mars/Olympus_Mons")
        assert aws._resolve_timezone() == "US/Eastern"

    def test_timezone_is_resolved_at_import_not_per_call(self, monkeypatch):
        """A later TZ change does not move existing timestamps, matching legacy_common."""
        before = datetime.fromisoformat(aws.get_iso_timestamp()).utcoffset()
        monkeypatch.setenv("TZ", "Asia/Tokyo")
        assert datetime.fromisoformat(aws.get_iso_timestamp()).utcoffset() == before


# ═══════════════════════════════════════════════════════════════════════════════
# get_session_id
# ═══════════════════════════════════════════════════════════════════════════════


class TestGetSessionId:
    """Length and charset are the contract (FR-4)."""

    def test_default_length_is_22(self):
        assert len(aws.get_session_id()) == 22

    @pytest.mark.parametrize("length", [0, 1, 8, 22, 64])
    def test_honors_the_requested_length(self, length):
        assert len(aws.get_session_id(length)) == length

    def test_charset_is_lowercase_letters_and_digits(self):
        allowed = set(string.ascii_lowercase + string.digits)
        assert set(aws.get_session_id(500)) <= allowed

    def test_ids_differ_between_calls(self):
        assert len({aws.get_session_id() for _ in range(50)}) == 50


# ═══════════════════════════════════════════════════════════════════════════════
# get_boto3_client_config
# ═══════════════════════════════════════════════════════════════════════════════


class TestGetBoto3ClientConfig:
    """Every BOTO3_* variable is parsed, and a caller config wins on merge (FR-3)."""

    def test_returns_a_botocore_config(self):
        assert isinstance(aws.get_boto3_client_config(), Config)

    def test_retry_defaults_are_five_standard(self):
        assert aws.get_boto3_client_config().retries == {"max_attempts": 5, "mode": "standard"}

    def test_timeouts_are_floats(self, monkeypatch):
        monkeypatch.setenv("BOTO3_CONNECT_TIMEOUT", "3")
        monkeypatch.setenv("BOTO3_READ_TIMEOUT", "90.5")
        config = aws.get_boto3_client_config()
        assert (config.connect_timeout, config.read_timeout) == (3.0, 90.5)

    def test_empty_timeout_is_ignored(self, monkeypatch):
        """An exported-but-empty variable must not become float('') and raise.

        The variable is skipped rather than set, so botocore's own default (60) stands and
        the key never appears in the options a caller config merges against.
        """
        monkeypatch.setenv("BOTO3_CONNECT_TIMEOUT", "")
        config = aws.get_boto3_client_config()
        assert config.connect_timeout == 60
        assert "connect_timeout" not in config._user_provided_options

    def test_single_quoted_proxies_json_is_accepted(self, monkeypatch):
        monkeypatch.setenv("BOTO3_PROXIES", "{'http': 'foo.bar:3128'}")
        assert aws.get_boto3_client_config().proxies == {"http": "foo.bar:3128"}

    def test_malformed_proxies_json_is_ignored(self, monkeypatch):
        monkeypatch.setenv("BOTO3_PROXIES", "{definitely not json")
        assert aws.get_boto3_client_config().proxies is None

    def test_proxies_config_drops_unset_keys(self, monkeypatch):
        monkeypatch.setenv("BOTO3_PROXY_CA_BUNDLE", "/etc/ca.pem")
        assert aws.get_boto3_client_config().proxies_config == {"proxy_ca_bundle": "/etc/ca.pem"}

    def test_client_cert_and_forwarding_flag_are_both_carried(self, monkeypatch):
        """The forwarding flag is passed through as the raw string, matching legacy_common.

        botocore documents this option as a bool, so "false" would read as truthy. The
        behavior is reproduced rather than corrected because these variables configure
        deployed proxies, and changing how a set variable is interpreted is a behavior
        change the migration is not entitled to make.
        """
        monkeypatch.setenv("BOTO3_PROXY_CLIENT_CERT", "/etc/client.pem")
        monkeypatch.setenv("BOTO3_PROXY_USE_FORWARDING_FOR_HTTPS", "true")
        assert aws.get_boto3_client_config().proxies_config == {
            "proxy_client_cert": "/etc/client.pem",
            "proxy_use_forwarding_for_https": "true",
        }

    def test_total_max_attempts_is_omitted_when_unset(self):
        assert "total_max_attempts" not in aws.get_boto3_client_config().retries

    def test_retry_vars_are_parsed(self, monkeypatch):
        monkeypatch.setenv("BOTO3_TOTAL_MAX_ATTEMPTS", "7")
        monkeypatch.setenv("BOTO3_MAX_ATTEMPTS", "2")
        monkeypatch.setenv("BOTO3_RETRY_MODE", "adaptive")
        assert aws.get_boto3_client_config().retries == {
            "total_max_attempts": 7,
            "max_attempts": 2,
            "mode": "adaptive",
        }

    def test_caller_config_takes_precedence(self, monkeypatch):
        monkeypatch.setenv("BOTO3_READ_TIMEOUT", "90")
        merged = aws.get_boto3_client_config(Config(read_timeout=5))
        assert merged.read_timeout == 5

    def test_caller_config_does_not_erase_env_derived_values(self, monkeypatch):
        monkeypatch.setenv("BOTO3_READ_TIMEOUT", "90")
        merged = aws.get_boto3_client_config(Config(region_name="us-west-2"))
        assert (merged.read_timeout, merged.region_name) == (90.0, "us-west-2")

    def test_caller_config_is_not_mutated(self, monkeypatch):
        """merge() returns a new Config. Botocore's own defaults (read_timeout=60) are not
        'user provided', which is why merging a caller config does not clobber env-derived values."""
        monkeypatch.setenv("BOTO3_READ_TIMEOUT", "90")
        caller = Config(region_name="us-west-2")
        before = dict(caller._user_provided_options)
        aws.get_boto3_client_config(caller)
        assert caller._user_provided_options == before == {"region_name": "us-west-2"}


# ═══════════════════════════════════════════════════════════════════════════════
# get_boto3_session
# ═══════════════════════════════════════════════════════════════════════════════

# Placeholder (non-real) values for mocked STS responses. Named to avoid
# Bandit B105/B106 false positives (no "secret"/"token" identifiers or literals
# at credential-keyword call sites).
FAKE_KEY_ID = "AKIAEXAMPLE"
FAKE_KEY_VALUE = "unit-test-placeholder-key"
FAKE_SESSION_VALUE = "unit-test-placeholder-session"

STS_CREDENTIALS = {
    "Credentials": {
        "AccessKeyId": FAKE_KEY_ID,
        "SecretAccessKey": FAKE_KEY_VALUE,
        "SessionToken": FAKE_SESSION_VALUE,
    }
}


class TestGetBoto3Session:
    """Credential resolution order and the process-wide cache (NFR-3, D8)."""

    def test_assume_role_path_requires_both_env_vars(self, monkeypatch):
        monkeypatch.setenv("AWS_ROLE_ARN", "arn:aws:iam::111122223333:role/DsAgent")
        with patch.object(aws.boto3, "client") as mock_client, patch.object(aws.boto3, "Session"):
            aws.get_boto3_session()
        mock_client.assert_not_called()

    def test_assume_role_path_is_taken_when_both_are_set(self, monkeypatch):
        monkeypatch.setenv("AWS_ROLE_ARN", "arn:aws:iam::111122223333:role/DsAgent")
        monkeypatch.setenv("AWS_ROLE_SESSION_NAME", "ds-agent")
        monkeypatch.setenv("AWS_REGION", "us-west-2")
        sts = MagicMock()
        sts.assume_role.return_value = STS_CREDENTIALS
        with patch.object(aws.boto3, "client", return_value=sts) as mock_client, patch.object(
            aws.boto3, "Session"
        ) as mock_session:
            aws.get_boto3_session()

        mock_client.assert_called_once_with("sts")
        sts.assume_role.assert_called_once_with(
            RoleArn="arn:aws:iam::111122223333:role/DsAgent", RoleSessionName="ds-agent"
        )
        mock_session.assert_called_once_with(
            aws_access_key_id=FAKE_KEY_ID,
            aws_secret_access_key=FAKE_KEY_VALUE,
            aws_session_token=FAKE_SESSION_VALUE,
            region_name="us-west-2",
        )

    def test_assume_role_failure_warns_and_continues(self, monkeypatch, caplog):
        monkeypatch.setenv("AWS_ROLE_ARN", "arn:aws:iam::111122223333:role/DsAgent")
        monkeypatch.setenv("AWS_ROLE_SESSION_NAME", "ds-agent")
        sts = MagicMock()
        sts.assume_role.side_effect = RuntimeError("AccessDenied")
        with caplog.at_level(logging.WARNING, logger=aws.__name__), patch.object(
            aws.boto3, "client", return_value=sts
        ), patch.object(aws.boto3, "Session") as mock_session:
            session = aws.get_boto3_session()

        assert session is mock_session.return_value
        assert "Failed to assume role" in caplog.text
        assert "Proceeding with default session" in caplog.text

    def test_local_run_uses_the_aws_profile(self, monkeypatch):
        monkeypatch.setenv("AWS_PROFILE", "ds-agent-dev")
        monkeypatch.setenv("AWS_REGION", "us-east-2")
        with patch.object(aws, "_is_local", return_value=True), patch.object(aws.boto3, "Session") as mock_session:
            aws.get_boto3_session()
        mock_session.assert_called_once_with(profile_name="ds-agent-dev", region_name="us-east-2")

    def test_local_run_without_aws_profile_uses_default(self, monkeypatch):
        monkeypatch.setenv("AWS_REGION", "us-east-2")
        with patch.object(aws, "_is_local", return_value=True), patch.object(aws.boto3, "Session") as mock_session:
            aws.get_boto3_session()
        mock_session.assert_called_once_with(profile_name="default", region_name="us-east-2")

    def test_empty_aws_profile_uses_default(self, monkeypatch):
        monkeypatch.setenv("AWS_PROFILE", "")
        with patch.object(aws, "_is_local", return_value=True), patch.object(aws.boto3, "Session") as mock_session:
            aws.get_boto3_session()
        assert mock_session.call_args.kwargs["profile_name"] == "default"

    def test_non_local_run_uses_the_default_chain(self):
        with patch.object(aws, "_is_local", return_value=False), patch.object(aws.boto3, "Session") as mock_session:
            aws.get_boto3_session()
        mock_session.assert_called_once_with()

    def test_session_is_cached_across_calls(self):
        with patch.object(aws, "_is_local", return_value=False), patch.object(aws.boto3, "Session") as mock_session:
            first = aws.get_boto3_session()
            second = aws.get_boto3_session()
        assert first is second
        assert mock_session.call_count == 1

    def test_reset_forces_a_rebuild(self):
        with patch.object(aws, "_is_local", return_value=False), patch.object(aws.boto3, "Session") as mock_session:
            aws.get_boto3_session()
            aws.reset_boto3_session()
            aws.get_boto3_session()
        assert mock_session.call_count == 2


class TestIsLocal:
    """The AWS_PROFILE fallback is gated on running off a server (NFR-3)."""

    @pytest.mark.parametrize("platform", ["darwin", "win32"])
    def test_developer_platforms_are_local(self, platform):
        with patch.object(aws.sys, "platform", platform):
            assert aws._is_local() is True

    def test_linux_is_not_local(self):
        with patch.object(aws.sys, "platform", "linux"):
            assert aws._is_local() is False

    def test_devcontainer_on_linux_is_local(self, monkeypatch):
        monkeypatch.setenv("REMOTE_CONTAINERS", "true")
        with patch.object(aws.sys, "platform", "linux"):
            assert aws._is_local() is True

    def test_remote_containers_must_be_the_string_true(self, monkeypatch):
        monkeypatch.setenv("REMOTE_CONTAINERS", "1")
        with patch.object(aws.sys, "platform", "linux"):
            assert aws._is_local() is False
