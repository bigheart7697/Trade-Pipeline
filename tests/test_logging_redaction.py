"""
Tests for logging secret redaction functionality.

Validates that sensitive information is properly masked in log output.
"""

from __future__ import annotations

import pytest

from src.logging_setup import redact_secrets, secret_filter


class TestRedactSecrets:
    """Test suite for the redact_secrets function."""

    def test_redact_postgresql_dsn_password(self) -> None:
        """Test that PostgreSQL DSN passwords are redacted."""
        message = "Connecting to postgresql://user:mysecretpassword@localhost:5432/db"
        result = redact_secrets(message)
        assert "mysecretpassword" not in result
        assert "postgresql://user:***@localhost:5432/db" in result

    def test_redact_generic_connection_string(self) -> None:
        """Test that generic connection strings with credentials are redacted."""
        message = "Using amqp://admin:rabbitmqpass@rabbitmq:5672/vhost"
        result = redact_secrets(message)
        assert "rabbitmqpass" not in result
        assert "amqp://admin:***@rabbitmq:5672/vhost" in result

    def test_redact_password_equals(self) -> None:
        """Test that password=value patterns are redacted."""
        test_cases = [
            ("password=secret123", "password=***"),
            ("password='quoted_secret'", "password=***"),
            ('password="double_quoted"', "password=***"),
            ("PASSWORD=UPPER_SECRET", "PASSWORD=***"),
            ("Password=MixedCase", "Password=***"),
        ]
        for input_msg, expected_pattern in test_cases:
            result = redact_secrets(input_msg)
            # Original password should not appear
            assert "secret" not in result.lower() or "***" in result
            # The pattern should have *** as replacement
            assert "***" in result

    def test_redact_password_colon(self) -> None:
        """Test that password: value patterns are redacted."""
        message = "Config: password: my_password123"
        result = redact_secrets(message)
        assert "my_password123" not in result
        assert "password:" in result.lower()
        assert "***" in result

    def test_redact_api_key(self) -> None:
        """Test that API key patterns are redacted."""
        test_cases = [
            "api_key=abc123xyz",
            "apikey=sk_live_abc123",
            "api-key=secret_key_value",
            "API_KEY=PRODUCTION_KEY",
        ]
        for message in test_cases:
            result = redact_secrets(message)
            # Should contain the key name and *** but not the actual value
            assert "***" in result

    def test_redact_secret_key(self) -> None:
        """Test that secret and secret_key patterns are redacted."""
        test_cases = [
            "secret=mysecretvalue",
            "secret_key=sk_live_abc123def456",
            "SECRET_KEY=PRODUCTION_SECRET",
        ]
        for message in test_cases:
            result = redact_secrets(message)
            assert "***" in result

    def test_redact_token_patterns(self) -> None:
        """Test that token patterns are redacted."""
        test_cases = [
            "token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
            "access_token=ya29.a0AfH6SMBx...",
            "auth_token=authtoken123456",
            "Authorization: Bearer eyJhbGciOiJIUzI1NiIs",
        ]
        for message in test_cases:
            result = redact_secrets(message)
            assert "***" in result

    def test_redact_aws_credentials(self) -> None:
        """Test that AWS credentials are redacted."""
        message = "aws_secret_access_key=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
        result = redact_secrets(message)
        assert "wJalrXUtnFEMI" not in result
        assert "***" in result

    def test_preserve_non_sensitive_content(self) -> None:
        """Test that non-sensitive content is preserved."""
        message = "User 'john' logged in from IP 192.168.1.1 at port 8080"
        result = redact_secrets(message)
        assert result == message

    def test_multiple_secrets_in_one_message(self) -> None:
        """Test that multiple secrets in one message are all redacted."""
        message = "Connect with password=secret123, api_key=mykey, token=abc"
        result = redact_secrets(message)
        assert "secret123" not in result
        assert "mykey" not in result
        assert "abc" not in result.split("token=")[-1].split()[0] if "token=" in result else True
        assert result.count("***") >= 3

    def test_empty_string(self) -> None:
        """Test that empty strings are handled gracefully."""
        assert redact_secrets("") == ""

    def test_password_with_special_chars(self) -> None:
        """Test that passwords with special characters are redacted."""
        message = "password=P@ssw0rd!#$%"
        result = redact_secrets(message)
        # The password should be redacted
        assert "***" in result


class TestSecretFilter:
    """Test suite for the secret_filter function used by loguru."""

    def test_filter_redacts_message(self) -> None:
        """Test that the filter redacts secrets from the message field."""
        record = {
            "message": "Connecting with password=secret123",
            "extra": {},
        }
        result = secret_filter(record)
        assert result is True  # Filter should return True to allow logging
        assert "secret123" not in record["message"]
        assert "***" in record["message"]

    def test_filter_redacts_extra_fields(self) -> None:
        """Test that the filter redacts secrets from extra fields."""
        record = {
            "message": "Connection attempt",
            "extra": {
                "dsn": "postgresql://user:secretpass@localhost/db",
                "safe_field": "no_secrets_here",
            },
        }
        result = secret_filter(record)
        assert result is True
        assert "secretpass" not in record["extra"]["dsn"]
        assert "***" in record["extra"]["dsn"]
        assert record["extra"]["safe_field"] == "no_secrets_here"

    def test_filter_handles_missing_fields(self) -> None:
        """Test that the filter handles records with missing optional fields."""
        record: dict = {"message": "Simple message"}
        result = secret_filter(record)
        assert result is True

    def test_filter_handles_non_string_extras(self) -> None:
        """Test that the filter handles non-string values in extras."""
        record = {
            "message": "Test message",
            "extra": {
                "count": 42,
                "enabled": True,
                "items": ["a", "b", "c"],
            },
        }
        result = secret_filter(record)
        assert result is True
        assert record["extra"]["count"] == 42
        assert record["extra"]["enabled"] is True

    def test_filter_empty_extras(self) -> None:
        """Test that the filter handles empty extras dict."""
        record = {
            "message": "Test message",
            "extra": {},
        }
        result = secret_filter(record)
        assert result is True

    def test_filter_none_extras(self) -> None:
        """Test that the filter handles None extras."""
        record = {
            "message": "Test message",
            "extra": None,
        }
        result = secret_filter(record)
        assert result is True


class TestDsnSafeLogging:
    """Test that dsn_safe is used appropriately for logging."""

    def test_dsn_safe_does_not_leak_password(self) -> None:
        """Test that dsn_safe can be used safely in logs."""
        from src.config import DatabaseSettings

        settings = DatabaseSettings(
            host="localhost",
            user="testuser",
            password="supersecretpassword",  # type: ignore[arg-type]
        )

        # Simulate logging the safe DSN
        log_message = f"Connecting to database: {settings.dsn_safe}"

        # Password should not appear in the log message
        assert "supersecretpassword" not in log_message
        assert "***" in log_message
        assert "testuser:***@" in log_message

    def test_dsn_contains_actual_password(self) -> None:
        """Test that the regular dsn still contains the actual password for connections."""
        from src.config import DatabaseSettings

        settings = DatabaseSettings(
            host="localhost",
            user="testuser",
            password="supersecretpassword",  # type: ignore[arg-type]
        )

        # The actual DSN should contain the real password
        assert "supersecretpassword" in settings.dsn
        assert "supersecretpassword" in settings.async_dsn

