"""Credential configuration regression tests; no model or network required."""
import pytest
from pydantic import ValidationError

from app.config import Settings


def test_default_development_mode():
    settings = Settings(_env_file=None)
    assert settings.deployment_mode == "development"
    assert len(settings.tenant_key_hashes) == 2


def test_duplicate_keys_rejected():
    with pytest.raises(ValidationError, match="distinct"):
        Settings(tenant_a_api_key="same", tenant_b_api_key="same", _env_file=None)


@pytest.mark.parametrize("key", ["short", "dev-" + "x" * 40, "test-" + "x" * 40, "change-me" + "x" * 40])
def test_production_rejects_weak_or_placeholder_keys(key):
    with pytest.raises(ValidationError, match="Production tenant keys"):
        Settings(deployment_mode="production", tenant_a_api_key=key, tenant_b_api_key="b" * 48, _env_file=None)


def test_production_accepts_distinct_long_keys():
    settings = Settings(deployment_mode="production", tenant_a_api_key="a" * 48, tenant_b_api_key="b" * 48, _env_file=None)
    assert len(settings.tenant_key_hashes) == 2
