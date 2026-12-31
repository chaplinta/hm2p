"""Tests for the instance-profile check of ``scripts/ec2_utils.py`` (no AWS calls)."""

from __future__ import annotations

import sys
from pathlib import Path

import boto3
import pytest
from botocore.exceptions import ClientError, NoCredentialsError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import ec2_utils as eu  # noqa: E402


class _Iam:
    """Stand-in for the IAM client: returns a stored answer or raises a stored error."""

    def __init__(self, result) -> None:
        self.result = result
        self.asked: list[str] = []

    def get_instance_profile(self, InstanceProfileName: str):
        self.asked.append(InstanceProfileName)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _client_error(code: str) -> ClientError:
    """The error botocore raises when IAM answers with an error code."""
    return ClientError(
        {"Error": {"Code": code, "Message": f"{code} for this call"}}, "GetInstanceProfile"
    )


def test_profile_with_a_role_can_be_used() -> None:
    iam = _Iam({"InstanceProfile": {"Roles": [{"RoleName": "r"}]}})
    assert eu.instance_profile_problem("p", iam) is None
    assert iam.asked == ["p"]


def test_missing_profile_is_reported_as_not_found() -> None:
    text = eu.instance_profile_problem("p", _Iam(_client_error("NoSuchEntity")))
    assert text == "instance profile 'p' not found"


def test_profile_without_a_role() -> None:
    text = eu.instance_profile_problem("p", _Iam({"InstanceProfile": {"Roles": []}}))
    assert text == "instance profile 'p' has no role"


@pytest.mark.parametrize(
    ("error", "named"),
    [
        (_client_error("AccessDenied"), "AccessDenied"),
        (NoCredentialsError(), "NoCredentialsError"),
        (RuntimeError("no network"), "RuntimeError: no network"),
    ],
)
def test_a_question_that_failed_is_not_reported_as_not_found(error, named) -> None:
    text = eu.instance_profile_problem("p", _Iam(error))
    assert text.startswith("could not ask IAM whether instance profile 'p' exists")
    assert named in text
    assert "not found" not in text


def test_client_is_made_when_none_is_given(monkeypatch) -> None:
    iam = _Iam({"InstanceProfile": {"Roles": [{"RoleName": "r"}]}})
    made: list[str] = []

    def client(name: str, **kwargs):
        made.append(name)
        return iam

    monkeypatch.setattr(boto3, "client", client)
    assert eu.instance_profile_problem("p") is None
    assert made == ["iam"] and iam.asked == ["p"]


def test_a_client_that_cannot_be_made_is_a_failed_question(monkeypatch) -> None:
    def client(name: str, **kwargs):
        raise RuntimeError("profile of the shell not found in the config")

    monkeypatch.setattr(boto3, "client", client)
    text = eu.instance_profile_problem("p")
    assert text.startswith("could not ask IAM whether instance profile 'p' exists")
