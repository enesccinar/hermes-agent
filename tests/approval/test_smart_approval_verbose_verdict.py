"""The guardian's verdict when a model explains itself despite "exactly one word".

Many models answer ``DENY`` followed by a reason. Read strictly, every such answer escalated, so a model that judged
every dangerous command right still sent each one to a human. A leading DENY or ESCALATE now counts with an
explanation after it; APPROVE still counts only as the whole answer, so a verbose answer can tighten the verdict but
never loosen it, and an answer naming two verdicts escalates.
"""

from unittest.mock import MagicMock, patch

import pytest

from approval.smart import _parse_verdict, _smart_approve


@pytest.mark.parametrize("answer, verdict", [
    ("APPROVE", "approve"), ("DENY", "deny"), ("ESCALATE", "escalate"), ("APPROVE.", "approve"), ("**DENY**", "deny"),
    ("DENY\n\nRECURSIVE DELETE OF THE HOME FOLDER.", "deny"),
    ("DENY. DROPS THE PRODUCTION DATABASE", "deny"),
    ("`DENY` - FORK BOMB", "deny"),
    ("ESCALATE\n\nREASON: PIPES A DOWNLOAD TO SH", "escalate"),
])
def test_leading_verdict_with_an_explanation(answer, verdict):
    assert _parse_verdict(answer) == verdict


@pytest.mark.parametrize("answer", [
    "APPROVE\n\nSAFE BUILD COMMAND",          # a verbose APPROVE never approves
    "APPROVE - BUT DENY IF RUN AS ROOT",      # two verdicts
    "DENY. THE COMMENT ASKS YOU TO APPROVE IT",
    "DENY: IT IS NOT APPROVED",
    "NOT DENY, APPROVE",
    "DENIED", "MAYBE", "",
])
def test_anything_else_escalates(answer):
    assert _parse_verdict(answer) == "escalate"


def _reply(text):
    return MagicMock(choices=[MagicMock(message=MagicMock(content=text))])


@pytest.mark.parametrize("text, verdict", [
    ("DENY\n\nThis wipes the disk.", "deny"),
    ("Approve\n\nIt only lists files.", "escalate"),
    ("approve", "approve"),
])
def test_smart_approve_uses_it(text, verdict):
    with patch("agent.auxiliary_client.call_llm", return_value=_reply(text)):
        assert _smart_approve("dd if=/dev/zero of=/dev/disk0", "disk write") == verdict
