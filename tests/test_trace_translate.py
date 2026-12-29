import json

import pytest
import requests

from maritime_nsrl.trace_experiment import GLOSSARY
from maritime_nsrl.trace_monitor import INSTRUCTIONS
from maritime_nsrl.trace_translate import generate, validate_formula


class Response:
    status_code = 200

    def __init__(self, content):
        self.content = content

    def json(self):
        return {"choices": [{"message": {"content": self.content}}]}

    def raise_for_status(self):
        pass


def data():
    return {"instructions": dict(INSTRUCTIONS), "glossary": dict(GLOSSARY)}


def test_generate_repairs_rejects_and_keeps_failures_missing():
    calls = []
    outputs = iter([
        '{"ltl":"G(unknown)"}', '{"ltl":"G(in_field)"}',
        '{"ltl":"G(!collision)"}', '{"ltl":"F(grab & X(F(home)))"}',
        '{"ltl":"G(carrier_tagged_blue -> flag_lost_blue)"}',
        '{"error":"No grounded measure"}',
    ])

    def post(url, **kwargs):
        calls.append((url, kwargs))
        if len(calls) == 7:
            raise requests.Timeout("secret-token")
        return Response(next(outputs))

    candidates, audit = generate(data(), key="secret-token", post=post)
    assert set(candidates) == {"R1", "R2", "R3", "R4", "R5"}
    assert candidates["R1"] == "G(in_field)"
    assert candidates["R5"] is None
    assert audit["rules"]["R5"]["status"] == "rejected"
    assert audit["rules"]["R6"]["status"] == "error"
    attempts = audit["rules"]["R1"]["validation_attempts"]
    assert [a["valid"] for a in attempts] == [False, True]
    assert len(audit["rules"]["R1"]["attempts"]) == 2
    assert [len(a["request"]["messages"]) for a in audit["rules"]["R1"]["attempts"]] == [2, 4]
    assert calls[0][1]["headers"]["Authorization"] == "Bearer secret-token"
    assert "secret-token" not in json.dumps(audit)
    assert "Unknown propositions" in calls[1][1]["json"]["messages"][-1]["content"]
    for _, call in calls:
        prompt = json.dumps(call["json"]["messages"])
        assert "reference_formula" not in prompt
        assert "Trace proposition glossary" in prompt


def test_invalid_responses_are_not_rejections():
    def post(url, **kwargs):
        return Response('{"ltl":"G(in_field)","error":"ambiguous"}')

    candidates, audit = generate(data(), post=post)
    assert candidates == {}
    assert all(r["status"] == "error" and len(r["attempts"]) == 3
               for r in audit["rules"].values())


def test_glossary_and_formula_validation():
    with pytest.raises(ValueError, match="Glossary"):
        generate({"instructions": INSTRUCTIONS, "glossary": {"wrong": "wrong"}})
    for formula in ("", "G(", "G(unknown)", "G(in_field);"):
        with pytest.raises(ValueError):
            validate_formula(formula)
    assert validate_formula("G(grab -> X(home))").propositions == ("grab", "home")
    with pytest.raises(ValueError, match="Endpoint"):
        generate(data(), base_url="https://user:secret@example.com")
