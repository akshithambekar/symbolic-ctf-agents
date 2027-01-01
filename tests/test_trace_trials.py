import json
from threading import Lock

import requests

from maritime_nsrl.trace_trials import MODEL, run, run_trial
from maritime_nsrl.trace_experiment import GLOSSARY
from maritime_nsrl.trace_monitor import INSTRUCTIONS


class Response:
    status_code = 200

    def json(self):
        return {"provider": "test", "usage": {"cost": 0.012},
                "choices": [{"message": {"content": '{"ltl":"G(in_field)"}'}}]}

    def raise_for_status(self):
        pass


def data():
    return {"instructions": dict(INSTRUCTIONS), "glossary": dict(GLOSSARY)}


def test_trial_metadata_and_retry():
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            response = Response()
            response.json = lambda: {"choices": [{"message": {"content": "invalid"}}]}
            return response
        return Response()

    result = run_trial(data(), 1, "R1", "secret", post)
    assert result["status"] == "translated"
    assert result["formula"] == "G(in_field)"
    assert len(result["attempts"]) == 2
    assert result["attempts"][1]["cost_usd"] == 0.012
    assert result["attempts"][1]["provider"] == "test"
    assert result["attempts"][1]["status"] == 200
    assert result["attempts"][1]["latency_s"] >= 0
    assert calls[0]["json"]["model"] == MODEL
    assert "secret" not in json.dumps(result)


def test_resume_skips_completed_and_records_failures(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "instructions.json").write_text(json.dumps(data()))
    output = tmp_path / "output"
    calls = []
    lock = Lock()

    def post(url, **kwargs):
        with lock:
            calls.append(1)
        raise requests.Timeout("secret")

    run(source, output, "secret", post)
    rows = [json.loads(line) for line in (output / "trials.jsonl").read_text().splitlines()]
    assert len(rows) == len(calls) == 60
    assert all(row["status"] == "error" for row in rows)
    assert "secret" not in (output / "trials.jsonl").read_text()
    run(source, output, "secret", post)
    assert len(calls) == 60
    assert (output / "system_prompt.txt").exists()
    assert (output / "settings.json").exists()
