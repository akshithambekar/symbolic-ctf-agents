"""Translate saved trace instructions with the direct JSON translator."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from urllib.parse import urlsplit

from lark import UnexpectedInput
import requests

from .logic import PARSER, atoms
from .trace_experiment import GLOSSARY
from .trace_monitor import INSTRUCTIONS, PROPOSITIONS
from .translation import translate

MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
ENDPOINT = "https://openrouter.ai/api/v1"
SYSTEM = """Translate the supplied maritime CTF instruction into LTLf over the
propositions in the supplied glossary. Return only JSON with exactly one field,
{"ltl":"formula"} or {"error":"reason"} when the instruction has no exact
translation. Use ! & | -> X U F G and parentheses. X is strong next, U is
strong until, and F and G range over the remaining finite trace, including
the current step. Use only glossary proposition names. Do not invent
propositions or silently weaken an instruction.
"""


@dataclass(frozen=True)
class Formula:
    formula: str
    propositions: tuple

    def report(self):
        return {"propositions": list(self.propositions)}


def validate_formula(formula):
    if not isinstance(formula, str) or not 0 < len(formula) <= 2000:
        raise ValueError("Formula must contain 1 to 2000 characters")
    try:
        names = atoms(PARSER.parse(formula))
    except (UnexpectedInput, RecursionError) as exc:
        raise ValueError("Invalid LTLf syntax") from exc
    unknown = names - PROPOSITIONS
    if unknown:
        raise ValueError(f"Unknown propositions: {sorted(unknown)}")
    return Formula(formula, tuple(sorted(names)))


def redact(value, secret):
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]") if secret else value
    if isinstance(value, list):
        return [redact(item, secret) for item in value]
    if isinstance(value, dict):
        return {redact(key, secret): redact(item, secret) for key, item in value.items()}
    return value


def generate(data, model=MODEL, base_url=ENDPOINT, key=None, post=None, checkpoint=None, rules=None):
    """Omit failed requests and reserve JSON null for explicit rejections."""
    instructions = data["instructions"]
    glossary = data["glossary"]
    if instructions != INSTRUCTIONS:
        raise ValueError("Expected the current six trace instructions")
    if glossary != GLOSSARY:
        raise ValueError("Glossary differs from the current trace suite")
    if rules is not None and not set(rules) <= set(instructions):
        raise ValueError("Unknown rule")
    url = urlsplit(base_url)
    if (url.scheme not in ("http", "https") or not url.netloc
            or url.username or url.password or url.query or url.fragment):
        raise ValueError("Endpoint must be an HTTP URL without credentials, query or fragment")
    candidates, records = {}, {}
    audit = {"model": model, "endpoint": base_url, "system_prompt": SYSTEM, "rules": records}
    send = post or requests.post
    for rule, instruction in instructions.items():
        if rules is not None and rule not in rules:
            continue
        attempts = []

        def capture(url, **kwargs):
            if model == "nvidia/nemotron-3.5-lightning:free" and base_url == ENDPOINT:
                kwargs["json"].update(max_tokens=512, reasoning={"enabled": False})
            # Headers carry credentials and are never recorded.
            record = {"request": deepcopy(kwargs["json"]), "status": None, "response": None,
                      "cost_usd": None, "provider": None}
            attempts.append(record)
            start = time.monotonic()
            try:
                response = send(url, **kwargs)
                record["status"] = response.status_code
                try:
                    body = response.json()
                    record["cost_usd"] = (body.get("usage") or {}).get("cost")
                    record["provider"] = body.get("provider")
                    if body.get("error"):
                        record["error"] = body["error"].get("message", "Provider error")
                    choices = body.get("choices") or []
                    record["response"] = choices[0].get("message", {}).get("content") if choices else None
                except (ValueError, TypeError, AttributeError, IndexError):
                    record["error"] = "Invalid provider response"
                return response
            except requests.RequestException as exc:
                record["error"] = type(exc).__name__
                raise
            finally:
                record["latency_s"] = time.monotonic() - start

        context = ("Trace proposition glossary:\n" + json.dumps(glossary, sort_keys=True)
                   + "\nInstruction:\n" + instruction)
        record = {"instruction": instruction, "attempts": attempts}
        records[rule] = record
        try:
            result = translate(context, backend="llm", model=model, base_url=base_url,
                               logic_backend="dfa", system_prompt=SYSTEM,
                               formula_validator=validate_formula, post=capture,
                               allow_rejection=True, api_key=key)
            candidates[rule] = result["ltl"]
            record["status"] = "rejected" if result["ltl"] is None else "translated"
            record["validation_attempts"] = result["attempts"]
            record["validation"] = result["validation"]
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError) as exc:
            record["status"] = "error"
            # HTTP exception strings can include provider URLs and credentials.
            record["error"] = type(exc).__name__ if isinstance(exc, requests.RequestException) else str(exc)
        if checkpoint:
            checkpoint(rule, redact(candidates, key), redact(audit, key))
    return redact(candidates, key), redact(audit, key)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="run directory containing instructions.json")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--base-url", default=ENDPOINT)
    args = parser.parse_args(argv)
    candidates_path = args.run / "candidates.json"
    audit_path = args.run / "translation.json"
    if candidates_path.exists() or audit_path.exists():
        parser.error("candidates.json or translation.json already exists")
    key_name = "OPENROUTER_API_KEY" if args.base_url.rstrip("/") == ENDPOINT else "LTL_API_KEY"
    key = os.environ.get(key_name)
    if not key:
        parser.error(f"set {key_name} before running")
    data = json.loads((args.run / "instructions.json").read_text())

    def checkpoint(rule, candidates, audit):
        if len(audit["rules"]) == 1:
            audit_path.touch(exist_ok=False)
            candidates_path.touch(exist_ok=False)
        for path, value in ((audit_path, audit), (candidates_path, candidates)):
            with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
                json.dump(value, stream, indent=2, allow_nan=False)
                stream.write("\n")
            Path(stream.name).replace(path)
        print(f"{rule} {audit['rules'][rule]['status']}", flush=True)

    candidates, _ = generate(data, args.model, args.base_url, key, checkpoint=checkpoint)
    print(f"Saved {len(candidates)}/6 candidates to {candidates_path}")
    print(f"Translation audit: {audit_path}")
    if len(candidates) != len(INSTRUCTIONS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
