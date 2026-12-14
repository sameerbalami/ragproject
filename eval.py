"""Evaluate the service on every question in questions.json and print a score.

Run:  python eval.py

It sends each question to the real POST /ask endpoint (through FastAPI's TestClient,
so no separate server is needed) and checks three things:
  1. answerable  - does "answerable" match the expected value?
  2. source      - for answerable questions: is the expected document the FIRST source?
  3. answer      - does the answer contain the key facts (the numbers and times) of the
                   expected answer? Text in brackets in the expected answer is extra
                   context, not required, so it is ignored.
A question passes only if all of its checks pass.
"""

import json
import re
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

QUESTIONS_FILE = Path(__file__).parent / "questions.json"
NUMBER = re.compile(r"\d+(?::\d+)?")  # 25, 349, 9:30, 19:00 ...


def key_facts(expected_answer: str) -> list[str]:
    """The numbers in the expected answer, ignoring anything in (brackets)."""
    main_part = re.sub(r"\(.*?\)", "", expected_answer)
    return NUMBER.findall(main_part)


def contains_fact(answer: str, fact: str) -> bool:
    """True if the number appears on its own (so "2" does not match inside "25" or "12:00")."""
    return re.search(rf"(?<![\d:]){re.escape(fact)}(?![\d:])", answer) is not None


def evaluate(question: dict, response: dict) -> dict:
    checks = {"answerable": response["answerable"] == question["answerable"]}

    if question["answerable"]:
        sources = response["sources"]
        checks["source"] = bool(sources) and sources[0]["document"] == question["source_document"]
        facts = key_facts(question["expected_answer"])
        missing = [f for f in facts if not contains_fact(response["answer"], f)]
        checks["answer"] = not missing
    else:
        missing = []

    return {"checks": checks, "missing": missing, "passed": all(checks.values())}


def main() -> int:
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    passed = 0
    rows = []

    with TestClient(app) as client:  # "with" runs the start-up step that loads the model
        for q in questions:
            http = client.post("/ask", json={"question": q["question"]})
            if http.status_code != 200:
                print(f"{q['id']}: HTTP {http.status_code} {http.text}")
                rows.append((q, None, None))
                continue
            response = http.json()
            result = evaluate(q, response)
            passed += result["passed"]
            rows.append((q, response, result))

            status = "PASS" if result["passed"] else "FAIL"
            checks = "  ".join(f"{name}={'ok' if ok else 'X'}" for name, ok in result["checks"].items())
            print(f"\n[{status}] {q['id']} ({q['language']}): {q['question_in_english']}")
            print(f"   answer:   {response['answer']}")
            print(f"   expected: {q['expected_answer']}")
            print(f"   source:   {response['sources'][0]['document'] if response['sources'] else '(none)'}"
                  f"   expected: {q['source_document'] or '(none)'}")
            print(f"   checks:   {checks}" + (f"   missing facts: {result['missing']}" if result["missing"] else ""))

    print(f"\nScore: {passed}/{len(questions)} questions passed")

    # A markdown table to paste into the README "Results" section.
    print("\n| ID | Language | Question (English) | System answer | First source | Correct |")
    print("|---|---|---|---|---|---|")
    for q, response, result in rows:
        answer = response["answer"].replace("|", "/") if response else "(error)"
        source = response["sources"][0]["document"] if response and response["sources"] else "(none)"
        correct = "Yes" if result and result["passed"] else "No"
        print(f"| {q['id']} | {q['language']} | {q['question_in_english']} | {answer} | {source} | {correct} |")

    return 0 if passed == len(questions) else 1


if __name__ == "__main__":
    sys.exit(main())
