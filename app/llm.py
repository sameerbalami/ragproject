"""Turn the retrieved passages into a short answer with an LLM (Groq, free tier).

The LLM gets the question and the numbered passages from the retriever, and must reply
in JSON with three fields:
  - answerable:    true only if the passages contain the answer
  - answer:        a short answer, based only on the passages
  - used_passages: the numbers of the passages the answer came from
We then build the API response from that JSON. The passages the LLM used go first in
"sources", so the passage that holds the answer is always at the top.
"""

import json
import os

from dotenv import load_dotenv
from groq import Groq

from app.retriever import SearchResult, detect_language

load_dotenv()  # reads GROQ_API_KEY (and optional GROQ_MODEL) from the .env file

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_SOURCES = 5

LANGUAGE_NAMES = {"en": "English", "he": "Hebrew"}

# Fixed replies when the documents do not contain the answer, so the system never guesses.
NOT_FOUND = {
    "en": "Sorry, I could not find this information in the store's documents.",
    "he": "מצטערים, המידע הזה לא מופיע במסמכים של החנות.",
}

SYSTEM_PROMPT = """You are the help-centre assistant of Tavor Trail Gear, an outdoor equipment store.
Answer the customer's question using ONLY the numbered passages you are given.

Rules:
- The passages can be in English or Hebrew. Read all of them, whatever language the question is in.
- If the passages do not clearly contain the answer, set "answerable" to false. Never guess,
  and never use outside knowledge, even if the question sounds easy.
- If only part of the question is answered, answer that part and say what is missing.
- Keep the answer short: one to three sentences, with the exact numbers, prices and times from the passages.
- Write the answer in {language}.

Reply with JSON only, in exactly this form:
{{"answerable": true or false, "answer": "...", "used_passages": [passage numbers]}}"""


def _format_passages(results: list[SearchResult]) -> str:
    return "\n\n".join(
        f"[{number}] (from {result.chunk.document})\n{result.chunk.text}"
        for number, result in enumerate(results, start=1)
    )


def _build_sources(results: list[SearchResult], used: list[int]) -> list[dict]:
    """Passages the LLM used first (in the order it gave them), then the remaining ones by score."""
    valid = [n for n in dict.fromkeys(used) if isinstance(n, int) and 1 <= n <= len(results)]  # no duplicates
    used_results = [results[n - 1] for n in valid]
    other_results = [r for r in results if r not in used_results]
    ordered = used_results + other_results
    return [
        {"document": r.chunk.document, "passage": r.chunk.text}
        for r in ordered[:MAX_SOURCES]
    ]


def generate_answer(question: str, results: list[SearchResult]) -> dict:
    """Return the response for /ask: {"answer", "answerable", "sources"}."""
    language = detect_language(question)

    client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=30)  # never wait forever
    completion = client.chat.completions.create(
        model=MODEL,
        temperature=0,  # same question -> same answer; no creativity needed
        response_format={"type": "json_object"},  # forces valid JSON
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT.format(language=LANGUAGE_NAMES[language])},
            {"role": "user", "content": f"Passages:\n\n{_format_passages(results)}\n\nQuestion: {question}"},
        ],
    )

    try:
        reply = json.loads(completion.choices[0].message.content)
    except (json.JSONDecodeError, TypeError):
        reply = {}  # treated as "not answerable" below: better to say "I don't know" than to guess

    answerable = reply.get("answerable") is True and bool(reply.get("answer"))
    used = reply.get("used_passages") or []

    if not answerable:
        # No passage supports an answer, so we return no sources.
        return {"answer": NOT_FOUND[language], "answerable": False, "sources": []}

    return {
        "answer": reply["answer"].strip(),
        "answerable": True,
        "sources": _build_sources(results, used),
    }


if __name__ == "__main__":
    # Quick check: python -m app.llm "How much does it cost to replace a zipper?"
    import sys

    from app.retriever import Retriever

    question = " ".join(sys.argv[1:]) or "How much does standard delivery cost?"
    retriever = Retriever()
    response = generate_answer(question, retriever.search(question))
    print(json.dumps(response, ensure_ascii=False, indent=2))
