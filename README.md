# Ask the Documents: Tavor Trail Gear assistant

A small FastAPI service that answers shoppers' questions in **English or Hebrew** using only the store's 12 help-centre documents. Each answer says which passages it came from, and when the documents do not contain the answer the service says so instead of guessing.

**Score on `questions.json`: 6/6** (see [Results](#results)).

The original task brief is in [TASK_BRIEF.md](TASK_BRIEF.md).

## Setup and run

You need Python 3.10+ and a free Groq API key from https://console.groq.com/keys.

```bash
git clone https://github.com/sameerbalami/ragproject.git
cd ragproject
pip install -r requirements.txt
cp .env.example .env        # then open .env and put your key in GROQ_API_KEY
uvicorn app.main:app
```

These work in a macOS/Linux terminal and in Windows PowerShell. A virtual environment is recommended before `pip install`: `python -m venv .venv`, then `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\activate` (Windows).

The first start downloads the embedding model (~470 MB) once. Wait for `Application startup complete`, then ask a question from a second terminal:

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d "{\"question\": \"How much does standard delivery cost?\"}"
```

You can also open http://127.0.0.1:8000/docs and use **POST /ask → Try it out** in the browser.

To run the evaluation on all questions in `questions.json` (no server needed):

```bash
python eval.py
```

## Design

```
question ──► embed question ──► compare with all chunks ──► best 3 English + best 3 Hebrew chunks
                                                                        │
         response ◄── build sources ◄── LLM answers from these 6 passages only (JSON)
```

| Part | Choice | Why |
|---|---|---|
| Chunking | One chunk per markdown section (`##` / `###`), with the heading path at the start, e.g. `Shipping Policy > Delivery inside Israel > Standard delivery` | The documents are written as one topic per heading, so headings are natural boundaries. A fixed word count could cut a rule in half. The heading path gives short chunks like "- Costs 25 NIS." their context. Result: 100 chunks of 10–93 words. |
| Embedding model | `intfloat/multilingual-e5-small`, run locally with sentence-transformers | Free, runs on a CPU, ~470 MB, and puts English and Hebrew text with the same meaning close together, so an English question can find a Hebrew passage. |
| Vector store | None: the 100 embeddings are a NumPy array in memory, compared by cosine similarity | At this size a full search takes about a millisecond. A vector database (Chroma, FAISS) would add setup without any benefit. |
| Retrieval | Rank English and Hebrew chunks separately and keep the best 3 of each | The model prefers chunks in the question's own language. With a plain top 5, the English zipper question (q5) never reached its Hebrew answer. |
| LLM | `openai/gpt-oss-120b` on the Groq free tier, `temperature=0`, JSON mode | Free, fast (~2 s per answer), good at Hebrew. JSON mode lets the code read `answerable` reliably. The model is set with `GROQ_MODEL` in `.env`, so it can be changed without touching the code. |
| Not answerable | The LLM decides, and the service then returns a fixed "not found" message in the question's language, with no sources | Similarity scores cannot tell "related topic" from "contains the answer": for q6 the top chunk is about the Aravah 2 tent (score 0.885) but has no price. |
| Source order | Passages the LLM says it used come first, then the rest by score (5 at most) | The passage that holds the answer is always at the top, even when search ranked it lower. |

### Project layout

| File | What it does |
|---|---|
| `app/chunking.py` | Splits the documents into chunks |
| `app/retriever.py` | Embeds the chunks and finds the best ones for a question |
| `app/llm.py` | Asks the LLM for the answer and builds the response |
| `app/main.py` | FastAPI app: `POST /ask` and `GET /health` |
| `eval.py` | Runs every question in `questions.json` through `/ask` and prints a score |

## Results

Output of `python eval.py`. A question passes when `answerable` is right, the expected document is the **first** source, and the answer contains the key numbers of the expected answer.

| ID | Language | Question (English) | System answer | First source | Correct |
|---|---|---|---|---|---|
| q1 | en | How much does standard delivery cost, and from what order value is it free? | Standard delivery costs 25 NIS and is free for orders above 349 NIS. | en_02_shipping_policy.md | Yes |
| q2 | en | I am a Summit Club member. How many days do I have to return an item? | You have 30 days to return an item. | en_03_returns_and_refunds.md | Yes |
| q3 | he | What are the opening hours of the Be'er Sheva branch on a Tuesday? | הסניף בבאר שבע פתוח בימי ראשון עד חמישי מ‑9:30 עד 19:00, ולכן ביום שלישי השעות הן 9:30 עד 19:00. | he_01_branches_and_pickup.md | Yes |
| q4 | he | How much does it cost to rent a two-person tent per day, and what is the minimum rental period? | המחיר ליום לאוהל זוגי הוא 60 ₪, ותקופת ההשכרה המינימלית היא 2 ימים. | he_04_gear_rental.md | Yes |
| q5 | en | How much does it cost to replace a zipper at the repair lab? | Replacing a zipper costs 90 NIS. | he_03_repair_lab.md | Yes |
| q6 | en | What is the purchase price of the Ridgeline Aravah 2 tent? | Sorry, I could not find this information in the store's documents. | (none) | Yes |

**Score: 6/6.** I also checked a Hebrew question whose answer is only in an English document ("כמה עולה משלוח אקספרס?"); it answered 49 NIS in Hebrew from `en_02_shipping_policy.md`.

Stretch item: **(a) evaluation script** (`eval.py`).

## Decision log

**Decision 1:** I split the documents by headings because a fixed size can split the text in the middle, and then the pieces do not make any sense on their own.

**Decision 2:** I did not use a vector database because we have a small number of chunks (only 100), which can easily be handled by NumPy (searching all of them takes about 1 millisecond), and a vector database needs more code.

**Decision 3:** The LLM decides if a question can be answered, because the search only finds the chunks with the highest similarity scores. The LLM then reads them and looks for exactly what the question asks for. If it finds it, it gives an answer; if not, it says the question cannot be answered. (For example, for the Aravah 2 tent price, the top chunk was about that tent and had a high score, 0.885, but it had no price in it.)

**What did not work:** At first, I took the top 5 most similar chunks, and the zipper question did not work because the answer was in Hebrew, and the search preferred English chunks for an English question, so all 5 chunks were English. I fixed it by taking the 3 most similar chunks from English and the 3 most similar from Hebrew.

## Limitations

- **Evaluation checks numbers only.** `eval.py` passes an answer if it contains the expected numbers. That fits these price and time questions, but a yes/no or descriptive answer would need an LLM judge or a person to check it.
- **Only six test questions.** With more time I would write 20–30 more, including Hebrew questions answered from English documents and more unanswerable ones.
- **Per-language retrieval is a workaround.** A stronger multilingual model (for example `bge-m3`), or translating the question into the other language before searching, could remove the need for it. Adding keyword search (BM25) next to embeddings would also help with exact product names.
- **Long sections are not split.** Every section here is short (93 words at most); a long help page would need a second split by paragraph.
- **Depends on one external API.** If Groq is down or rate-limited, `/ask` returns HTTP 502. A fallback model (another free API or local Ollama) would make it more reliable.
- **No conversation memory.** Each question is answered on its own; follow-up questions like "and for express?" are not understood.
- **Embeddings are rebuilt at every start-up** (about 10 seconds). For many documents they should be saved to disk.
