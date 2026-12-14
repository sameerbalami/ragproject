"""FastAPI service with one endpoint: POST /ask.

Run it with:  uvicorn app.main:app
Then open http://127.0.0.1:8000/docs to try it in the browser.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.llm import generate_answer
from app.retriever import Retriever

retriever: Retriever | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the embedding model and embed all chunks ONCE, when the server starts,
    # not on every request (that would add several seconds to each answer).
    global retriever
    retriever = Retriever()
    yield


app = FastAPI(
    title="Ask the Documents",
    description="Answers Tavor Trail Gear shoppers' questions (English or Hebrew) from the help-centre documents.",
    lifespan=lifespan,
)


# The request and response shapes. FastAPI checks incoming JSON against AskRequest
# (an empty or missing question gets a 422 error automatically) and makes sure the
# response has exactly these field names.
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000, examples=["How much does standard delivery cost?"])


class Source(BaseModel):
    document: str
    passage: str


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    sources: list[Source]


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    # A normal "def" (not "async def"): the Groq call blocks while it waits, and FastAPI
    # runs normal functions in a thread pool, so one slow call does not block other requests.
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="The question is empty.")

    results = retriever.search(question)
    try:
        response = generate_answer(question, results)
    except Exception as error:  # e.g. missing API key, rate limit, network problem
        raise HTTPException(status_code=502, detail=f"The language model could not be reached: {error}")
    return AskResponse(**response)


@app.get("/health")
def health() -> dict:
    """Quick check that the server is up and the documents are loaded."""
    return {"status": "ok", "chunks": len(retriever.chunks) if retriever else 0}
