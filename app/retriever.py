"""Find the chunks that are most relevant to a question.

We turn every chunk into an embedding (a list of 384 numbers that captures its meaning)
once, at start-up. For each question we embed the question the same way and compare it
with every chunk using cosine similarity. The highest scores are the best matches.

The model, multilingual-e5-small, maps English and Hebrew into the same vector space,
so an English question can find a Hebrew passage. But it still prefers passages in the
same language as the question: for "How much does it cost to replace a zipper?" every
English chunk scored higher than the Hebrew repair-lab price list that holds the answer.
So we rank English and Hebrew chunks separately and keep the best few from each.
"""

import re
from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

from app.chunking import Chunk, load_chunks

MODEL_NAME = "intfloat/multilingual-e5-small"
HEBREW_LETTERS = re.compile(r"[֐-׿]")


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity, higher = more similar


def detect_language(text: str) -> str:
    """'he' if the text contains Hebrew letters, otherwise 'en'."""
    return "he" if HEBREW_LETTERS.search(text) else "en"


class Retriever:
    def __init__(self, chunks: list[Chunk] | None = None, model_name: str = MODEL_NAME):
        self.chunks = chunks if chunks is not None else load_chunks()
        self.languages = [detect_language(chunk.text) for chunk in self.chunks]
        self.model = SentenceTransformer(model_name)  # downloaded once (~470 MB), then cached
        # e5 models were trained with these prefixes: "passage: " for documents, "query: " for questions.
        texts = [f"passage: {chunk.text}" for chunk in self.chunks]
        # normalize_embeddings=True makes every vector length 1, so a dot product = cosine similarity.
        self.embeddings = self.model.encode(texts, normalize_embeddings=True)  # shape: (num_chunks, 384)

    def search(self, question: str, per_language: int = 3) -> list[SearchResult]:
        """Return the best `per_language` chunks in English and in Hebrew, best score first."""
        query = self.model.encode(f"query: {question}", normalize_embeddings=True)  # shape: (384,)
        scores = self.embeddings @ query          # one similarity score per chunk
        ranked = np.argsort(scores)[::-1]         # chunk indices, highest score first

        results: list[SearchResult] = []
        for language in ("en", "he"):
            best = [i for i in ranked if self.languages[i] == language][:per_language]
            results += [SearchResult(chunk=self.chunks[i], score=float(scores[i])) for i in best]
        return sorted(results, key=lambda r: r.score, reverse=True)


if __name__ == "__main__":
    # Quick check: python -m app.retriever "How much does standard delivery cost?"
    import sys

    question = " ".join(sys.argv[1:]) or "How much does standard delivery cost?"
    retriever = Retriever()
    print(f"Question: {question}\n")
    for result in retriever.search(question):
        print(f"{result.score:.3f}  {result.chunk.document}  |  {result.chunk.heading}")
