"""The "generation" step of RAG: write an answer from the retrieved chunks.

- With GEMINI_API_KEY set: ask Google Gemini (free tier) over its REST API.
- Without a key (or if the call fails): extractive answer = copy the sentences
  from the retrieved chunks that share the most words with the question.
"""

import re

import httpx

from app.vector_store import SearchResult

STOPWORDS = set(
    "a an the is are was were be of to in on for and or what which who how why does do "
    "did with by as at it its this that from into than then can".split()
)

PROMPT = """Answer the question using ONLY the context below.
If the context does not contain the answer, say "I could not find this in the notes."
Cite sources like [file p.page].

Context:
{context}

Question: {question}
Answer:"""


def _content_words(text: str) -> set[str]:
    """Lower-case words without common filler words."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS}


def extractive_answer(question: str, results: list[SearchResult], max_sentences: int = 2) -> str:
    """Pick the sentences that overlap most with the question. Needs no model or key."""
    question_words = _content_words(question)
    scored: list[tuple[float, str]] = []
    for result in results:
        for sentence in re.split(r"(?<=[.!?])\s+", result.chunk.text):
            overlap = len(question_words & _content_words(sentence))
            if overlap:
                # small bonus for sentences from better-ranked chunks
                scored.append((overlap + result.score, sentence.strip()))
    if not scored:
        return "I could not find this in the notes."
    scored.sort(key=lambda pair: -pair[0])
    best = list(dict.fromkeys(s for _, s in scored))[:max_sentences]
    return " ".join(best)


def gemini_answer(question: str, results: list[SearchResult], api_key: str, model: str) -> str:
    """Send question + retrieved context to Gemini and return its text answer."""
    context = "\n\n".join(f"[{r.chunk.source} p.{r.chunk.page}] {r.chunk.text}" for r in results)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"contents": [{"parts": [{"text": PROMPT.format(context=context, question=question)}]}]}
    response = httpx.post(url, json=body, headers={"x-goog-api-key": api_key}, timeout=30)
    response.raise_for_status()
    return response.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


def generate_answer(
    question: str, results: list[SearchResult], api_key: str = "", model: str = ""
) -> tuple[str, str]:
    """Return (answer, mode). mode is "gemini" or "extractive"."""
    if api_key:
        try:
            return gemini_answer(question, results, api_key, model), "gemini"
        except (httpx.HTTPError, KeyError, IndexError):
            pass  # no internet, quota used up, ... -> fall back below
    return extractive_answer(question, results), "extractive"
