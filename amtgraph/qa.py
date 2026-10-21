"""Answer generation from retrieved excerpts and a reference-guided LLM judge."""

from __future__ import annotations

import json
from dataclasses import dataclass

from amtgraph.chunking import Chunk
from amtgraph.llm import ChatModel

ANSWER_MAX_TOKENS = 200
JUDGE_MAX_TOKENS = 40

ANSWER_SYSTEM = """You answer aircraft maintenance questions using only the numbered handbook excerpts provided.
Answer every part of the question in at most three sentences, copying exact values and names from the excerpts.
Cite the numbers of the excerpts you used. If the excerpts do not contain the answer, say so.
Write only the final answer: do not describe the question, the excerpts or your reasoning."""

ANSWER_SCHEMA = {"type": "object",
                 "properties": {"answer": {"type": "string"}, "citations": {"type": "array", "items": {"type": "integer"}}},
                 "required": ["answer", "citations"]}

JUDGE_SYSTEM = """You grade an answer to an aircraft maintenance question against a reference answer.
"correct": the answer states every part of the reference answer without contradicting it (extra correct detail is fine).
"partial": it states some parts correctly but misses or gets others wrong.
"incorrect": it misses the main point, contradicts the reference, or says the information is not available."""

JUDGE_SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["correct", "partial", "incorrect"]}},
                "required": ["verdict"]}


@dataclass
class Answer:
    text: str
    citations: list[int]
    parse_ok: bool
    latency_s: float
    cached: bool


def format_excerpts(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{i}] ({c.header})\n{c.text}" for i, c in enumerate(chunks, start=1))


def answer_question(llm: ChatModel, question: str, context: list[Chunk]) -> Answer:
    """One cached LLM call: JSON {answer, citations} from the numbered excerpts."""
    msgs = [{"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": f"Excerpts:\n{format_excerpts(context)}\n\nQuestion: {question}"}]
    reply = llm.chat(msgs, ANSWER_SCHEMA, ANSWER_MAX_TOKENS)
    try:
        d = json.loads(reply.text)
        return Answer(str(d.get("answer", "")).strip(), [int(x) for x in d.get("citations", []) if isinstance(x, (int, float))],
                      True, reply.latency_s, reply.cached)
    except (json.JSONDecodeError, TypeError, ValueError):
        return Answer(reply.text.strip(), [], False, reply.latency_s, reply.cached)


def judge_answer(llm: ChatModel, question: str, reference: str, answer: str) -> tuple[str, float, bool]:
    """Verdict correct | partial | incorrect (or 'unparsed'), the model seconds and whether it came from the cache."""
    msgs = [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": f"Question: {question}\nReference answer: {reference}\nAnswer to grade: {answer}"}]
    reply = llm.chat(msgs, JUDGE_SCHEMA, JUDGE_MAX_TOKENS)
    try:
        v = json.loads(reply.text).get("verdict", "unparsed")
    except json.JSONDecodeError:
        v = "unparsed"
    return v, reply.latency_s, reply.cached
