"""Tool-calling agent: the model decides which retrieval / metadata calls to make before answering.

Every passage the agent retrieves gets a stable number. The final answer must cite those
numbers, and only passages that were actually cited are returned as sources.
"""

import json
import re

SYSTEM = """You are PolicyLens, an assistant for insurance analysts.
Answer questions about the uploaded policy documents using the tools provided.

Rules:
- Always call search_policy before answering a question about policy content.
- Use list_documents or get_document_metadata when you need to know which documents exist.
- Use only the retrieved passages. Never rely on outside knowledge of insurance.
- Cite every factual statement with the passage number in square brackets, e.g. [2].
- If the passages do not contain the answer, say that the documents do not cover it.
- Be concise."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": "Search the policy documents and return the most relevant numbered passages.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "doc_id": {"type": "string", "description": "Optional document id to restrict the search"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "List all indexed documents with their ids and page counts.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_document_metadata",
            "description": "Get metadata (pages, sections, upload time) for one document.",
            "parameters": {
                "type": "object",
                "properties": {"doc_id": {"type": "string"}},
                "required": ["doc_id"],
            },
        },
    },
]

_CITE = re.compile(r"\[(\d+)\]")
_LOOSE_CITE = re.compile(r"[\[【]\s*(\d+(?:\s*,\s*\d+)*)[^\]】\d]*[\]】]")


def _normalize_citations(text: str) -> str:
    """Rewrite citation variants such as 【1】, [1, 2] or [1†source] to plain [1][2]."""
    return _LOOSE_CITE.sub(
        lambda m: "".join(f"[{n}]" for n in re.findall(r"\d+", m.group(1))), text
    )


class Agent:
    def __init__(self, index, llm, max_steps: int = 4, top_k: int = 5):
        self.index, self.llm, self.max_steps, self.top_k = index, llm, max_steps, top_k

    def ask(self, question: str, doc_id: str | None = None) -> dict:
        passages: dict[str, dict] = {}  # chunk id -> numbered passage
        steps: list[dict] = []

        def search(query: str, restrict: str | None = None) -> str:
            hits = self.index.search(query, self.top_k, doc_id or restrict or None)
            lines = []
            for hit in hits:
                entry = passages.setdefault(hit["id"], {**hit, "n": len(passages) + 1})
                where = f'{hit["doc_name"]}, p.{hit["page"]}'
                if hit["section"]:
                    where += f', {hit["section"]}'
                lines.append(f'[{entry["n"]}] ({where}) {hit["text"]}')
            return "\n\n".join(lines) or "No matching passages."

        def run_tool(name: str, args: dict) -> str:
            if name == "search_policy":
                return search(str(args.get("query", "")), args.get("doc_id"))
            if name == "list_documents":
                docs = [{k: d[k] for k in ("id", "name", "pages")} for d in self.index.docs.values()]
                return json.dumps(docs)
            if name == "get_document_metadata":
                doc = self.index.docs.get(str(args.get("doc_id", "")))
                return json.dumps(doc) if doc else "Unknown doc_id."
            return f"Unknown tool: {name}"

        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        answer = ""
        for step in range(self.max_steps):
            last = step == self.max_steps - 1
            msg = self.llm.chat(messages, None if last else TOOLS)
            calls = msg.get("tool_calls") or []
            if calls and not last:
                messages.append(msg)
                for call in calls:
                    fn = call.get("function", {})
                    name, args = fn.get("name", ""), fn.get("arguments") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {}
                    result = run_tool(name, args)
                    steps.append({"tool": name, "args": args})
                    messages.append(
                        {"role": "tool", "tool_name": name, "tool_call_id": call.get("id"), "content": result}
                    )
                continue
            if not passages and not last:
                # The model tried to answer without evidence: retrieve for it and ask again.
                steps.append({"tool": "search_policy", "args": {"query": question}, "forced": True})
                evidence = search(question)
                messages.append(
                    {
                        "role": "user",
                        "content": f"Passages:\n{evidence}\n\nAnswer the question using only "
                        f"these passages and cite them like [1].\nQuestion: {question}",
                    }
                )
                continue
            answer = _normalize_citations((msg.get("content") or "").strip())
            break

        by_number = {p["n"]: p for p in passages.values()}
        cited = sorted({int(n) for n in _CITE.findall(answer)} & by_number.keys())
        sources = [
            {
                "n": n,
                **{k: by_number[n][k] for k in ("doc_id", "doc_name", "page", "section", "text", "score")},
            }
            for n in cited
        ]
        return {
            "answer": answer,
            "sources": sources,
            "grounded": bool(sources),
            "retrieved": len(passages),
            "steps": steps,
        }
