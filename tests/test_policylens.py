from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agent import Agent
from app.config import Settings
from app.index import BM25, HybridIndex, rrf, tokenize
from app.ingest import chunk_pages, extract_pages, is_heading
from app.llm import LLMUnavailable
from app.main import create_app

SAMPLE = Path(__file__).parent.parent / "sample_docs" / "homeowners_policy.txt"


class ScriptedLLM:
    """Replays a fixed list of assistant messages and records what it was sent."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, tools=None):
        self.calls.append({"messages": list(messages), "tools": tools})
        return self.replies.pop(0)


def tool_call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


@pytest.fixture
def index(tmp_path):
    idx = HybridIndex(Settings(data_dir=tmp_path, embed_backend="hash"))
    idx.add_document(SAMPLE)
    return idx


def test_heading_detection():
    assert is_heading("SECTION 3 - EXCLUSIONS")
    assert is_heading("Section 2 - Covered Perils")
    assert not is_heading("We do not cover loss caused by flood.")


def test_chunks_keep_page_and_section():
    pages = extract_pages(SAMPLE)
    assert len(pages) == 3
    chunks = chunk_pages("d1", "policy", pages, size=60, overlap=15)
    assert {c.page for c in chunks} == {1, 2, 3}
    flood = next(c for c in chunks if "flood" in c.text.lower() and "EXCLUSIONS" in c.section.upper())
    assert flood.page == 2
    assert all(len(c.text.split()) <= 60 for c in chunks)


def test_bm25_and_rrf():
    bm25 = BM25([tokenize("flood water damage"), tokenize("fire and smoke"), tokenize("theft of jewelry")])
    scores = bm25.scores(tokenize("flood"))
    assert max(scores, key=scores.get) == 0
    fused = rrf([[2, 0, 1], [2, 1, 0]])
    assert max(fused, key=fused.get) == 2


def test_hybrid_search_finds_relevant_page(index):
    hits = index.search("what is the deductible for windstorm or hail", k=3)
    assert hits and "deductible" in hits[0]["text"].lower()
    assert hits[0]["page"] == 3
    assert index.search("flood", k=3, doc_id="missing") == []


def test_index_persists_and_dedupes(index, tmp_path):
    assert index.add_document(SAMPLE)["id"] == next(iter(index.docs))
    assert len(index.docs) == 1
    reloaded = HybridIndex(Settings(data_dir=tmp_path, embed_backend="hash"))
    assert len(reloaded.chunks) == len(index.chunks)
    assert reloaded.search("jewelry theft limit", k=1)
    assert reloaded.delete_document(next(iter(reloaded.docs)))
    assert reloaded.chunks == []


def test_agent_uses_tools_and_returns_only_cited_sources(index):
    llm = ScriptedLLM(
        tool_call("list_documents"),
        tool_call("search_policy", query="flood exclusion"),
        {"role": "assistant", "content": "Flood damage is excluded [1]. See also [99]."},
    )
    result = Agent(index, llm).ask("Is flood damage covered?")
    assert result["grounded"]
    assert [s["n"] for s in result["sources"]] == [1]  # [99] was never retrieved
    assert [s["tool"] for s in result["steps"]] == ["list_documents", "search_policy"]
    tool_msgs = [m for m in llm.calls[-1]["messages"] if m["role"] == "tool"]
    assert "[1]" in tool_msgs[-1]["content"]


def test_agent_forces_retrieval_when_model_skips_tools(index):
    llm = ScriptedLLM(
        {"role": "assistant", "content": "Probably yes."},
        {"role": "assistant", "content": "Jewelry theft is limited to $2,500 [1]."},
    )
    result = Agent(index, llm).ask("What is the theft limit for jewelry?")
    assert result["steps"][0]["forced"]
    assert result["grounded"] and "2,500" in result["answer"]


def test_citation_variants_are_normalized(index):
    llm = ScriptedLLM(
        tool_call("search_policy", query="flood exclusion"),
        {"role": "assistant", "content": "Flood is excluded 【1】 and so is earthquake [1, 2] [2†source]."},
    )
    result = Agent(index, llm).ask("Is flood covered?")
    assert result["answer"] == "Flood is excluded [1] and so is earthquake [1][2] [2]."
    assert [s["n"] for s in result["sources"]] == [1, 2]


def test_agent_flags_uncited_answer(index):
    llm = ScriptedLLM(tool_call("search_policy", query="pets"), {"role": "assistant", "content": "Not covered."})
    result = Agent(index, llm).ask("Are pets covered?")
    assert not result["grounded"] and result["sources"] == []


def test_openai_compat_client_and_provider_selection(monkeypatch):
    import httpx

    from app.llm import OllamaClient, OpenAICompatClient, make_llm

    sent = {}

    def fake_post(url, json, headers, timeout):
        sent.update(url=url, body=json, headers=headers)
        reply = {"choices": [{"message": {"role": "assistant", "content": "ok [1]"}}]}
        return httpx.Response(200, json=reply, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    client = make_llm(Settings(llm_provider="groq", llm_api_key="k", llm_model="m"))
    assert isinstance(client, OpenAICompatClient)
    call = {"id": "c1", "type": "function", "function": {"name": "search_policy", "arguments": "{}"}}
    msg = client.chat(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_name": "search_policy", "tool_call_id": "c1", "content": "[1] text"},
        ],
        tools=[{"type": "function"}],
    )
    assert msg["content"] == "ok [1]"
    assert sent["url"].endswith("/chat/completions") and sent["headers"]["Authorization"] == "Bearer k"
    assert sent["body"]["messages"][2] == {"role": "tool", "content": "[1] text", "tool_call_id": "c1"}
    assert sent["body"]["messages"][1]["tool_calls"] == [call]

    assert isinstance(make_llm(Settings()), OllamaClient)
    with pytest.raises(RuntimeError):
        make_llm(Settings(llm_provider="groq"))


def test_api_end_to_end(tmp_path):
    class Down:
        def chat(self, messages, tools=None):
            raise LLMUnavailable("offline")

    settings = Settings(data_dir=tmp_path, embed_backend="hash")
    client = TestClient(create_app(settings, llm=Down()))
    assert client.get("/").status_code == 200
    assert client.post("/ask", json={"question": "x"}).status_code == 409
    assert client.post("/documents", files={"file": ("bad.exe", b"x")}).status_code == 415

    created = client.post("/documents", files={"file": ("policy.txt", SAMPLE.read_bytes())})
    assert created.status_code == 201
    doc_id = created.json()["id"]
    assert client.get(f"/documents/{doc_id}").json()["pages"] == 3

    results = client.post("/search", json={"query": "earthquake", "k": 2}).json()["results"]
    assert results and "earthquake" in results[0]["text"].lower()

    assert client.post("/ask", json={"question": "Is flood covered?"}).status_code == 503
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get("/health").json()["documents"] == 0
