"""A failed multimodal item must not discard the captions already paid for."""

import asyncio
import atexit
import itertools
import json
import uuid
from collections import Counter

import numpy as np
import pytest
from lightrag.utils import EmbeddingFunc, Tokenizer

from raganything import DocumentCancelledError, RAGAnything, RAGAnythingConfig
from raganything.base import DocStatus
from raganything.parser import MineruParser

ROWS = [f"row-{i}" for i in range(4)]
CONTENT = [
    {"type": "table", "table_body": f"{row} value", "page_idx": i}
    for i, row in enumerate(ROWS)
]


class ByteTokenizer:
    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, tokens):
        return bytes(tokens).decode("utf-8", errors="replace")


class CaptionModel:
    """Answers differently on every call, like a sampling model."""

    def __init__(self):
        self.calls = Counter()
        self.numbers = itertools.count(1)
        self.rejected = None
        self.malformed = {}  # entity fields to spoil in a row's next reply
        self.block = None
        self.blocked = asyncio.Event()

    async def __call__(self, prompt, system_prompt=None, **kwargs):
        if "detailed_description" not in str(prompt):
            return ""
        row = next(row for row in ROWS if row in prompt)
        self.calls[row] += 1
        if row == self.block:
            self.blocked.set()
            await asyncio.Event().wait()
        if row == self.rejected:
            raise RuntimeError("400 rejected by the provider")
        number = next(self.numbers)
        entity = {
            "entity_name": f"Table {number}",
            "entity_type": "table",
            "summary": f"Summary {number}.",
        }
        if row in self.malformed:
            entity.update(self.malformed.pop(row))
        return json.dumps(
            {
                "detailed_description": f"Description {number}.",
                "entity_info": entity,
            }
        )

    def take(self):
        calls, self.calls = dict(self.calls), Counter()
        return calls


@pytest.fixture
def make_rag(monkeypatch, tmp_path):
    monkeypatch.setattr(MineruParser, "check_installation", lambda self: True)

    async def embeddings(texts):
        return np.ones((len(texts), 8), dtype=np.float32)

    def make(model, **lightrag_kwargs):
        return RAGAnything(
            config=RAGAnythingConfig(
                working_dir=str(tmp_path / "rag"),
                parser_output_dir=str(tmp_path / "out"),
                display_content_stats=False,
            ),
            llm_model_func=model,
            embedding_func=EmbeddingFunc(
                embedding_dim=8, max_token_size=8192, func=embeddings
            ),
            lightrag_kwargs={
                "workspace": f"caption-resume-{uuid.uuid4().hex}",
                "tokenizer": Tokenizer("bytes", ByteTokenizer()),
                "chunk_token_size": 512,
                "chunk_overlap_token_size": 16,
                **lightrag_kwargs,
            },
        )

    return make


async def close(rag):
    await rag.finalize_storages()
    atexit.unregister(rag.close)
    workers = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    for task in workers:
        task.cancel()
    await asyncio.gather(*workers, return_exceptions=True)


def kept_captions(tmp_path):
    entries = {}
    for path in (tmp_path / "rag").rglob("kv_store_llm_response_cache.json"):
        entries.update(json.loads(path.read_text(encoding="utf-8")))
    return [key for key in entries if ":caption:" in key]


async def insert(rag, content=CONTENT, **kwargs):
    await rag.insert_content_list(content, doc_id="doc", **kwargs)


async def insert_rejected(rag, **kwargs):
    with pytest.raises(RuntimeError, match="1/4 multimodal items"):
        await insert(rag, **kwargs)


@pytest.mark.asyncio
async def test_retry_describes_only_the_failed_item(make_rag, tmp_path):
    model = CaptionModel()
    model.rejected = "row-2"
    rag = make_rag(model)
    try:
        await insert_rejected(rag)
        assert model.take() == {"row-0": 1, "row-1": 1, "row-2": 2, "row-3": 1}
        # On disk already, so a retry after a crash can use them.
        assert kept_captions(tmp_path)

        await insert_rejected(rag)
        assert model.take() == {"row-2": 2}
        status = await rag.lightrag.doc_status.get_by_id("doc")
        assert status["status"] == DocStatus.FAILED
        assert "1/4 multimodal items" in status["error_msg"]
        assert not status.get("chunks_list")

        model.rejected = None
        await insert(rag)
        assert model.take() == {"row-2": 1}
        assert await rag.is_document_fully_processed("doc")
        status = await rag.lightrag.doc_status.get_by_id("doc")
        assert len(status["chunks_list"]) == len(CONTENT)
        labels = await rag.lightrag.chunk_entity_relation_graph.get_all_labels()
        assert len(labels) == len(CONTENT)
        # Gone from disk before any shutdown hook runs.
        assert kept_captions(tmp_path) == []
    finally:
        await close(rag)


@pytest.mark.asyncio
async def test_healthy_run_leaves_no_captions_on_disk(make_rag, tmp_path):
    model = CaptionModel()
    rag = make_rag(model)
    try:
        await insert(rag)
        assert kept_captions(tmp_path) == []
    finally:
        await close(rag)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    [{"summary": ["a", "b"]}, {"summary": {"a": 1}}, {"summary": 5}]
    + [{"entity_type": ["table"]}],
)
async def test_malformed_reply_is_asked_for_again(make_rag, fields):
    model = CaptionModel()
    model.malformed["row-1"] = fields
    rag = make_rag(model)
    try:
        await insert(rag)
        assert model.take() == {**dict.fromkeys(ROWS, 1), "row-1": 2}
        assert await rag.is_document_fully_processed("doc")
    finally:
        await close(rag)


@pytest.mark.asyncio
async def test_retry_asks_again_for_a_malformed_reply(make_rag):
    model = CaptionModel()
    model.rejected, model.malformed["row-1"] = "row-2", {"summary": None}
    rag = make_rag(model)
    try:
        await insert_rejected(rag)
        model.take()
        model.rejected = None
        await insert(rag)
        assert model.take() == {"row-1": 1, "row-2": 1}
    finally:
        await close(rag)


@pytest.mark.asyncio
async def test_completion_removes_captions_of_replaced_content(make_rag, tmp_path):
    model = CaptionModel()
    model.rejected = "row-2"
    rag = make_rag(model)
    try:
        await insert_rejected(rag)
        model.rejected = None
        changed = [{**item, "table_body": item["table_body"] + "!"} for item in CONTENT]
        await insert(rag, changed)
        assert kept_captions(tmp_path) == []
    finally:
        await close(rag)
    assert kept_captions(tmp_path) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("through_lightrag", [False, True])
async def test_deleted_document_is_described_again(
    make_rag, tmp_path, through_lightrag
):
    model = CaptionModel()
    model.rejected = "row-2"
    rag = make_rag(model)
    try:
        await insert_rejected(rag)
        if through_lightrag:
            result = await rag.lightrag.adelete_by_doc_id("doc")
            assert result.status == "success"
        else:
            result = await rag.adelete_by_doc_id("doc")
            assert result["status"] == "success"
            assert kept_captions(tmp_path) == []
        model.rejected = None
        model.take()
        await insert(rag)
        assert model.take() == dict.fromkeys(ROWS, 1)
    finally:
        await close(rag)


@pytest.mark.asyncio
async def test_captions_that_could_not_be_stored_are_asked_for_again(make_rag):
    model = CaptionModel()
    model.rejected = "row-2"
    rag = make_rag(model)
    try:
        await insert_rejected(rag)
        model.rejected = None
        chunks = rag.lightrag.chunks_vdb
        upsert = chunks.upsert

        async def refuse(data):
            raise RuntimeError("400 rejected by the embedding provider")

        chunks.upsert = refuse
        with pytest.raises(RuntimeError, match="multimodal items"):
            await insert(rag)
        chunks.upsert = upsert
        model.take()
        await insert(rag)
        assert model.take() == dict.fromkeys(ROWS, 1)
        assert await rag.is_document_fully_processed("doc")
    finally:
        await close(rag)


@pytest.mark.asyncio
@pytest.mark.parametrize("force", [False, True])
async def test_graph_write_error_does_not_repeat_captions(make_rag, force):
    model = CaptionModel()
    rag = make_rag(model)
    try:
        await rag._ensure_lightrag_initialized()
        graph = rag.lightrag.chunk_entity_relation_graph
        upsert_node = graph.upsert_node

        async def fail_once(*args, **kwargs):
            graph.upsert_node = upsert_node
            raise ConnectionError("graph store dropped the connection")

        graph.upsert_node = fail_once
        await insert(rag, force_multimodal_reprocess=force)

        assert model.take() == dict.fromkeys(ROWS, 1)
        status = await rag.lightrag.doc_status.get_by_id("doc")
        assert len(status["chunks_list"]) == len(CONTENT)
    finally:
        await close(rag)


@pytest.mark.asyncio
@pytest.mark.parametrize("completed", [False, True])
async def test_force_reprocess_asks_the_model_again(make_rag, completed):
    model = CaptionModel()
    rag = make_rag(model)
    try:
        if completed:
            await insert(rag)
        else:
            model.rejected = "row-2"
            await insert_rejected(rag)
            model.rejected = None
        model.take()
        await insert(rag, force_multimodal_reprocess=True)
        assert model.take() == dict.fromkeys(ROWS, 1)
    finally:
        await close(rag)


@pytest.mark.asyncio
async def test_retry_can_be_cancelled(make_rag):
    model = CaptionModel()
    model.rejected = "row-2"
    rag = make_rag(model)
    try:
        await insert_rejected(rag)
        model.take()

        model.rejected, model.block = None, "row-2"
        retry = asyncio.create_task(insert(rag))
        await asyncio.wait_for(model.blocked.wait(), timeout=10)
        assert rag.cancel_document("doc")
        with pytest.raises(DocumentCancelledError):
            await asyncio.wait_for(retry, timeout=10)
        assert not await rag.is_document_fully_processed("doc")

        model.block = None
        model.take()
        await insert(rag)
        # The cancelled run is deleted before the document is ingested again.
        assert model.take() == dict.fromkeys(ROWS, 1)
        assert await rag.is_document_fully_processed("doc")
    finally:
        await close(rag)


@pytest.mark.asyncio
async def test_disabled_llm_cache_keeps_nothing(make_rag, tmp_path):
    model = CaptionModel()
    model.rejected = "row-2"
    rag = make_rag(model, enable_llm_cache_for_entity_extract=False)
    try:
        await insert_rejected(rag)
        assert kept_captions(tmp_path) == []
        model.take()
        await insert_rejected(rag)
        assert sum(model.take().values()) == len(CONTENT) + 1
    finally:
        await close(rag)


@pytest.mark.asyncio
async def test_broken_cache_does_not_fail_the_document(make_rag):
    model = CaptionModel()
    model.rejected = "row-2"
    rag = make_rag(model)
    try:
        await rag._ensure_lightrag_initialized()
        cache = rag.lightrag.llm_response_cache
        get_by_id, upsert = cache.get_by_id, cache.upsert

        async def broken_get(key):
            if ":caption:" in key:
                raise ConnectionError("cache is down")
            return await get_by_id(key)

        async def broken_upsert(data):
            if any(":caption:" in key for key in data):
                raise ConnectionError("cache is down")
            await upsert(data)

        cache.get_by_id, cache.upsert = broken_get, broken_upsert
        await insert_rejected(rag)
        model.rejected = None
        model.take()
        await insert(rag)

        assert model.take() == dict.fromkeys(ROWS, 1)
        status = await rag.lightrag.doc_status.get_by_id("doc")
        chunks = await rag.lightrag.text_chunks.get_by_ids(status["chunks_list"])
        assert len(chunks) == len(CONTENT)
        assert all("Description" in chunk["content"] for chunk in chunks)
    finally:
        await close(rag)
