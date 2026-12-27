"""Keep the finished captions of a document whose other captions failed.

A document stores its multimodal chunks only once every item has a description,
so one failed item used to discard the others. Their replies are kept as one
record per document in LightRAG's LLM cache, and a retry asks only for the rest.
Completing or deleting the document removes the record. So does a failure to
store the captions: the replies may be the cause, and the retry must ask again.
"""

import json
from contextvars import ContextVar

from lightrag.utils import compute_args_hash, generate_cache_key, logger


class CaptionResume:
    """The caption replies of one document."""

    def __init__(self, lightrag, doc_id: str):
        self._cache = getattr(lightrag, "llm_response_cache", None)
        settings = getattr(self._cache, "global_config", None) or {}
        self._enabled = bool(settings.get("enable_llm_cache_for_entity_extract"))
        self._record = generate_cache_key(
            "default", "caption", compute_args_hash(doc_id)
        )
        self._replies: dict[str, str] = {}

    async def load(self) -> None:
        if not self._enabled:
            return
        try:
            record = await self._cache.get_by_id(self._record)
            if record:
                self._replies = json.loads(record["return"])
        except Exception as exc:
            logger.warning(f"Could not read kept captions: {exc}")

    @staticmethod
    def key(args: tuple, kwargs: dict) -> str:
        return compute_args_hash(args, sorted(kwargs.items()))

    def get(self, key: str) -> str | None:
        return self._replies.get(key)

    def keep(self, key: str, reply: str) -> None:
        if self._enabled:
            self._replies[key] = reply

    async def persist(self) -> None:
        """Write the record to disk, for a retry in this or another process."""
        if not self._replies:
            return
        record = {
            "return": json.dumps(self._replies, ensure_ascii=False),
            "cache_type": "caption",
            "chunk_id": None,
            "original_prompt": "",
            "queryparam": None,
        }
        try:
            await self._cache.upsert({self._record: record})
            await self._cache.index_done_callback()
        except Exception as exc:
            logger.warning(f"Could not keep finished captions: {exc}")

    async def clear(self) -> None:
        """Remove the record from the cache and from disk."""
        if self._cache is None:
            return
        try:
            if await self._cache.get_by_id(self._record):
                await self._cache.delete([self._record])
                await self._cache.index_done_callback()
        except Exception as exc:
            logger.warning(f"Could not remove kept captions: {exc}")


# Set while a document is ingested. Direct processor calls keep nothing.
caption_resume: ContextVar[CaptionResume | None] = ContextVar(
    "raganything_caption_resume", default=None
)
