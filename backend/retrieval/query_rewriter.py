"""Multi-query expansion and rewriting powered by LiteLLM."""

from __future__ import annotations

import json
import logging
from typing import List, Optional

from backend.config import Settings, get_settings

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a search query optimizer for a hybrid RAG system.
Given a user question, generate {count} diverse semantic search query variations
that capture synonyms, domain terminology, and alternative phrasings.
Return ONLY a JSON array of strings, with no commentary or markdown fences."""


class QueryRewriter:
    """Generates semantic query variations while always preserving the original query."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    async def rewrite(self, query: str, num_variations: Optional[int] = None) -> List[str]:
        """Return [original_query, variation_1, variation_2, ...].

        Falls back gracefully to `[query]` if rewriting is disabled or LLM calls fail.
        """
        count = self.settings.multi_query_count if num_variations is None else num_variations
        original = query.strip()
        if not original or count <= 0:
            return [original] if original else []

        try:
            import litellm

            litellm.drop_params = True
            call_kwargs = {
                "model": self.settings.primary_llm_model,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT.format(count=count)},
                    {"role": "user", "content": original},
                ],
                "temperature": 0.2,
                "max_tokens": 200,
                "timeout": min(10, self.settings.llm_timeout_seconds),
            }
            if self.settings.llm_api_base and self.settings.primary_llm_model.startswith("ollama/"):
                call_kwargs["api_base"] = self.settings.llm_api_base
            response = await litellm.acompletion(**call_kwargs)
            content = (response.choices[0].message.content or "").strip()
            variations = self._parse_variations(content, original, count)
            return [original, *variations]
        except Exception as exc:
            logger.warning("Query rewriting unavailable (%s); using original query only.", exc)
            return [original]

    @staticmethod
    def _parse_variations(raw: str, original: str, count: int) -> List[str]:
        """Parse a JSON array (or newline list) of query variations."""
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
            cleaned = "\n".join(lines).strip()

        candidates: List[str] = []
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                candidates = [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            candidates = [
                ln.lstrip("-*0123456789. ").strip()
                for ln in cleaned.splitlines()
                if ln.strip()
            ]

        seen = {original.lower()}
        unique: List[str] = []
        for cand in candidates:
            key = cand.lower()
            if key not in seen:
                seen.add(key)
                unique.append(cand)
            if len(unique) >= count:
                break
        return unique
