# -*- coding: utf-8 -*-
"""Cookbook-local search loop for collecting tool-augmented model responses.

This keeps the configured target model as the respondent. It is independent of
the grading harnesses, which judge already-collected candidate evidence.
"""

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx

from cookbooks.ref_hallucination_arena.schema import ToolConfig
from openjudge.models.openai_chat_model import OpenAIChatModel

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web to find and verify real academic papers.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "search_depth": {"type": "string", "enum": ["basic", "advanced"]},
            },
            "required": ["query"],
        },
    },
}


def _resolve_search_provider(config: ToolConfig) -> Tuple[str, Optional[str]]:
    """Pick the search provider and its key.

    An explicit search_provider wins. Otherwise keys written in the config beat
    environment keys, and Keenable comes before Tavily within each group.

    Args:
        config: Tool settings of the endpoint.

    Returns:
        Provider name and API key. The key is None when nothing is configured.
    """
    configured = {"keenable": config.keenable_api_key, "tavily": config.tavily_api_key}
    environment = {"keenable": os.getenv("KEENABLE_API_KEY"), "tavily": os.getenv("TAVILY_API_KEY")}
    if config.search_provider:
        provider = config.search_provider
        return provider, configured[provider] or environment[provider]
    for keys in (configured, environment):
        for provider, key in keys.items():
            if key:
                return provider, key
    return "keenable", None


@dataclass
class SearchAgentResult:
    """Response and complete conversation used by the collector's summary step."""

    content: str
    messages: List[Dict[str, Any]]
    tool_calls_count: int
    iterations: int
    max_iterations_reached: bool = False


class ReferenceSearchAgent:
    """Run a bounded web-search conversation with one configured target model.

    Conversation state belongs to each invocation, so a collector may reuse this
    object for concurrent queries. HTTP clients are closed on completion or
    cancellation and search failures are returned to the model as tool errors.
    """

    def __init__(self, model: OpenAIChatModel, config: ToolConfig):
        self.model = model
        self.config = config
        self.provider, self.api_key = _resolve_search_provider(config)

    async def _search(self, query: str, search_depth: str) -> str:
        """Fetch search evidence without blocking the collector's event loop.

        API contracts: https://docs.keenable.ai/api-reference/search
        https://docs.tavily.com/documentation/api-reference/endpoint/search
        """
        if not self.api_key:
            if self.config.search_provider:
                name = self.provider
                raise ValueError(f"Set tool_config.{name}_api_key or {name.upper()}_API_KEY to use web search.")
            raise ValueError(
                "Set KEENABLE_API_KEY or TAVILY_API_KEY, or the matching tool_config key, to use web search."
            )
        if self.provider == "keenable":
            url = "https://api.keenable.ai/v1/search"
            headers = {"X-API-Key": self.api_key}
            payload = {
                "query": query,
                "mode": "realtime",
                "max_results": 5,
                # Keeps all five results inside the 4000-character tool message.
                "snippet_max_length": 500,
                "disable_cards": True,
            }
            content_field = "snippet"
        else:
            url = "https://api.tavily.com/search"
            headers = {"Authorization": f"Bearer {self.api_key}"}
            payload = {"query": query, "search_depth": search_depth, "max_results": 5}
            content_field = "content"
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            body = response.json()
        if self.provider == "keenable" and not isinstance(body.get("results"), list):
            raise ValueError("Keenable returned no results list.")
        results = body.get("results", [])

        evidence = [
            f"[{index}] {item.get('title', '')}\nURL: {item.get('url', '')}\n"
            f"Content: {(item.get(content_field) or '')[:1500]}"
            for index, item in enumerate(results[:5], 1)
        ]
        return "\n\n".join(evidence) if evidence else "No results found"

    async def _execute_tool_call(self, tool_call: Dict[str, Any]) -> Dict[str, Any]:
        """Always pair an assistant tool call with its result, including errors."""
        try:
            function = tool_call["function"]
            if function["name"] != "web_search":
                raise ValueError(f"Unknown tool: {function['name']}. Available tool: web_search")
            arguments = json.loads(function.get("arguments", "{}"))
            if not isinstance(arguments, dict) or not isinstance(arguments.get("query"), str):
                raise ValueError("web_search requires an object with a string query.")
            depth = arguments.get("search_depth", self.config.search_depth)
            if depth not in ("basic", "advanced"):
                raise ValueError("search_depth must be basic or advanced.")
            content = await self._search(arguments["query"], depth)
        except Exception as exc:
            content = f"Search error: {exc}"
        if len(content) > 4000:
            content = content[:4000] + "\n... [truncated]"
        return {"role": "tool", "tool_call_id": tool_call["id"], "content": content}

    async def arun(self, messages: List[Dict[str, Any]]) -> SearchAgentResult:
        """Search until the model answers or reaches the configured iteration limit."""
        conversation = list(messages)
        tool_calls_count = 0
        content = ""
        for iteration in range(1, self.config.max_iterations + 1):
            response = await self.model.achat(messages=conversation, tools=[SEARCH_TOOL])
            content = response.get_text_content() or ""
            tool_calls = response.tool_calls or []
            assistant = {"role": "assistant", "content": content}
            if tool_calls:
                assistant["tool_calls"] = tool_calls
            conversation.append(assistant)
            if not tool_calls:
                return SearchAgentResult(content, conversation, tool_calls_count, iteration)
            for tool_call in tool_calls:
                conversation.append(await self._execute_tool_call(tool_call))
                tool_calls_count += 1

        return SearchAgentResult(content, conversation, tool_calls_count, self.config.max_iterations, True)
