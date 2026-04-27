"""Triage orchestrator: a router agent delegates to specialist Weather and
News agents, each backed by its own MCP."""
from __future__ import annotations

import os
import sys
from contextlib import AsyncExitStack

from agents import (
    Agent,
    ModelSettings,
    Runner,
    set_default_openai_api,
    set_default_openai_client,
)
from agents.mcp import MCPServerStdio
from openai import AsyncAzureOpenAI, AsyncOpenAI

from settings import AppConfig, load_config, require_env
from security import (
    validate_llm_output,
    validate_message_history,
    validate_user_input,
)

_python_exe = sys.executable
_openai_client_configured = False

def _configure_openai_client(cfg: AppConfig) -> None:
    global _openai_client_configured
    if _openai_client_configured:
        return

    api_key = require_env("OPENAI_API_KEY")
    timeout = cfg.llm.request_timeout_s
    base_url = (cfg.llm.base_url or "").strip()
    api_version = (cfg.llm.api_version or "").strip()

    if api_version:
        if not base_url:
            raise RuntimeError(
                "llm.base_url is required when llm.api_version is set "
                "(set OPENAI_BASE_URL in .env)"
            )
        deployment = (cfg.llm.deployment_name or cfg.llm.model).strip()
        client = AsyncAzureOpenAI(
            azure_endpoint=base_url.rstrip("/"),
            azure_deployment=deployment,
            api_version=api_version,
            api_key=api_key,
            timeout=timeout,
        )
    else:
        kwargs: dict = {"timeout": timeout}
        if base_url:
            kwargs["base_url"] = base_url
            os.environ["OPENAI_BASE_URL"] = base_url
        client = AsyncOpenAI(**kwargs)

    set_default_openai_client(client, use_for_tracing=False)
    set_default_openai_api("chat_completions")
    _openai_client_configured = True

def _model_settings(cfg: AppConfig) -> ModelSettings:
    return ModelSettings(temperature=cfg.llm.temperature, max_tokens=cfg.llm.max_tokens)

def _build_weather_server(cfg: AppConfig) -> MCPServerStdio:
    script = cfg.project_path(cfg.mcp.weather_server)
    return MCPServerStdio(
        name="Weather MCP Server",
        params={"command": _python_exe, "args": [str(script)]},
        client_session_timeout_seconds=cfg.mcp.startup_timeout_s,
    )

def _build_news_server(cfg: AppConfig) -> MCPServerStdio:
    script = cfg.project_path(cfg.mcp.news_server)
    env = {**os.environ, "GNEWS_API_KEY": os.environ.get("GNEWS_API_KEY", "")}
    return MCPServerStdio(
        name="News MCP Server",
        params={"command": _python_exe, "args": [str(script)], "env": env},
        client_session_timeout_seconds=cfg.mcp.startup_timeout_s,
    )

def _create_weather_agent(cfg: AppConfig, weather_server: MCPServerStdio) -> Agent:
    spec = cfg.agents.weather
    return Agent(
        name=spec.name,
        model=cfg.llm.model,
        model_settings=_model_settings(cfg),
        instructions=spec.instructions,
        mcp_servers=[weather_server],
    )

def _create_news_agent(cfg: AppConfig, news_server: MCPServerStdio) -> Agent:
    spec = cfg.agents.news
    return Agent(
        name=spec.name,
        model=cfg.llm.model,
        model_settings=_model_settings(cfg),
        instructions=spec.instructions,
        mcp_servers=[news_server],
    )

def _create_triage_agent(cfg: AppConfig, weather: Agent, news: Agent) -> Agent:
    spec = cfg.agents.triage
    return Agent(
        name=spec.name,
        model=cfg.llm.model,
        model_settings=_model_settings(cfg),
        instructions=spec.instructions,
        handoffs=[weather, news],
    )

class AgentSession:
    def __init__(self, cfg: AppConfig | None = None) -> None:
        self.cfg = cfg or load_config()
        _configure_openai_client(self.cfg)
        self._stack: AsyncExitStack | None = None
        self._triage: Agent | None = None

    async def __aenter__(self) -> "AgentSession":
        self._stack = AsyncExitStack()
        weather_server = await self._stack.enter_async_context(
            _build_weather_server(self.cfg)
        )
        news_server = await self._stack.enter_async_context(
            _build_news_server(self.cfg)
        )
        weather_agent = _create_weather_agent(self.cfg, weather_server)
        news_agent = _create_news_agent(self.cfg, news_server)
        self._triage = _create_triage_agent(self.cfg, weather_agent, news_agent)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._stack = None
        self._triage = None

    async def run(
        self,
        query: str,
        message_history: list | None = None,
    ) -> tuple[str, list]:
        if self._triage is None:
            raise RuntimeError("AgentSession must be used as an async context manager")

        safe_query = validate_user_input(query)
        input_messages = list(message_history) if message_history else []
        input_messages.append({"role": "user", "content": safe_query})

        result = await Runner.run(
            self._triage,
            input_messages,
            max_turns=self.cfg.agents.max_turns,
        )
        safe_output = validate_llm_output(result.final_output)
        safe_history = validate_message_history(result.to_input_list())
        return safe_output, safe_history

async def run_query(
    query: str,
    message_history: list | None = None,
) -> tuple[str, list]:
    async with AgentSession() as session:
        return await session.run(query, message_history)