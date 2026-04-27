from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

def _bootstrap() -> None:
    src_dir = Path(__file__).resolve().parent
    project_root = src_dir.parent
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    load_dotenv(project_root / ".env", override=True)

async def _interactive_loop() -> None:
    from agent.orchestrator import AgentSession
    from agent.tracing import install_tracing
    from settings import load_config
    from security import GuardrailViolation, validate_user_input

    cfg = load_config()
    logging.basicConfig(level=cfg.logging.level, format=cfg.logging.format)
    install_tracing(cfg.tracing)

    print("=" * 60)
    print("  Weather & News AI Assistant")
    print(f"  Model: {cfg.llm.model}")
    print("  Ask about weather or news. Type 'quit' to exit.")
    if cfg.tracing.enabled:
        print("  (OpenTelemetry tracing enabled)")
    print("=" * 60)

    message_history: list = []

    async with AgentSession(cfg) as session:
        while True:
            try:
                query = await asyncio.to_thread(input, "\nYou: ")
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                return

            query = query.strip()
            if not query:
                continue
            if query.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                return

            print("\nAssistant: thinking...", end="", flush=True)
            try:
                query = validate_user_input(query)
                response, message_history = await session.run(query, message_history)
                print(f"\rAssistant: {response}")
            except GuardrailViolation as e:
                logging.warning("guardrail blocked request: %s", e)
                print(f"\rAssistant: {e.user_message}")
            except Exception as e:  # noqa: BLE001 - surface every error to user
                logging.exception("agent run failed")
                print(f"\rAssistant: Error \u2014 {e}")

def main() -> None:
    _bootstrap()
    try:
        asyncio.run(_interactive_loop())
    except KeyboardInterrupt:
        print("\nGoodbye!")

if __name__ == "__main__":
    main()