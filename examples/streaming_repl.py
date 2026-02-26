# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.

"""
Streaming REPL Example

An interactive chat session that streams responses from the on-device
foundation model in real time. Type your messages and watch the model
respond token-by-token.

Commands:
  /quit, /exit  - Exit the REPL
  /reset        - Start a new session (clears conversation history)
  /system       - Change the system instructions
"""

import asyncio
import sys
import apple_fm_sdk as fm


DEFAULT_INSTRUCTIONS = "You are a helpful assistant."


async def stream_reply(session: fm.LanguageModelSession, prompt: str):
    """Stream a response and print chunks as they arrive."""
    print("Assistant: ", end="", flush=True)
    prev_len = 0
    async for snapshot in session.stream_response(prompt):
        # Each snapshot is the full text so far; print only the new portion
        print(snapshot[prev_len:], end="", flush=True)
        prev_len = len(snapshot)
    print("\n")


async def main():
    """Run the streaming REPL."""
    print("=== Streaming REPL ===")
    print("Chat with the on-device foundation model. Responses stream in real time.")
    print("Commands: /quit, /exit, /reset, /system <new instructions>\n")

    model = fm.SystemLanguageModel()
    is_available, reason = model.is_available()
    if not is_available:
        print(f"Model not available: {reason}")
        return

    instructions = DEFAULT_INSTRUCTIONS
    session = fm.LanguageModelSession(
        model=model, instructions=instructions
    )

    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not prompt:
            continue

        if prompt in ("/quit", "/exit"):
            print("Goodbye!")
            break

        if prompt == "/reset":
            session = fm.LanguageModelSession(
                model=model, instructions=instructions
            )
            print("Session reset.\n")
            continue

        if prompt.startswith("/system"):
            instructions = prompt[len("/system"):].strip()
            if not instructions:
                print(f"Current instructions: {instructions or DEFAULT_INSTRUCTIONS}\n")
                continue
            session = fm.LanguageModelSession(
                model=model, instructions=instructions
            )
            print(f"Instructions updated. Session reset.\n")
            continue

        try:
            await stream_reply(session, prompt)
        except fm.FoundationModelsError as e:
            print(f"\nError: {e}\n", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
