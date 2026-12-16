import json
import aiohttp
import requests

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.base_client import AIClient


class CustomAnthropicAIClient(AIClient):
    """
    Custom HTTP client for Anthropic's Claude API.

    This implementation uses raw HTTP requests (requests/aiohttp) instead of
    the official SDK, demonstrating how to interact with Claude's API directly
    and handle its Server-Sent Events (SSE) streaming format.
    """

    def response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a synchronous response using raw HTTP POST request.
        """

        # Prepare headers
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"
        }

        # Prepare messages (exclude SYSTEM messages)
        anthropic_messages = [
            message.to_dict()
            for message in messages
            if message.role != Role.SYSTEM
        ]

        # Prepare request body
        payload = {
            "model": self._model_name,
            "max_tokens": kwargs.get("max_tokens", 1024),
            "system": self._system_prompt,
            "messages": anthropic_messages
        }

        # Execute POST request
        response = requests.post(
            self._endpoint,
            headers=headers,
            json=payload
        )

        # Check HTTP response
        response.raise_for_status()

        # Parse response
        response_data = response.json()

        content_blocks = response_data.get("content", [])

        text = "".join(
            block["text"]
            for block in content_blocks
            if block.get("type") == "text"
        )

        if not text:
            raise ValueError("Anthropic API returned no text content.")

        # Print response
        print(text)

        # Return assistant message
        return Message(
            role=Role.ASSISTANT,
            content=text
        )

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response using raw HTTP with Server-Sent Events (SSE).
        """

        # Prepare headers
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            "accept": "text/event-stream"
        }

        # Prepare messages (exclude SYSTEM messages)
        anthropic_messages = [
            message.to_dict()
            for message in messages
            if message.role != Role.SYSTEM
        ]

        # Prepare request body
        payload = {
            "model": self._model_name,
            "max_tokens": kwargs.get("max_tokens", 1024),
            "system": self._system_prompt,
            "messages": anthropic_messages,
            "stream": True
        }

        text_parts = []

        # Execute asynchronous POST request
        async with aiohttp.ClientSession() as session:
            async with session.post(
                self._endpoint,
                headers=headers,
                json=payload
            ) as response:

                response.raise_for_status()

                # Handle Server-Sent Events (SSE)
                async for line in response.content:
                    line = line.decode("utf-8").strip()

                    if not line.startswith("data:"):
                        continue

                    data = line[len("data:"):].strip()

                    if not data:
                        continue

                    event = json.loads(data)

                    # Stop when the message is complete
                    if event.get("type") == "message_stop":
                        break

                    # Extract text chunks
                    if event.get("type") == "content_block_delta":
                        delta = event.get("delta", {})

                        if delta.get("type") == "text_delta":
                            text = delta.get("text", "")

                            print(text, end="", flush=True)
                            text_parts.append(text)

        print()

        # Return complete assistant message
        return Message(
            role=Role.ASSISTANT,
            content="".join(text_parts)
        )


