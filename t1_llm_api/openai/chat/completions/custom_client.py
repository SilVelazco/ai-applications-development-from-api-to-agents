import json
import aiohttp
import requests

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.openai.base import BaseOpenAIClient


class CustomOpenAIClient(BaseOpenAIClient):
    """
    Custom HTTP client for OpenAI Chat Completions API.

    This implementation uses raw HTTP requests (requests/aiohttp) instead of
    the official SDK, providing more control over the HTTP layer and demonstrating
    how to interact with the API directly.
    """

    def _headers(self) -> dict[str, str]:
        """
        Build the HTTP headers. `_api_key` already contains the 'Bearer ' prefix
        (added by BaseOpenAIClient).
        """
        return {
            "Authorization": self._api_key,
            "Content-Type": "application/json"
        }

    def _message_history(self, messages: list[Message]) -> list[dict]:
        """
        Build the message history with the system prompt prepended.
        """
        message_history = [
            {"role": Role.SYSTEM.value, "content": self._system_prompt}
        ]
        message_history.extend(message.to_dict() for message in messages)
        return message_history

    def response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a synchronous response using raw HTTP POST request.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The AI's response message.

        Raises:
            ValueError: If the API response contains no choices.
            Exception: If the HTTP request fails (non-200 status code).

        Note:
            The system prompt is automatically prepended to the messages.
            The response is printed to stdout before being returned.
        """
        # https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
        payload = {
            "model": self._model_name,
            "messages": self._message_history(messages),
            **kwargs
        }

        # Execute POST request
        response = requests.post(
            self._endpoint,
            headers=self._headers(),
            json=payload
        )
        response.raise_for_status()

        # Parse response
        data = response.json()

        choices = data.get("choices", [])
        if not choices:
            raise ValueError("OpenAI API returned no choices.")

        content = choices[0].get("message", {}).get("content") or ""

        # Print response
        print(content)

        # Return assistant message
        return Message(
            role=Role.ASSISTANT,
            content=content
        )

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response using raw HTTP with Server-Sent Events (SSE).

        The response is streamed token-by-token using OpenAI's SSE format,
        with each chunk printed immediately as it arrives.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The complete AI response message after all chunks are received.

        Note:
            The system prompt is automatically prepended to the messages.
            Each token is printed to stdout as it arrives.
            Uses Server-Sent Events (SSE) format where each line starts with "data: ".
        """
        # https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create (Streaming tab)
        payload = {
            "model": self._model_name,
            "messages": self._message_history(messages),
            "stream": True,
            **kwargs
        }

        text_parts: list[str] = []

        # Execute asynchronous POST request
        async with aiohttp.ClientSession() as session:
            async with session.post(
                self._endpoint,
                headers=self._headers(),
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

                    # Stream ends with "data: [DONE]"
                    if data == "[DONE]":
                        break

                    chunk = json.loads(data)

                    choices = chunk.get("choices", [])
                    if not choices:
                        continue

                    content = choices[0].get("delta", {}).get("content")

                    if content:
                        print(content, end="", flush=True)
                        text_parts.append(content)

        print()

        # Return complete assistant message
        return Message(
            role=Role.ASSISTANT,
            content="".join(text_parts)
        )
