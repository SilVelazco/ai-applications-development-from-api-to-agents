import json
import aiohttp
import requests

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.openai.base import BaseOpenAIClient


class CustomOpenAIResponsesClient(BaseOpenAIClient):
    """
    Custom HTTP client for OpenAI Responses API.

    This implementation uses raw HTTP requests (requests/aiohttp) instead of
    the official SDK, demonstrating how to interact with the Responses API directly
    and handle its unique event-based streaming format.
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

    @staticmethod
    def _input_messages(messages: list[Message]) -> list[dict]:
        """
        Build the 'input' list for the Responses API (system prompt goes in 'instructions').
        """
        return [
            {"role": message.role.value, "content": message.content}
            for message in messages
            if message.role != Role.SYSTEM
        ]

    def response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a synchronous response using raw HTTP POST request.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The AI's response message.

        Raises:
            ValueError: If the API response contains no output text.
            Exception: If the HTTP request fails (non-200 status code).

        Note:
            Uses the Responses API format with 'instructions' and 'input' parameters.
            The response is printed to stdout before being returned.
        """
        # https://developers.openai.com/api/docs/guides/text?lang=curl
        payload = {
            "model": self._model_name,
            "instructions": self._system_prompt,
            "input": self._input_messages(messages),
            **kwargs
        }

        # Execute POST request
        response = requests.post(
            self._endpoint,
            headers=self._headers(),
            json=payload
        )
        response.raise_for_status()

        # Parse response: output -> message items -> output_text content parts
        data = response.json()

        text = "".join(
            part.get("text", "")
            for item in data.get("output", [])
            if item.get("type") == "message"
            for part in item.get("content", [])
            if part.get("type") == "output_text"
        )

        if not text:
            raise ValueError("OpenAI Responses API returned no output text.")

        # Print response
        print(text)

        # Return assistant message
        return Message(
            role=Role.ASSISTANT,
            content=text
        )

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response using raw HTTP with event-based streaming.

        The Responses API uses a different SSE format than Chat Completions,
        with explicit event types and data fields.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The complete AI response message after all deltas are received.

        Note:
            Uses event-based Server-Sent Events (SSE) format.
            Listens for 'response.output_text.delta' events to build the response.
            Each line with "event: " specifies the event type, followed by "data: " with the payload.
        """
        # https://developers.openai.com/api/docs/guides/text?lang=curl
        payload = {
            "model": self._model_name,
            "instructions": self._system_prompt,
            "input": self._input_messages(messages),
            "stream": True,
            **kwargs
        }

        text_parts: list[str] = []
        current_event: str | None = None

        # Execute asynchronous POST request
        async with aiohttp.ClientSession() as session:
            async with session.post(
                self._endpoint,
                headers=self._headers(),
                json=payload
            ) as response:

                response.raise_for_status()

                # Handle event-based Server-Sent Events (SSE)
                async for line in response.content:
                    line = line.decode("utf-8").strip()

                    # Blank line marks the end of an SSE event block
                    if not line:
                        current_event = None
                        continue

                    if line.startswith("event:"):
                        current_event = line[len("event:"):].strip()
                        continue

                    if not line.startswith("data:"):
                        continue

                    data = line[len("data:"):].strip()
                    if not data or data == "[DONE]":
                        continue

                    event = json.loads(data)
                    event_type = current_event or event.get("type")

                    if event_type == "response.output_text.delta":
                        delta = event.get("delta", "")

                        if delta:
                            print(delta, end="", flush=True)
                            text_parts.append(delta)

                    elif event_type == "response.completed":
                        break

                    elif event_type in ("response.failed", "error"):
                        raise RuntimeError(f"OpenAI Responses API stream error: {event}")

        print()

        # Return complete assistant message
        return Message(
            role=Role.ASSISTANT,
            content="".join(text_parts)
        )
