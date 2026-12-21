
from google import genai
from google.genai import types

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.base_client import AIClient


class GeminiAIClient(AIClient):
    """
    Client for Google Gemini API using the official SDK.
    """

    def __init__(self, endpoint: str, model_name: str, api_key: str, system_prompt: str):
        """
        Initialize the Gemini client with SDK.
        """

        # Initialize parent class
        super().__init__(
            endpoint=endpoint,
            model_name=model_name,
            api_key=api_key,
            system_prompt=system_prompt
        )

        # Initialize Gemini SDK client
        self._client = genai.Client(api_key=self._api_key)

    def response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a synchronous response from Google's Gemini API.
        """

        # Prepare messages (exclude SYSTEM messages)
        gemini_messages = [
            {
                "role": "model" if message.role == Role.ASSISTANT else "user",
                "parts": [{"text": message.content}]
            }
            for message in messages
            if message.role != Role.SYSTEM
        ]

        # Configure system prompt and max tokens
        config = types.GenerateContentConfig(
            system_instruction=self._system_prompt,
            max_output_tokens=kwargs.get("max_tokens", 1024)
        )

        # Call Gemini API
        response = self._client.models.generate_content(
            model=self._model_name,
            contents=gemini_messages,
            config=config
        )

        # Extract and print response
        text = response.text

        if not text:
            raise ValueError("Gemini API returned no text content.")

        print(text)

        # Return assistant message
        return Message(
            role=Role.ASSISTANT,
            content=text
        )

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response from Google's Gemini API.
        """

        # Prepare messages (exclude SYSTEM messages)
        gemini_messages = [
            {
                "role": "model" if message.role == Role.ASSISTANT else "user",
                "parts": [{"text": message.content}]
            }
            for message in messages
            if message.role != Role.SYSTEM
        ]

        # Configure system prompt and max tokens
        config = types.GenerateContentConfig(
            system_instruction=self._system_prompt,
            max_output_tokens=kwargs.get("max_tokens", 1024)
        )

        text_parts = []

        # Call Gemini API with streaming mode
        async for chunk in await self._client.aio.models.generate_content_stream(
            model=self._model_name,
            contents=gemini_messages,
            config=config
        ):
            if chunk.text:
                print(chunk.text, end="", flush=True)
                text_parts.append(chunk.text)

        print()

        # Return complete assistant message
        return Message(
            role=Role.ASSISTANT,
            content="".join(text_parts)
        )
