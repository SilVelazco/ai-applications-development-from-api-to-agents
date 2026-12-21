from openai import OpenAI, AsyncOpenAI

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.openai.base import BaseOpenAIClient


class OpenAIResponsesClient(BaseOpenAIClient):
    """
    Client for OpenAI Responses API using the official SDK.

    This implementation uses the official OpenAI Python library to interact
    with the Responses API, which uses 'instructions' instead of system messages
    and 'input' instead of messages.

    Attributes:
        _client (OpenAI): Synchronous OpenAI client instance.
        _async_client (AsyncOpenAI): Asynchronous OpenAI client instance.
        Inherits all other attributes from BaseOpenAIClient.
    """

    def __init__(self, endpoint: str, model_name: str, system_prompt: str, api_key: str):
        """
        Initialize the OpenAI Responses client with SDK.

        Args:
            endpoint (str): The OpenAI API endpoint (for compatibility, not used by SDK).
            model_name (str): The OpenAI model to use (e.g., 'gpt-5.6-terra').
            system_prompt (str): The instruction to guide the model's behavior.
            api_key (str): The OpenAI API key for authentication.
        """
        # Call to __init__ of super class
        super().__init__(
            endpoint=endpoint,
            model_name=model_name,
            system_prompt=system_prompt,
            api_key=api_key
        )

        # The SDK expects the raw key (without the 'Bearer ' prefix added by the base class)
        sdk_api_key = self._api_key.removeprefix("Bearer ").strip()

        # https://github.com/openai/openai-python?tab=readme-ov-file#usage
        self._client = OpenAI(api_key=sdk_api_key)
        self._async_client = AsyncOpenAI(api_key=sdk_api_key)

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
        Get a synchronous response from OpenAI's Responses API.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The AI's response message.

        Note:
            Uses the Responses API format with 'instructions' and 'input' parameters.
            The response is printed to stdout before being returned.
        """
        # Call client
        response = self._client.responses.create(
            model=self._model_name,
            instructions=self._system_prompt,
            input=self._input_messages(messages),
            **kwargs
        )

        text = response.output_text or ""

        # Print response to console
        print(text)

        # Return ASSISTANT message
        return Message(role=Role.ASSISTANT, content=text)

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response from OpenAI's Responses API.

        The response is streamed using event-based streaming, with each delta
        printed immediately as it arrives.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The complete AI response message after all deltas are received.

        Note:
            Uses the Responses API streaming format with event types.
            Listens for 'response.output_text.delta' events to build the response.
        """
        # Call client with streaming mode
        stream = await self._async_client.responses.create(
            model=self._model_name,
            instructions=self._system_prompt,
            input=self._input_messages(messages),
            stream=True,
            **kwargs
        )

        text_parts: list[str] = []

        # Handle stream with events
        async for event in stream:
            if event.type == "response.output_text.delta":
                print(event.delta, end="", flush=True)
                text_parts.append(event.delta)

        print()

        # Return ASSISTANT message
        return Message(role=Role.ASSISTANT, content="".join(text_parts))
