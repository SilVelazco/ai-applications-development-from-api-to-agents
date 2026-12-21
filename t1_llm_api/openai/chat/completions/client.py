
from openai import OpenAI, AsyncOpenAI

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.openai.base import BaseOpenAIClient


class OpenAIClient(BaseOpenAIClient):

    def __init__(self, endpoint: str, model_name: str, system_prompt: str, api_key: str):
        super().__init__(
            endpoint=endpoint,
            model_name=model_name,
            system_prompt=system_prompt,
            api_key=api_key
        )

        # El SDK espera la clave sin el prefijo Bearer.
        # El endpoint no se pasa al SDK: ya conoce la ruta /v1/chat/completions.
        sdk_api_key = self._api_key.removeprefix("Bearer ").strip()

        self._client = OpenAI(api_key=sdk_api_key)
        self._async_client = AsyncOpenAI(api_key=sdk_api_key)

    def response(self, messages: list[Message], **kwargs) -> Message:
        message_history = [
            {"role": "system", "content": self._system_prompt}
        ]

        message_history.extend([
            {"role": message.role.value, "content": message.content}
            for message in messages
        ])

        response = self._client.chat.completions.create(
            model=self._model_name,
            messages=message_history,
            **kwargs
        )

        content = response.choices[0].message.content or ""
        print(content)

        return Message(role=Role.ASSISTANT, content=content)

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        message_history = [
            {"role": "system", "content": self._system_prompt}
        ]

        message_history.extend([
            {"role": message.role.value, "content": message.content}
            for message in messages
        ])

        stream = await self._async_client.chat.completions.create(
            model=self._model_name,
            messages=message_history,
            stream=True,
            **kwargs
        )

        full_response = ""

        async for chunk in stream:
            content = chunk.choices[0].delta.content

            if content:
                print(content, end="", flush=True)
                full_response += content

        print()

        return Message(role=Role.ASSISTANT, content=full_response)
