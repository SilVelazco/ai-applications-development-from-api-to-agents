
import json
import aiohttp
import requests

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.base_client import AIClient


class CustomGeminiAIClient(AIClient):
    """
    Custom HTTP client for Google Gemini API.
    """

    def response(self, messages: list[Message], **kwargs) -> Message:

        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json"
        }

        contents = [
            {
                "role": "model" if message.role == Role.ASSISTANT else "user",
                "parts": [{"text": message.content}]
            }
            for message in messages
            if message.role != Role.SYSTEM
        ]

        payload = {
            "systemInstruction": {
                "parts": [{"text": self._system_prompt}]
            },
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": kwargs.get("max_tokens", 1024)
            }
        }

        url = f"{self._endpoint}/{self._model_name}:generateContent"

        response = requests.post(
            url,
            headers=headers,
            json=payload
        )

        response.raise_for_status()

        data = response.json()

        try:
            text = "".join(
                part["text"]
                for part in data["candidates"][0]["content"]["parts"]
                if "text" in part
            )
        except (KeyError, IndexError):
            raise ValueError("Gemini API returned no candidates.")

        if not text:
            raise ValueError("Gemini API returned no text content.")

        print(text)

        return Message(
            role=Role.ASSISTANT,
            content=text
        )

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:

        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json"
        }

        contents = [
            {
                "role": "model" if message.role == Role.ASSISTANT else "user",
                "parts": [{"text": message.content}]
            }
            for message in messages
            if message.role != Role.SYSTEM
        ]

        payload = {
            "systemInstruction": {
                "parts": [{"text": self._system_prompt}]
            },
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": kwargs.get("max_tokens", 1024)
            }
        }

        url = f"{self._endpoint}/{self._model_name}:streamGenerateContent?alt=sse"

        text_parts = []

        async with aiohttp.ClientSession() as session:
            async with session.post(
                url,
                headers=headers,
                json=payload
            ) as response:

                response.raise_for_status()

                async for line in response.content:
                    line = line.decode("utf-8").strip()

                    if not line.startswith("data: "):
                        continue

                    data = json.loads(line[6:])

                    candidates = data.get("candidates", [])

                    if not candidates:
                        continue

                    parts = candidates[0].get("content", {}).get("parts", [])

                    for part in parts:
                        chunk_text = part.get("text", "")

                        if chunk_text:
                            print(chunk_text, end="", flush=True)
                            text_parts.append(chunk_text)

        print()

        return Message(
            role=Role.ASSISTANT,
            content="".join(text_parts)
        )
