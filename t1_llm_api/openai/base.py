
from abc import ABC

from t1_llm_api.base_client import AIClient


class BaseOpenAIClient(AIClient, ABC):
    """
    Abstract base class for OpenAI API clients.
    """

    def __init__(self, endpoint: str, model_name: str, system_prompt: str, api_key: str):
        """
        Initialize the OpenAI client with Bearer token authentication.
        """

        if not api_key or not api_key.strip():
            raise ValueError("API key cannot be empty.")

        super().__init__(
            endpoint=endpoint,
            model_name=model_name,
            api_key=f"Bearer {api_key}",
            system_prompt=system_prompt
        )
