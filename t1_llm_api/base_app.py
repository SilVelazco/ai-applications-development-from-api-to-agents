from commons.models.conversation import Conversation
from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.base_client import AIClient



async def start(stream: bool, client: AIClient) -> None:
    """
    Start an interactive chat session with an AI client.
    """

    conversation = Conversation()

    while True:
        user_input = input("\nYou: ")

        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        user_message = Message(role=Role.USER, content=user_input)
        conversation.add_message(user_message)

        if stream:
            assistant_message = await client.stream_response(
                conversation.get_messages()
            )
        else:
            assistant_message = client.response(
                conversation.get_messages()
            )

        conversation.add_message(assistant_message)