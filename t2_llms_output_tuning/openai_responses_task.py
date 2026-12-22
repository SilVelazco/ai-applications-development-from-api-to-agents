from t2_llms_output_tuning._clients.openai_responses_client import OpenAIResponsesClient
from t2_llms_output_tuning._main import run
from commons.constants import OPENAI_TERRA_MODEL

# Responses API differences from Chat Completions:
#  - "messages" -> "input", "system" message -> "instructions" param
#  - "max_tokens" -> "max_output_tokens"
#  - "response_format" -> "text" param with format object
#  - "stop" is not available in Responses API
#  - built-in conversation state via "store" + "previous_response_id"
#  - "truncation" strategy for long contexts

# TODO 1: temperature — controls randomness. Range: 0.0-2.0, default: 1.0
#  Query: "Give me a name for a coffee shop"
#  Try: temperature=0.0 vs temperature=2.0, compare outputs
#  ⚠️ Note: GPT-5.6 accepts a non-default temperature only with reasoning={"effort": "none"}

# TODO 2: top_p — nucleus sampling. Range: 0.0-1.0, default: 1.0
#  Query: "List 5 alternative uses for a paperclip"
#  Try: top_p=0.1 vs top_p=0.9
#  ⚠️ Note: GPT-5.6 accepts top_p only with reasoning={"effort": "none"}

# TODO 3: max_output_tokens — max tokens in response (was "max_tokens" in Chat Completions)
#  Query: "Explain quantum computing"
#  Try: max_output_tokens=50 vs max_output_tokens=2048

# TODO 4: text — structured output format (replaces "response_format" from Chat Completions)
#  Uses text={"format": {...}} instead of response_format={...}
#  Query: "List 3 programming languages with their year of creation"
#  Try: text={"format": {"type": "json_schema", "name": "languages", "strict": True, "schema": {"type": "object", "properties": {"languages": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "year": {"type": "integer"}}, "required": ["name", "year"], "additionalProperties": False}}}, "required": ["languages"], "additionalProperties": False}}}

# TODO 5: truncation — controls how long contexts are handled. Default: "disabled"
#  "auto" = drops older input messages to fit context window
#  Try: truncation="auto"

# TODO 6: metadata — attach key-value pairs to a response for tracking/filtering. Not available in Chat Completions
#  Up to 16 key-value pairs, keys up to 64 chars, values up to 512 chars
#  Try: metadata={"project": "demo", "user": "student-1"}

# TODO 7: reasoning — extended thinking config (replaces "reasoning_effort" from Chat Completions)
#  ⚠️ Note: non-default temperature/top_p work only with reasoning={"effort": "none"}
#  Query: "How many r's are in the word strawberry?"
#  Try: reasoning={"effort": "high"} vs reasoning={"effort": "low"}

# ---------------------------------------------------------------------------------------------------------------------
# Results observed with gpt-5.6-terra (2026-12-22). Uncomment one block at a time and pass it to run(**kwargs).
#
# TODO 1 temperature=0.0 -> "Juniper & Bean"; temperature=2.0 -> "Ember & Oak Coffee" (both need reasoning effort "none")
# TODO 2 top_p=0.1 / 0.9 -> same first ideas, 0.9 added a new one ("Plant support tie")
# TODO 3 max_output_tokens=50 -> text cut mid-sentence; 2048 -> full answer
# TODO 4 text json_schema  -> {"languages":[{"name":"Fortran","year":1957}, ...]} valid JSON
# TODO 5 truncation="auto" -> accepted, no visible change on a short conversation
# TODO 6 metadata          -> echoed back in the response under "metadata"
# extra  instructions + store=False -> "Your name is Silvana." (instructions replaces the system message)
# TODO 7 reasoning low -> "3" with 0 reasoning tokens; high -> "3" with 39 reasoning tokens
# ---------------------------------------------------------------------------------------------------------------------

LANGUAGES_SCHEMA = {
    "type": "object",
    "properties": {
        "languages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "year": {"type": "integer"}},
                "required": ["name", "year"],
                "additionalProperties": False
            }
        }
    },
    "required": ["languages"],
    "additionalProperties": False
}

# TODO 1
# kwargs = {"temperature": 0.0, "reasoning": {"effort": "none"}, "max_output_tokens": 40}
# kwargs = {"temperature": 2.0, "reasoning": {"effort": "none"}, "max_output_tokens": 40}
# TODO 2
# kwargs = {"top_p": 0.1, "reasoning": {"effort": "none"}, "max_output_tokens": 150}
# kwargs = {"top_p": 0.9, "reasoning": {"effort": "none"}, "max_output_tokens": 150}
# TODO 3
# kwargs = {"max_output_tokens": 50, "reasoning": {"effort": "none"}}
# kwargs = {"max_output_tokens": 2048, "reasoning": {"effort": "none"}}
# TODO 4
kwargs = {
    "text": {"format": {"type": "json_schema", "name": "languages", "strict": True, "schema": LANGUAGES_SCHEMA}},
    "reasoning": {"effort": "none"},
    "max_output_tokens": 200
}
# TODO 5
# kwargs = {"truncation": "auto", "reasoning": {"effort": "none"}, "max_output_tokens": 40}
# TODO 6
# kwargs = {"metadata": {"project": "demo", "user": "student-1"}, "reasoning": {"effort": "none"}, "max_output_tokens": 40}
# extra: instructions + store
# kwargs = {"instructions": "The user's name is Silvana. Answer in one sentence.", "store": False, "reasoning": {"effort": "none"}, "max_output_tokens": 40}
# TODO 7
# kwargs = {"reasoning": {"effort": "low"}, "max_output_tokens": 2000}
# kwargs = {"reasoning": {"effort": "high"}, "max_output_tokens": 4000}

run(
    client=OpenAIResponsesClient(OPENAI_TERRA_MODEL),
    print_request=True, # Switch to False if you do not want to see the request in console
    print_only_content=False, # Switch to True if you want to see only content from response
    **kwargs
)