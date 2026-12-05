from typing import Any
from llm_sdk import Small_LLM_Model


def encoder(
		model: Small_LLM_Model,
		prompt: list[dict[Any, str]],
		function: list[dict[Any, str]]
		):
	tokens_id = model.encode(prompt[0]["prompt"])
	print(tokens_id)