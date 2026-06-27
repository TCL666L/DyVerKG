import os

from langchain_community.chat_models.openai import ChatOpenAI

def _first_env_key(name):
    values = [key.strip() for key in os.getenv(name, "").split(",")]
    return next((key for key in values if key), None)


def _resolve_api_key(api_key=None):
    resolved_key = (
        api_key
        or os.getenv("OPENAI_COMPATIBLE_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or _first_env_key("SILICONFLOW_API_KEYS")
    )
    if not resolved_key:
        raise ValueError(
            "Please set OPENAI_API_KEY, OPENAI_COMPATIBLE_API_KEY, or SILICONFLOW_API_KEYS in your environment variables."
        )
    return resolved_key


def _resolve_base_url(base_url=None):
    resolved_url = (
        base_url
        or os.getenv("OPENAI_COMPATIBLE_BASE_URL")
        or os.getenv("SILICONFLOW_BASE_URL")
    )
    if not resolved_url:
        raise ValueError(
            "Please set OPENAI_COMPATIBLE_BASE_URL or SILICONFLOW_BASE_URL in your environment variables."
        )
    return resolved_url


class CustomOpenAI(ChatOpenAI):
    def __init__(
        self,
        model_name,
        openai_api_base=None,
        openai_api_key=None,
        max_tokens=2048,
        request_timeout=480,
        **model_kwargs
    ):
        super().__init__(
            openai_api_key=_resolve_api_key(openai_api_key),
            openai_api_base=_resolve_base_url(openai_api_base),
            model_name=model_name,
            max_tokens=max_tokens,
            request_timeout=request_timeout,
            **model_kwargs
        )
        self.model_name = model_name


