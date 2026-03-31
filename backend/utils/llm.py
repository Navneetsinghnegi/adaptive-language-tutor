"""LLM factory — returns the configured LLM client."""
from config import get_settings

settings = get_settings()


def build_llm(temperature: float | None = None):
    """Return configured LLM. Centralised so swapping providers is a one-line change."""
    temp = temperature if temperature is not None else settings.llm_temperature

    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=settings.llm_model,
            temperature=temp,
            max_tokens=settings.llm_max_tokens,
            api_key=settings.anthropic_api_key.get_secret_value(),
        )

    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model="gpt-4o",
        temperature=temp,
        max_tokens=settings.llm_max_tokens,
        api_key=settings.openai_api_key.get_secret_value(),
    )
