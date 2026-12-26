"""Answer generation with Ollama (local) or the OpenAI API."""

import os

import requests

from .config import settings


class LLMError(RuntimeError):
    pass


def backend(choice=None):
    choice = choice or settings.llm
    if choice == "auto":
        return "openai" if os.getenv("OPENAI_API_KEY") else "ollama"
    if choice not in ("ollama", "openai"):
        raise LLMError(f"Unknown LLM backend '{choice}'. Use auto, ollama or openai.")
    return choice


def model_name(choice=None):
    return settings.openai_model if backend(choice) == "openai" else settings.ollama_model


def chat(system, user, choice=None, timeout=600):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return (_openai if backend(choice) == "openai" else _ollama)(messages, timeout)


def _ollama(messages, timeout):
    url = settings.ollama_url if "://" in settings.ollama_url else f"http://{settings.ollama_url}"
    body = {
        "model": settings.ollama_model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": 8192},
    }
    try:
        reply = requests.post(f"{url}/api/chat", json=body, timeout=timeout)
        if reply.status_code == 400 and "think" in reply.text:  # model without a thinking mode
            body.pop("think")
            reply = requests.post(f"{url}/api/chat", json=body, timeout=timeout)
    except requests.ConnectionError as error:
        raise LLMError(
            f"Ollama is not running at {url}. Start it with 'ollama serve', "
            f"then 'ollama pull {settings.ollama_model}'."
        ) from error
    return _read(reply, lambda data: data["message"]["content"])


def _openai(messages, timeout):
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise LLMError("OPENAI_API_KEY is not set.")
    reply = requests.post(
        f"{settings.openai_url}/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": settings.openai_model, "messages": messages},
        timeout=timeout,
    )
    return _read(reply, lambda data: data["choices"][0]["message"]["content"])


def _read(reply, pick):
    if not reply.ok:
        raise LLMError(f"{reply.status_code} from the model server: {reply.text[:300]}")
    # Some local models put their reasoning in front of the answer
    return pick(reply.json()).split("</think>")[-1].strip()
