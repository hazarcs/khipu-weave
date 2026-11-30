# Model backends

[Project overview](../README.md) · [CSV pipeline](../pipeline/README.md)

A backend connects the cleaner to a hosted API or a running local model server.

## Environment variables

Example `.env` configuration

```dotenv
LLM_API_FORMAT=openai
LLM_BASE_URL=https://your-provider.example/v1
LLM_MODEL=your-model-id
LLM_API_KEY=your-real-key-goes-only-in-your-local-env
```

The values above are placeholders. `.env.example` contains the configuration template.

## Supported API formats

| Connection | `LLM_API_FORMAT` | `LLM_BASE_URL` |
| --- | --- | --- |
| A hosted OpenAI-compatible API | `openai` | Provider's compatible base URL, usually ending in `/v1` |
| A local compatible server, such as vLLM or LM Studio | `openai` | For example `http://localhost:8000/v1` |
| Google AI Studio through its compatible endpoint | `auto` | `https://generativelanguage.googleapis.com/v1beta/openai` |
| Google's native API | `gemini` | `https://generativelanguage.googleapis.com/v1beta` |
| Anthropic Messages | `anthropic` | `https://api.anthropic.com/v1` |
| Ollama's native API | `ollama` | `http://localhost:11434` |

`openai` selects the OpenAI-compatible protocol and accepts credentials for the
configured server. Unauthenticated local servers accept an empty `LLM_API_KEY`.
Plain HTTP is restricted to loopback addresses.

## Backend classes

- `ChatBackend`: sends requests using the selected format.
- `FallbackBackend`: uses a configured backup model after exhausted HTTP 429 retries.
- `BackendError`: the exception raised when an inference request fails.

`ChatBackend.from_env()` reads the environment. `FallbackBackend.from_env()`
reads it and enables the optional `LLM_FALLBACK_MODEL`. The backup must work with
the same endpoint, API format and key. A blank value disables fallback.

Importing these classes does not make requests. Calling a cleaner can.

## Custom backends

The built-in HTTP formats cover several common services. For another SDK or a
model loaded directly in Python, the cleaner accepts an object with a `complete`
method that returns the required JSON dictionary. See the
[custom-backend example](../reference/README.md#custom-backends).

The [advanced settings](../reference/README.md#backend-settings) explain existing
key-variable names, gateway headers and models that need different request options.
