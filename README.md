# Gateway web search

A `ctx.web` search provider that searches with the model selected in **each conversation**. It has no fixed provider, model, endpoint, or key.

## Install

The package is published as **`@xiaozou-wine/dsh-gateway-web-search`**.

From the Web GUI: **Plugins → Add plugin**, enter
`@xiaozou-wine/dsh-gateway-web-search`, then enable the bundle.

From a terminal:

```bash
dsh plugin --profile web add @xiaozou-wine/dsh-gateway-web-search
```

The bundle mounts its own provider row, disables the two stock official search
providers, and points `web.searchProvider` at itself; a search needs no
configuration to follow the conversation's model. Override the row by id in the
profile's `cordis.patch.yml` to change the defaults below.

## How one search is routed

- **Provider / model / effort** — `agent.model.current()` of the conversation whose tool call is running.
- **Endpoint / protocol** — the route's pi-ai settings profile, the endpoint its real model request used, or the installed pi-ai catalog entry for that model.
- **Key / headers** — the route's `apiKeyEnv` resolved through `ctx.credentials`, plus the route's configured and contributed request headers.
- **Session affinity** — the real session id in `x-opencode-session`, sent only to `opencode.ai` endpoints by default.

Two sessions on different models are independent; the selection is read per tool call, not cached globally.

## DeepSeek official channels

Official handling follows the **conversation route**, not a signed-in account:

| Conversation route | Credential |
|---|---|
| `deepseek-account` | DeepSeek account token |
| `deepseek-official` | `DEEPSEEK_API_KEY` |
| a route pointed at `api.deepseek.com` | that route's own key |

All of them use the **conversation's DeepSeek model** (`deepseek-flash`, `deepseek-v4-pro`, ...) and reasoning effort on the official search endpoint. There is no fixed search model. Signing in to DeepSeek does **not** affect an OpenCode Go, OpenAI, Anthropic, or custom-gateway session.

## Hosted protocols

| Protocol | Request | Sources |
|---|---|---|
| Anthropic Messages | `POST {base}/v1/messages`, tool `web_search_20250305` | `web_search_tool_result` blocks + citations |
| OpenAI Responses | `POST {base}/responses`, tool `{"type":"web_search"}` | `web_search_call` results + `url_citation` |
| OpenAI Chat Completions | `POST {base}/chat/completions`, `web_search_options` | `url_citation` / citation list |

A response without citations is a failed search. A 401 stops the chain; a 403 falls through.

## Fallbacks

- `model` — keyless Bing retrieves sources, then `ctx.llm.stream` asks the conversation's own model to write a cited answer.
- `bing` — keyless Bing results alone.

Default is `[model, bing]`. `[]` disables fallback; `[bing]` skips the extra model turn.

With a non-empty `fallbacks`, hosted attempts stop `FALLBACK_RESERVE_MS` (30 s) before the whole-search deadline, so a request that never answers cannot consume the budget the fallback chain needs. Without fallbacks the hosted attempts get the full budget.

## Configuration

The bundle ships:

```yaml
- id: gateway-web-search
  config:
    providerId: gateway-web-search
    timeoutMs: 45000
    fallbacks: [model, bing]
```

Optional settings:

- `sessionHeader` — `auto` (only `opencode.ai`), a header name, or `''`.
- `native.protocols` — `[]` infers; `[anthropic]`, `[responses]`, `[completions]` forces an order.
- `native.anthropic.url`, `native.responses.url`, `native.completions.url` — endpoint overrides.
- `model.maxTokens` (8192), `model.system` — model-assisted fallback.
- `bing.url`, `bing.market` — keyless fallback.
- `official.baseURL`, `official.apiKeyEnv`, `official.model` (default: conversation model), `official.maxTokens`, `official.maxUses`.
- `overrides.<provider>` — `baseURL`, `api`, `apiKeyEnv`, `headers` for a gateway without mounted settings.

A row `config` is replaced wholesale, so restate every field you keep. A route's `api` setting selects its protocol; a self-named model on a custom gateway needs no catalog entry.

The bundle disables the two official search providers (their official endpoint/tool/auth are reproduced here) and points `web.searchProvider` at this plugin. Fetching stays on `web-fetch-http`.

## Tests

```bash
npm test
```

31 offline tests: stubbed `fetch`, literal `fake-*` credentials, no network and no real keys. They cover concurrent sessions, official account/key isolation, custom gateways, all three protocols, request headers, fallbacks, cancellation, and redaction.

## License

MIT
