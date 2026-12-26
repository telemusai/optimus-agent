# Providers

Prime Agent supports subscription-based providers via OAuth and API key providers via environment variables or the auth file. Models for external providers are bundled with each release. Prime Inference models refresh from its `/models` endpoint, with the bundled list and a validated disk cache as fallbacks. Set `PI_OFFLINE=1` to skip network refreshes.

Reviewed Opus 5.5 entries for Anthropic, Bedrock, OpenRouter and Vercel live in `crates/pi-ai/src/models.compatibility.json`, alongside the existing subscription overlay. Their metadata comes from `PrimeIntellect-ai/prime-agent-catalog` at commit `d3f43ad14d87caa99662d7a62f0d658ab12afa86`. These routes use adaptive thinking and expose low through max effort. Availability depends on the selected provider and account. The imported base catalog and custom model settings remain intact.

## Table of Contents

- [Subscriptions](#subscriptions)
- [Kiro](#kiro)
- [API Keys](#api-keys)
- [Auth File](#auth-file)
- [Cloud Providers](#cloud-providers)
- [Custom Providers](#custom-providers)
- [Resolution Order](#resolution-order)

## Subscriptions

Use `/login` in interactive mode, then select a provider:

- ChatGPT Plus/Pro (Codex)
- Claude Pro/Max
- GitHub Copilot

Use `/logout` to clear credentials. Tokens are stored in `~/.prime/agent/auth.json` and auto-refresh when expired.

### OpenAI Codex

- Requires ChatGPT Plus or Pro subscription
- Officially endorsed by OpenAI: [Codex for OSS](https://developers.openai.com/community/codex-for-oss)

### Claude Pro/Max

Optimus checks for an installed `claude` executable and a saved Claude Code subscription login. If both are present, the native `anthropic` provider uses that OAuth login ahead of `--api-key`, `auth.json`, environment keys, and `models.json`. This applies to every model on that provider. Claude models accessed through Bedrock, Vertex, OpenRouter, Copilot, or other providers retain their own authentication.

Run `claude auth login` first if needed, then select an Anthropic model in Optimus. The provider picker displays `Claude Code <version> OAuth`. The version comes from `claude --version`, is validated before use in a header, and is checked again after five minutes. Optimus keeps its native agent loop; this does not install or use the Claude Agent SDK.

If Claude Code is not installed, normal Optimus authentication remains available. OAuth requests use the bundled fallback version `2.1.283`, verified against [Anthropic's release](https://github.com/anthropics/claude-code/releases/tag/v2.1.283) on 2026-09-29. No installation diagnostic is added to model messages.

Credential storage follows Claude Code's selected profile:

- macOS: the `Claude Code-credentials` Keychain item, with the directory-specific suffix when a custom profile is selected; the corresponding file is a fallback when it contains a usable login.
- Linux/Windows: `~/.claude/.credentials.json` (`%USERPROFILE%\.claude\.credentials.json` on Windows).
- `CLAUDE_CONFIG_DIR` selects another directory. `CLAUDE_SECURESTORAGE_CONFIG_DIR`, when set, selects the credential directory independently; an empty value selects the default store. Use an absolute path for a custom directory. Optimus follows this selected account instead of scanning unrelated Keychain accounts.

Discovery results are cached for up to 30 seconds for the picker. Requests re-read the original store and refresh within 60 seconds of expiry. Refreshed tokens are written back atomically to the file (mode `0600` on Unix) or to the same Keychain account, preserving other credential metadata. Optimus processes serialize refreshes and check for changes made by Claude Code before write-back. Claude Code does not share Optimus's lock, so simultaneous refreshes by the two applications can still require a retry or login. No token copy is seeded into Optimus's `auth.json`, no CLI model request is used as a refresh fallback, and refresh errors do not include response bodies or tokens.

While this login is selected, a stale token or refresh failure stops the request instead of falling back to a paid API key. `/login` reuses the Claude Code login; `/logout` directs you to `claude auth logout`. Set `OPTIMUS_CLAUDE_CODE_AUTH=0` before starting the daemon to use independent Optimus credentials and the normal precedence below. Explicit isolated auth files also retain independent credentials. Changing daemon environment settings requires a restart.

Automatically discovered Claude Code credentials are restricted to the direct HTTPS Anthropic Messages endpoint. To use an Anthropic proxy, opt out of automatic discovery and configure the proxy's credentials explicitly. Version matching preserves Optimus's existing OAuth identity, beta flags, and tool-name handling; it cannot guarantee compatibility with future Claude Code changes or subscription billing rules. This is a community compatibility route, inspired by [pi-claude-auth](https://github.com/pankajudhas81/pi-claude-auth), rather than an official subscription API integration.

Subscription requests identify as Claude Code. Using this identity in Optimus may violate Anthropic's terms and lead to account restrictions. An Anthropic API key avoids this subscription-auth risk. Review your account's [usage settings](https://claude.ai/settings/usage).

### GitHub Copilot

- Press Enter for github.com, or enter your GitHub Enterprise Server domain
- If you get "model not supported", enable it in VS Code: Copilot Chat → model selector → select model → "Enable"

With a direct GitHub Copilot login and model selected, run `/copilot-context`
(or `/copilot-context status`) to query the account's model catalog and compare
available prompt budgets with the active limit. Status does not change the model.
Use `/copilot-context long_context` to opt in when the catalog advertises a larger
prompt budget. Longer prompts may cost more. `/copilot-context default` applies
the catalog's standard budget.

If Copilot rejects the Optimus client or lookup fails, status shows the local
model, active selection and effective input limit. Live tiers are unknown, and
`long_context` cannot be enabled. After a successful selection, `default` can
instead restore the original configured limits on the same model. This local
reset does not verify the account's default. Other failures leave limits unchanged.

This sets a local budget, not a server-side mode. It affects the current chat's
model until the model is reselected or refreshed, or the session is reloaded. It does not change
saved defaults. Explicit limits in `models.json` still apply. Automatic compaction
uses the effective input limit and existing settings, up to 250,000 tokens. For
example, a 200,000-token prompt limit with the default 16,384-token reserve triggers
compaction at 183,616 tokens. No tier lookup runs unless you use the command.

## Kiro

The experimental native `kiro` provider uses Kiro's streaming API while Optimus owns the conversation, execution mode and tools. It is a community compatibility integration, informed by [pi-kiro](https://github.com/hongyilyu/pi-kiro), [pi-kiro-api](https://github.com/satiyap/pi-kiro-api) and [pi-provider-kiro](https://github.com/mikeyobrien/pi-provider-kiro). It does not use an ACP or CLI agent bridge. See the bundled [third-party notices](kiro-notices.txt).

### Existing Kiro CLI login

Run `kiro-cli login` if needed. With the default Optimus profile, the provider discovers the existing Kiro CLI credential database. Select **Kiro** in `/model`, or run:

```bash
optimus-agent --provider kiro --model claude-sonnet-5
optimus-agent model list kiro
```

Explicit runtime, stored, environment and custom-provider keys take priority over the ambient CLI login. `/login kiro` can reuse the CLI login; it does not register a new OAuth client. The picker labels ambient authentication **Kiro CLI**. `OPTIMUS_KIRO_CLI_AUTH=0` disables automatic reuse; `KIRO_CLI_DB_FILE` selects an existing database. These settings must be present in the daemon environment. Explicit isolated auth files and in-memory stores do not borrow the host's login automatically.

Optimus reads the database with SQLite in read-only mode. It does not copy or rotate the CLI's refresh token. Before a request it re-reads the access token and profile. The service region defaults to `us-east-1`, independently of the Identity Center sign-in region; use the [models.json region setting](models.md#kiro-region) for a profile in another region. When expiry is near, it asks the installed CLI to refresh through its metadata-only `chat --list-models --format json` command, bounded to 20 seconds, then re-reads the database. Custom databases are refreshed manually in their owning CLI profile to avoid refreshing the wrong account. No CLI agent turn is used. A failed refresh stops the request and asks you to refresh the CLI login. `/logout` for an active ambient login directs you to `kiro-cli logout`.

The default path is the platform's local data directory under `kiro-cli/data.sqlite3`, with `~/.local/share/kiro-cli/data.sqlite3` and macOS `~/Library/Application Support/kiro-cli/data.sqlite3` fallbacks. Use `KIRO_CLI_DB_FILE` when an installation uses another path. The initial reader supports the CLI's OIDC credential record (Builder ID / Identity Center); other credential-store formats require a separate adapter. OAuth credentials are restricted to regional HTTPS Kiro service endpoints.

OAuth requests send `Optimus-Agent/<version> app/AmazonQ-For-CLI` in both `User-Agent` and `x-amz-user-agent`. The legacy application marker selects CLI subscription compatibility while preserving Optimus's own identity. No copied SDK version or device identifier is needed. On the validation host, adding this metadata changed an otherwise identical generation request from HTTP 403 to HTTP 200.

### API keys and models

Alternatively, configure an authorized `KIRO_API_KEY` in the daemon environment or store it under the `kiro` provider in `auth.json`. `KIRO_API_REGION` defaults to `us-east-1`; use the region that issued the key. The API-key route sends the API-key token type and uses the service-root endpoint.

The baseline catalog contains the 20 model IDs reported by the authenticated Kiro management API on 2026-09-29, including `auto`, `claude-opus-5.5`, `claude-opus-5`, `claude-sonnet-5`, the GPT-5.6 variants, Haiku, DeepSeek, MiniMax, GLM and Qwen. Native IDs keep their dots. Reported 1M context windows remain 1M; Optimus's compaction ceiling is separate. Model availability depends on the account. This bundled list is not an entitlement check and does not refresh automatically.

Custom `models.json` entries use `"api": "kiro-api"` under provider `kiro`; `contextWindow` and `maxTokens` remain configurable. The bundled context, output and image limits come from that API response. Unknown models fall back to 8,192 output tokens when discovery omits the limit. Kiro controls response limits; this transport does not claim to enforce a requested `maxTokens` or temperature. Costs are subscription credits, not a known USD/token tariff, so catalog USD costs are zero rather than a billing estimate. When the stream omits exact usage, token counters are approximate; raw usage observations are emitted only for API-reported counts.

CLI OAuth discovery uses `GET https://management.<region>.kiro.dev/List-Available-Models`; inference uses `POST https://runtime.<region>.kiro.dev/generateAssistantResponse`. Both use the selected service region. These are distinct services; discovery success alone does not validate inference.

For explicit direct discovery from a source checkout, run:

```bash
cargo run --locked -p pi-ai --example kiro_probe -- --catalog
```

This reads `KIRO_API_KEY` or the existing CLI login and prints a credential-free `models.json` provider section. Merge that section with your other providers; do not replace an existing configuration wholesale. Discovery follows pagination and returns only models reported by the API. Errors do not fall back to an unverified list. To validate a native, side-effect-free tool round trip with an authorized account:

```bash
cargo run --locked -p pi-ai --example kiro_probe -- --model claude-haiku-4.5
```

Add `--region eu-central-1` to either diagnostic to select another service region; the standalone diagnostic does not read the application's `models.json`. These are explicit live diagnostics and can consume subscription credits. They are not run by regression tests. Native two-request tool round trips with `claude-opus-5.5`, `claude-sonnet-5` and `claude-haiku-4.5` passed on the Linux validation host using its existing CLI OIDC login. The API-key route and macOS/Windows credential paths have offline coverage but were not live-validated there. An HTTP 403 is reported without guessing an entitlement cause or retrying another identity or endpoint. The integration does not claim official third-party subscription support.

## API Keys

### Environment Variables or Auth File

Use `/login` in interactive mode and select a provider to store an API key in `auth.json`, or set credentials via environment variable:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
prime-agent
```

| Provider | Environment Variable | `auth.json` key |
|----------|----------------------|------------------|
| Anthropic | `ANTHROPIC_API_KEY` | `anthropic` |
| Kiro | `KIRO_API_KEY` | `kiro` |
| Azure OpenAI Responses | `AZURE_OPENAI_API_KEY` | `azure-openai-responses` |
| OpenAI | `OPENAI_API_KEY` | `openai` |
| Prime Inference | `PRIME_API_KEY` | `prime-inference` |
| DeepSeek | `DEEPSEEK_API_KEY` | `deepseek` |
| Google Gemini | `GEMINI_API_KEY` | `google` |
| Mistral | `MISTRAL_API_KEY` | `mistral` |
| Groq | `GROQ_API_KEY` | `groq` |
| Cerebras | `CEREBRAS_API_KEY` | `cerebras` |
| Cloudflare AI Gateway | `CLOUDFLARE_API_KEY` (+ `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_GATEWAY_ID`) | `cloudflare-ai-gateway` |
| Cloudflare Workers AI | `CLOUDFLARE_API_KEY` (+ `CLOUDFLARE_ACCOUNT_ID`) | `cloudflare-workers-ai` |
| xAI | `XAI_API_KEY` | `xai` |
| OpenRouter | `OPENROUTER_API_KEY` | `openrouter` |
| Vercel AI Gateway | `AI_GATEWAY_API_KEY` | `vercel-ai-gateway` |
| ZAI | `ZAI_API_KEY` | `zai` |
| OpenCode Zen | `OPENCODE_API_KEY` | `opencode` |
| OpenCode Go | `OPENCODE_API_KEY` | `opencode-go` |
| Hugging Face | `HF_TOKEN` | `huggingface` |
| Fireworks | `FIREWORKS_API_KEY` | `fireworks` |
| Kimi For Coding | `KIMI_API_KEY` | `kimi-coding` |
| MiniMax | `MINIMAX_API_KEY` | `minimax` |
| MiniMax (China) | `MINIMAX_CN_API_KEY` | `minimax-cn` |
| Xiaomi MiMo | `XIAOMI_API_KEY` | `xiaomi` |
| Xiaomi MiMo Token Plan (China) | `XIAOMI_TOKEN_PLAN_CN_API_KEY` | `xiaomi-token-plan-cn` |
| Xiaomi MiMo Token Plan (Amsterdam) | `XIAOMI_TOKEN_PLAN_AMS_API_KEY` | `xiaomi-token-plan-ams` |
| Xiaomi MiMo Token Plan (Singapore) | `XIAOMI_TOKEN_PLAN_SGP_API_KEY` | `xiaomi-token-plan-sgp` |

Reference for environment variables and `auth.json` keys: [`env-api-keys.ts`](../../ai/src/env-api-keys.ts).

#### Auth File

Store credentials in `~/.prime/agent/auth.json`:

```json
{
  "anthropic": { "type": "api_key", "key": "sk-ant-..." },
  "openai": { "type": "api_key", "key": "sk-..." },
  "prime-inference": { "type": "api_key", "key": "..." },
  "deepseek": { "type": "api_key", "key": "sk-..." },
  "google": { "type": "api_key", "key": "..." },
  "opencode": { "type": "api_key", "key": "..." },
  "opencode-go": { "type": "api_key", "key": "..." },
  "xiaomi": { "type": "api_key", "key": "..." },
  "xiaomi-token-plan-cn":  { "type": "api_key", "key": "..." },
  "xiaomi-token-plan-ams": { "type": "api_key", "key": "..." },
  "xiaomi-token-plan-sgp": { "type": "api_key", "key": "..." }
}
```

The file is created with `0600` permissions (user read/write only). Auth file credentials take priority over environment variables.

### Key Resolution

The `key` field supports three formats:

- **Shell command:** `"!command"` executes and uses stdout (cached for process lifetime)
  ```json
  { "type": "api_key", "key": "!security find-generic-password -ws 'anthropic'" }
  { "type": "api_key", "key": "!op read 'op://vault/item/credential'" }
  ```
- **Environment variable:** Uses the value of the named variable
  ```json
  { "type": "api_key", "key": "MY_ANTHROPIC_KEY" }
  ```
- **Literal value:** Used directly
  ```json
  { "type": "api_key", "key": "sk-ant-..." }
  ```

OAuth credentials are also stored here after `/login` and managed automatically.

### Prime Inference

Prime Inference uses the OpenAI-compatible endpoint at `https://api.pinference.ai/api/v1`. Set `PRIME_API_KEY` or store an API key for `prime-inference` via `/login`.

## Cloud Providers

### Azure OpenAI

```bash
export AZURE_OPENAI_API_KEY=...
export AZURE_OPENAI_BASE_URL=https://your-resource.openai.azure.com
# also supported: https://your-resource.cognitiveservices.azure.com
# root endpoints are auto-normalized to /openai/v1
# or use resource name instead of base URL
export AZURE_OPENAI_RESOURCE_NAME=your-resource

# Optional
export AZURE_OPENAI_API_VERSION=2024-02-01
export AZURE_OPENAI_DEPLOYMENT_NAME_MAP=gpt-4=my-gpt4,gpt-4o=my-gpt4o
```

### Amazon Bedrock

```bash
# Option 1: AWS Profile
export AWS_PROFILE=your-profile

# Option 2: IAM Keys
export AWS_ACCESS_KEY_ID=AKIA...
export AWS_SECRET_ACCESS_KEY=...

# Option 3: Bearer Token
export AWS_BEARER_TOKEN_BEDROCK=...

# Optional region (defaults to us-east-1)
export AWS_REGION=us-west-2
```

Also supports ECS task roles (`AWS_CONTAINER_CREDENTIALS_*`) and IRSA (`AWS_WEB_IDENTITY_TOKEN_FILE`).

```bash
prime-agent --provider amazon-bedrock --model us.anthropic.claude-sonnet-4-20250514-v1:0
```

Prompt caching is enabled automatically for Claude models whose ID contains a recognizable model name (base models and system-defined inference profiles). For application inference profiles (whose ARNs don't contain the model name), set `AWS_BEDROCK_FORCE_CACHE=1` to enable cache points:

```bash
export AWS_BEDROCK_FORCE_CACHE=1
prime-agent --provider amazon-bedrock --model arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123
```

If you are connecting to a Bedrock API proxy, the following environment variables can be used:

```bash
# Set the URL for the Bedrock proxy (standard AWS SDK env var)
export AWS_ENDPOINT_URL_BEDROCK_RUNTIME=https://my.corp.proxy/bedrock

# Set if your proxy does not require authentication
export AWS_BEDROCK_SKIP_AUTH=1

# Set if your proxy only supports HTTP/1.1
export AWS_BEDROCK_FORCE_HTTP1=1
```

#### GPT-6 Astra: Oregon and Sydney

Two Astra entries are bundled under **Amazon Bedrock** in `/model`:

| Picker name | Model ID | Endpoint |
| --- | --- | --- |
| GPT-6 Astra (Oregon) | `openai.gpt-6-astra` | `https://bedrock-mantle.us-west-2.api.aws/openai/v1` |
| GPT-6 Astra (Sydney / Global) | `global.openai.gpt-6-astra` | `https://bedrock-runtime.ap-southeast-2.amazonaws.com/openai/v1` |

The Sydney endpoint uses **global cross-region inference**: model processing may happen outside Australia. Oregon uses Mantle in-region inference. See [AWS's Astra model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-astra.html) for current availability and pricing.

Use your existing AWS profile, IAM credentials (including `AWS_SESSION_TOKEN` for temporary credentials), ECS/IRSA role, or `AWS_BEARER_TOKEN_BEDROCK`. A Bedrock bearer key can also be stored for `amazon-bedrock` through `/login`. OpenAI and Azure credentials are separate and are never used for Bedrock.

```bash
export AWS_PROFILE=your-profile
# Oregon, in-region
prime-agent --provider amazon-bedrock --model openai.gpt-6-astra --thinking high
# Sydney endpoint, global cross-region inference
prime-agent --provider amazon-bedrock --model global.openai.gpt-6-astra --thinking high
```

Each catalog entry uses its named endpoint and signing region, regardless of `AWS_REGION`. No region change is needed when switching between the two. For a proxy or a different supported Runtime region, set `AWS_BEDROCK_BASE_URL` to the full API root ending in `/openai/v1`, or override the model's `baseUrl` in `models.json`. Explicit SDK `region` options must match canonical AWS endpoints. The Converse-only proxy settings above do not configure Responses.

Both entries support text/images, streaming, client-side tools, encrypted reasoning replay, and the `low`, `medium`, `high`, `xhigh`, and `max` effort levels. Requests use `store: false` and Standard tier; Fast/Priority/Flex are unavailable. Context is 1,050,000 tokens with 128,000 maximum output; input budgeting conservatively reserves the full output allowance (922,000 input tokens). Estimated costs apply the AWS long-context rates above 272K input tokens.

Bedrock Astra uses Prime's existing summary compaction. Provider-native `/responses/compact` is not enabled without a verified Bedrock endpoint; Azure's verified native-compaction setting does not transfer to AWS.

IAM needs model access and `bedrock-mantle:CreateInference` for Oregon, or Runtime streaming permissions on the global inference profile/destination models and access to the default project for Sydney. Refer to [AWS Responses permissions](https://docs.aws.amazon.com/bedrock/latest/userguide/bedrock-mantle.html#bedrock-mantle-runtime) for policies, including any cross-region organization restrictions.

The CLI, interactive TUI, and Telegram sessions share this catalog and provider. Direct browser execution of Bedrock remains unsupported; use a backend service. This change does not modify the separate vr-ai-chat 3D or Web surfaces.

### Cloudflare AI Gateway

`CLOUDFLARE_API_KEY` can be set via `/login`. The account ID and gateway slug must be set as environment variables.

```bash
export CLOUDFLARE_API_KEY=...           # or use /login
export CLOUDFLARE_ACCOUNT_ID=...
export CLOUDFLARE_GATEWAY_ID=...        # create at dash.cloudflare.com → AI → AI Gateway
prime-agent --provider cloudflare-ai-gateway --model "claude-sonnet-4-5"
```

Routes to OpenAI and Anthropic through Cloudflare AI Gateway. OpenAI uses the OpenAI passthrough route (`/openai`) with native OpenAI model IDs such as `gpt-5.1`. Anthropic uses the Anthropic passthrough route (`/anthropic`) with native Anthropic model IDs such as `claude-sonnet-4-5`. Cloudflare-hosted `@cf/...` models are available through the separate `cloudflare-workers-ai` provider.

AI Gateway authentication uses `CLOUDFLARE_API_KEY` as `cf-aig-authorization`. Upstream authentication can be one of:

| Mode | Request auth | Upstream auth |
|------|--------------|---------------|
| Workers AI | Cloudflare token only | Cloudflare-native |
| Unified billing | Cloudflare token only | Cloudflare handles upstream auth and deducts credits |
| Stored BYOK | Cloudflare token only | Cloudflare injects provider keys stored in the AI Gateway dashboard |
| Inline BYOK | Cloudflare token plus upstream `Authorization` header | The request supplies the upstream provider key |

For normal Prime Agent usage, prefer unified billing or stored BYOK. Inline BYOK requires configuring an additional upstream `Authorization` header for the Cloudflare AI Gateway provider, for example via a `models.json` provider/model override.

### Cloudflare Workers AI

`CLOUDFLARE_API_KEY` can be set via `/login`. `CLOUDFLARE_ACCOUNT_ID` must be set as an environment variable.

```bash
export CLOUDFLARE_API_KEY=...           # or use /login
export CLOUDFLARE_ACCOUNT_ID=...
prime-agent --provider cloudflare-workers-ai --model "@cf/moonshotai/kimi-k2.6"
```

Prime Agent automatically sets `x-session-affinity` for [prefix caching](https://developers.cloudflare.com/workers-ai/features/prompt-caching/) discounts.

### Google Vertex AI

Uses Application Default Credentials:

```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=your-project
export GOOGLE_CLOUD_LOCATION=us-central1
```

Or set `GOOGLE_APPLICATION_CREDENTIALS` to a service account key file.

## Custom Providers

**Via models.json:** Add Ollama, LM Studio, vLLM, or any provider that speaks a supported API (OpenAI Completions, OpenAI Responses, Anthropic Messages, Google Generative AI). See [models.md](models.md).

**Via extensions:** For providers that need custom API implementations or OAuth flows, create an extension. See [custom-provider.md](custom-provider.md) and [examples/extensions/custom-provider-gitlab-duo](../examples/extensions/custom-provider-gitlab-duo/).

## Resolution Order

When resolving credentials for a provider:

For Anthropic, an installed and authenticated Claude Code login takes precedence unless `OPTIMUS_CLAUDE_CODE_AUTH=0`. Otherwise:

1. CLI `--api-key` flag
2. `auth.json` entry (API key or OAuth token)
3. Environment variable
4. Custom provider keys from `models.json`

For Kiro, the existing CLI login is an additional fallback after explicit credentials.
