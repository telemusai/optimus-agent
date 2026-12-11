# Settings

Prime Agent uses JSON settings files with project settings overriding global settings.

| Location | Scope |
|----------|-------|
| `~/.prime/agent/settings.json` | Global (all projects) |
| `.prime/agent/settings.json` | Project (current directory) |

Edit directly or use `/settings` for common options.

## All Settings

### Model & Thinking

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `defaultProvider` | string | - | Default provider (e.g., `"anthropic"`, `"openai"`) |
| `defaultModel` | string | - | Default model ID |
| `defaultThinkingLevel` | string | `"xhigh"` | `"off"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"persistent"` (GPT-6.3 Astra on Codex), `"max"` |
| `hideThinkingBlock` | boolean | `false` | Legacy thinking preference; startup visibility follows `chatDetail` |
| `thinkingBudgets` | object | - | Custom token budgets per thinking level |

#### thinkingBudgets

```json
{
  "thinkingBudgets": {
    "minimal": 1024,
    "low": 4096,
    "medium": 10240,
    "high": 32768
  }
}
```

### UI & Display

Chats open at the saved `chatDetail` level, defaulting to `details`. Ctrl+O cycles overview → details → all output and saves the choice for new, resumed, and attached chats. Overview hides thinking and collapses tools and diffs; details shows thinking and file diffs; all output also expands tools and agent-to-agent message bodies. Messages and session files are unchanged. Extension calls to `ctx.ui.setToolsExpanded()` affect the current view without changing the saved preference.

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `theme` | string | `"neon"` | Theme name (`"neon"`, `"prime"`, `"dark"`, `"light"`, or custom); explicit selections are preserved |
| `quietStartup` | boolean | `false` | Hide startup header |
| `collapseChangelog` | boolean | `false` | Show condensed changelog after updates |
| `treeFilterMode` | string | `"user-only"` | Default filter for `/tree`: `"default"`, `"no-tools"`, `"user-only"`, `"labeled-only"`, `"all"` |
| `chatDetail` | string | `"details"` | Conversation detail: `"overview"`, `"details"`, or `"all"`; Ctrl+O saves the choice |
| `editorPaddingX` | number | `0` | Horizontal padding for input editor (0-3) |
| `autocompleteMaxVisible` | number | `5` | Max visible items in autocomplete dropdown (3-20) |
| `showHardwareCursor` | boolean | `false` | Show terminal cursor |

### Update Checks

Stable builds fetch the release manifest at `https://pub-728493de92a943e2a9b2d17b4719f318.r2.dev/latest.json`. Beta builds fetch `beta.json` and continue following beta updates. Override the base URL with `PRIME_AGENT_DOWNLOAD_BASE_URL`.

Set `PI_SKIP_VERSION_CHECK=1` to disable the Prime Agent version update check. Use `--offline` or `PI_OFFLINE=1` to disable startup network operations, including update checks and package update checks.

The stable `latest.json` and beta `beta.json` manifests use the same JSON shape:

```json
{
  "version": "0.73.1",
  "package": "prime-agent",
  "tarball": "releases/v0.73.1/prime-agent-0.73.1.tgz"
}
```

`version` is required. `package` is optional and may also be named `packageName`; it defaults to the current package name. `tarball` is optional; when present, Prime Agent installs that tarball instead of the package name. Relative tarball paths resolve against `PRIME_AGENT_DOWNLOAD_BASE_URL`.

### Pseudonymous usage analytics

Prime Agent sends pseudonymous, aggregate usage and performance events to Prime Intellect. These events include version and operating-system category, onboarding outcome and duration, execution mode (`interactive`, `print`, `json`, `rpc`, or `acp`), run outcomes, TTFT and latency, prompt and turn counts, token usage, tool success counts, retries, and compactions.

Prime Agent does not send prompts, responses, thinking, tool arguments or results, command text, filenames, paths, repository information, environment variables, credentials, raw error messages, hostnames, usernames, emails, or hardware identifiers. A random installation ID is stored as `telemetry.json` in the configured agent directory (normally `~/.prime/agent/`).

Telemetry can be disabled globally or for an individual project. Project settings can only further restrict telemetry: they cannot re-enable a global opt-out or suppress the global one-time disclosure.

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `telemetry.enabled` | boolean | `true` | Send pseudonymous aggregate usage and performance events |

Disable analytics with any of:

```json
{
  "telemetry": {
    "enabled": false
  }
}
```

```bash
PRIME_AGENT_TELEMETRY=0 prime-agent
DO_NOT_TRACK=1 prime-agent
prime-agent --offline
```

`PRIME_AGENT_TELEMETRY_ENDPOINT` overrides the ingestion endpoint for development and self-hosted deployments.

### Warnings

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `warnings.anthropicExtraUsage` | boolean | `true` | Show a warning when Anthropic subscription auth may use paid extra usage |

```json
{
  "warnings": {
    "anthropicExtraUsage": false
  }
}
```

### Compaction

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `compaction.enabled` | boolean | `true` | Enable auto-compaction |
| `compaction.reserveTokens` | number | `16384` | Tokens reserved for LLM response |
| `compaction.keepRecentTokens` | number | `20000` | Recent tokens to keep (not summarized) |
| `compaction.summaryUpdatePolicy` | string | `"off"` | Optional `"consolidate-repeated-v1"` update prompt; disabled until semantic retention is proven |
| `compaction.taskState` | string | `"off"` | Optional `"prompt"` (v1, legacy) or `"typed"` (v2) protected task-state ledger; see below |

```json
{
  "compaction": {
    "enabled": true,
    "reserveTokens": 16384,
    "keepRecentTokens": 20000,
    "summaryUpdatePolicy": "off"
  }
}
```

The optional `consolidate-repeated-v1` policy changes only the existing iterative update prompt. It does not add a model pass or a segment ledger, and it keeps the selected model and reasoning level. It tells the summarizer to consolidate demonstrable repeats and superseded status while retaining constraints, reasons, blockers, artifact anchors, errors, kernel state, and harness facts. There is no arbitrary summary-size cap. Its semantic-quality evaluation is a live gate, so the default is `"off"`. The equivalent process-local opt-in is `PRIME_AGENT_SUMMARY_UPDATE_POLICY=consolidate-repeated-v1`.

The optional `compaction.taskState` mode `"prompt"` prepends a deterministic ledger of active goals, constraints, decisions, artifacts, errors, and open questions to the summarizer prompt, and persists it on the compaction entry. The mode `"typed"` (v2) builds a provenance-aware typed ledger instead (verified decisions, corrections, user constraints, pending actions), merges it with the previous compaction's persisted ledger, and renders it into a protected block sized from the summary output budget (one quarter, capped at 2,048 tokens) ahead of the summarizer call; mandatory material that cannot fit that budget fails the compaction before any model call instead of being silently dropped. The summarized output is verified against the ledger: missing protected lines are appended back deterministically, an unbacked verified claim is downgraded in place to an explicit unverified annotation, and a still-deficient handoff fails the compaction with the existing conversation preserved. The setting is `"off"` by default: a matched multi-cycle benchmark measured no recall gain for the v1 keyword ledger over the plain summarizer prompt, and the typed mode ships opt-in. The v1 ledger costs roughly 600-800 estimated tokens per summarizer request, with superseded items replaced rather than appended so it does not grow with the number of compactions. The equivalent process-local opt-in is `PRIME_AGENT_COMPACTION_TASK_STATE=prompt` or `PRIME_AGENT_COMPACTION_TASK_STATE=typed`.

### Model-facing repeated tool output

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `modelToolOutputPolicy` | string | `"off"` | Optional `"repeated-large-text-v1"` provider-context policy |

`repeated-large-text-v1` affects only later byte-identical successful IPython text results of at least 16 KiB. The cell still executes and every tool-call/result ID stays in order. The first copy, errors, images, stderr, background output, kernel notices, file diffs, and agent-message notices stay inline. A later copy is replaced only in model-facing serialization by a session-scoped path plus SHA-256 and byte size; the durable transcript is not rewritten. Missing, corrupt, cross-session, or unsafe-path artifacts fail open to the full result. The equivalent process-local opt-in is `PRIME_AGENT_MODEL_TOOL_OUTPUT_POLICY=repeated-large-text-v1`. Quality and built-provider serialization remain acceptance gates, so the default is `"off"`.

### Branch Summary

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `branchSummary.reserveTokens` | number | `16384` | Tokens reserved for branch summarization |
| `branchSummary.skipPrompt` | boolean | `false` | Skip "Summarize branch?" prompt on `/tree` navigation (defaults to no summary) |

### Retry

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `retry.enabled` | boolean | `true` | Enable automatic agent-level retry on transient errors |
| `retry.maxRetries` | number | `3` | Maximum agent-level retry attempts |
| `retry.baseDelayMs` | number | `2000` | Base delay for agent-level exponential backoff (2s, 4s, 8s) |
| `retry.provider.timeoutMs` | number | SDK default | Provider/SDK request timeout in milliseconds |
| `retry.provider.maxRetryDelayMs` | number | `60000` | Max server-requested retry delay before failing (60s) |

When a provider requests a retry delay longer than `retry.provider.maxRetryDelayMs` (e.g. a usage-limit reset hours away), auto-retry stops immediately with an informative error instead of waiting. Set to `0` to disable the cap.

```json
{
  "retry": {
    "enabled": true,
    "maxRetries": 3,
    "baseDelayMs": 2000,
    "provider": {
      "timeoutMs": 3600000,
      "maxRetryDelayMs": 60000
    }
  }
}
```

### Local Gateway

Recovery for a local model gateway behind loopback provider base URLs (for example `http://127.0.0.1:43120/azure-openai/v1`). Default-off; nothing runs unless you opt in.

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `localGateway.autoStart` | boolean | `false` | Opt in to automatic gateway recovery on loopback provider failure |
| `localGateway.startCommand` | string | - | Shell command that starts the local gateway task/service |
| `localGateway.probeTimeoutMs` | number | `1500` | Timeout for each TCP connect probe against the gateway port (ms) |
| `localGateway.startTimeoutMs` | number | `20000` | Bounded wait after running the start command for the port to come up (ms) |

```json
{
  "localGateway": {
    "autoStart": true,
    "startCommand": "schtasks /run /tn \"ModelGateway\"",
    "probeTimeoutMs": 1500,
    "startTimeoutMs": 20000
  }
}
```

When `autoStart` is enabled and a model call through a loopback provider fails, Optimus runs `startCommand` once, waits up to `startTimeoutMs` for the gateway port to accept connections, and retries the model call once. Unknown keys inside `localGateway` are ignored, and omitting the object is equivalent to the defaults shown above. A missing `localGateway` object stays missing when other settings are saved.

### Message Delivery

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `steeringMode` | string | `"one-at-a-time"` | How steering messages are sent: `"all"` or `"one-at-a-time"` |
| `followUpMode` | string | `"one-at-a-time"` | How follow-up messages are sent: `"all"` or `"one-at-a-time"` |
| `transport` | string | `"sse"` | Preferred transport for providers that support multiple transports: `"sse"`, `"websocket"`, or `"auto"` |

### Terminal & Images

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `terminal.showImages` | boolean | `true` | Show image type and dimensions in terminal |
| `terminal.clearOnShrink` | boolean | `false` | Clear empty rows when content shrinks (can cause flicker) |
| `images.autoResize` | boolean | `true` | Resize images to 2000x2000 max |
| `images.blockImages` | boolean | `false` | Block all images from being sent to LLM |

### Shell

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `shellPath` | string | - | Custom shell path (e.g., for Cygwin on Windows) |
| `shellCommandPrefix` | string | - | Prefix for every bash command (e.g., `"shopt -s expand_aliases"`) |
| `npmCommand` | string[] | - | Command argv used for npm package lookup/install operations (e.g., `["mise", "exec", "node@20", "--", "npm"]`) |

```json
{
  "npmCommand": ["mise", "exec", "node@20", "--", "npm"]
}
```

`npmCommand` is used for all npm package-manager operations, including installs, uninstalls, and dependency installs inside git packages. Use argv-style entries exactly as the process should be launched. When `npmCommand` is configured, git package dependency installs use plain `install` to avoid npm-specific flags in wrappers or alternate package managers.

Normally the package manager's global modules location is queried using `root -g`. As a special case, if the first element of `npmCommand` is `"bun"`, the modules location will instead be queried with `pm bin -g`.

### Daemon

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `idleEvictionMinutes` | number or `"off"` | `90` | Idle threshold in minutes for whole-tree worker eviction and individual idle-child passivation; `"off"` disables both. |

`idleEvictionMinutes` is a global daemon policy and is read only from `~/.prime/agent/settings.json`. Set it to a positive number to configure the idle threshold.

### Sessions

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `sessionDir` | string | - | Directory where session files are stored. Accepts absolute or relative paths, plus `~`. |

```json
{ "sessionDir": ".prime/agent/sessions" }
```

When multiple sources specify a session directory, precedence is `--session-dir`, `PRIME_AGENT_SESSION_DIR`, the legacy `PRIME_AGENT_CODING_AGENT_SESSION_DIR`, then `sessionDir` in `settings.json`.

### Model Cycling

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `enabledModels` | string[] | - | Model patterns for Ctrl+P cycling (same format as `--models` CLI flag) |

```json
{
  "enabledModels": ["claude-*", "gpt-4o", "gemini-2*"]
}
```

### Markdown

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `markdown.codeBlockIndent` | string | `"  "` | Indentation for code blocks |

### Resources

These settings define where to load extensions, skills, prompts, and themes from.

Paths in `~/.prime/agent/settings.json` resolve relative to `~/.prime/agent`. Paths in `.prime/agent/settings.json` resolve relative to `.prime/agent`. Absolute paths and `~` are supported.

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `packages` | array | `[]` | npm/git packages to load resources from |
| `extensions` | string[] | `[]` | Local extension file paths or directories |
| `skills` | string[] | `[]` | Local skill file paths or directories |
| `prompts` | string[] | `[]` | Local prompt template paths or directories |
| `themes` | string[] | `[]` | Local theme file paths or directories |
| `enableSkillCommands` | boolean | `true` | Register skills as `/skill:name` commands |
| `enableBuiltinSkills` | boolean | `true` | Load built-in skills shipped with prime-agent |
| `bundledSkills.websearch` | boolean | `true` | Load the built-in `websearch` skill |

Arrays support glob patterns and exclusions. Use `!pattern` to exclude. Use `+path` to force-include an exact path and `-path` to force-exclude an exact path.

Disable the built-in `websearch` skill while keeping normal skill discovery enabled:

```json
{
  "bundledSkills": {
    "websearch": false
  }
}
```

#### packages

String form loads all resources from a package:

```json
{
  "packages": ["pi-skills", "@org/my-extension"]
}
```

Object form filters which resources to load:

```json
{
  "packages": [
    {
      "source": "pi-skills",
      "skills": ["brave-search", "transcribe"],
      "extensions": []
    }
  ]
}
```

See [packages.md](packages.md) for package management details.

## Example

```json
{
  "defaultProvider": "anthropic",
  "defaultModel": "claude-sonnet-4-20250514",
  "defaultThinkingLevel": "xhigh",
  "theme": "dark",
  "compaction": {
    "enabled": true,
    "reserveTokens": 16384,
    "keepRecentTokens": 20000,
    "summaryUpdatePolicy": "off"
  },
  "retry": {
    "enabled": true,
    "maxRetries": 3
  },
  "enabledModels": ["claude-*", "gpt-4o"],
  "warnings": {
    "anthropicExtraUsage": true
  },
  "packages": ["pi-skills"]
}
```

## Project Overrides

Project settings (`.prime/agent/settings.json`) override global settings. Nested objects are merged:

```json
// ~/.prime/agent/settings.json (global)
{
  "theme": "dark",
  "compaction": { "enabled": true, "reserveTokens": 16384 }
}

// .prime/agent/settings.json (project)
{
  "compaction": { "reserveTokens": 8192 }
}

// Result
{
  "theme": "dark",
  "compaction": { "enabled": true, "reserveTokens": 8192 }
}
```
