<p align="center">
  <a href="https://telemus.ai/">
    <img src="https://telemus.ai/img/logo.svg?v=3" alt="Telemus AI" width="420">
  </a>
</p>

# Optimus Agent

**A self-improving, multi-model harness for coding, research, and long-running work, implemented in Rust with a persistent Python runtime.**

Maintained by [Telemus AI](https://github.com/telemusai).

[Install](#install-and-update) · [Get started](#get-started) · [Memory and learning](#memory-that-you-can-inspect-and-correct) · [Agent communication](#occ-agent-communication) · [Jev](#jev-integration) · [Implementation](#implementation) · [Documentation](#documentation)

Optimus is the layer between an AI model and real work: the tools it can use, the context it retains, the agents it coordinates, and the state it recovers when a session ends or a connection drops.

It combines a persistent Python workspace, recursive subagents, inspectable memory, provider-aware context management, and background execution. Use one model to plan and review, others to investigate or build, and keep the work connected across sessions.

Optimus supports **native Windows reliability, stronger session continuity, Astra-aware model handling, project-scoped learning, measurable efficiency, and a Rust implementation of the application layer.** See [Foundations and acknowledgements](#foundations-and-acknowledgements) for the projects it builds on.

![Optimus Agent terminal showing Python execution, agent coordination, and Jev status](docs/images/optimus-agent.png)

![Optimus Agent playing Solitaire using full JEV integration](docs/images/optimus-solitaire-jev.png)

*Optimus Agent playing Solitaire using full JEV integration.*

## Install and update

The standalone installers select the **highest stable `vMAJOR.MINOR.PATCH` tag** from this repository and build it locally with Cargo's locked dependencies. They exclude prerelease tags and never install an untagged `main` build. Run the same command again to update; an already-installed tag is left in place. Standalone installation starts with the **latest release**.

Install the prerequisites first: [Rust/Cargo](https://rustup.rs/), [Python 3.11+](https://www.python.org/downloads/), [uv](https://docs.astral.sh/uv/getting-started/installation/), Git, and native C/C++ build tools. Linux also needs `curl`, Bash, `pkg-config`, and OpenSSL development headers (Ubuntu/Debian: `build-essential pkg-config libssl-dev`). macOS needs Xcode Command Line Tools. Windows needs [Git for Windows with Git Bash](https://gitforwindows.org/) and [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with **Desktop development with C++**, a Windows SDK, and the MSVC Rust toolchain. Reopen the terminal after installing prerequisites.

**macOS / Linux — install or update**

```bash
curl -fsSL https://telemus.ai/optimus-agent/install.sh | sh
```

**Windows PowerShell — install or update**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://telemus.ai/optimus-agent/install.ps1 | iex"
```

Compilation can take several minutes and needs several GB of temporary disk space. The installer removes its source/build directory afterward and retains previous installed releases, settings, credentials, and sessions. Existing daemons are not restarted automatically.

On macOS/Linux, add `~/.local/bin` to your shell's PATH if needed (`export PATH="$HOME/.local/bin:$PATH"`). Windows adds that directory to your user PATH; open a new terminal. Then run `optimus-agent` from your project directory, or `optimus-agent --continue` to reopen its last saved conversation.

See the [installer source](installers/) and [launcher guide](docs/RUST_LAUNCHER.md) for details, custom installation directories, and source builds.

## Project status

| Area | Current position |
| --- | --- |
| Main implementation | Rust application with a persistent Python execution runtime; no TypeScript application or npm workspace |
| Rust implementation | Available on `main`, installed as `optimus-agent`; remaining parity gaps are documented |
| Platforms | macOS, Linux, and native Windows; Windows currently requires a Bash shell such as Git Bash |
| Memory | Session, project, and global harness memory, with optional selected sharing; authoritative project storage is JSON |
| Jev integration | Optional TypeSafe System One decisions, code-search filtering/reranking, semantic line finding, request-local compaction, and Dynamic questions through `jev_decide`; full-Jev enables all native feature gates |
| TencentDB-backed memory | An intended integration direction, not an implemented backend in the current `main` branch |

The feature descriptions below refer to `main` unless explicitly marked as development work. Some hardened Windows installations also use deployment-specific launchers and compatibility layers that are not included in a plain source checkout.

## Highly Optimized

Optimus is built for fast, responsive work, even as conversations grow. Recent releases optimize the native Rust core across streaming, storage, context management, and terminal rendering to reduce pauses and unnecessary CPU, memory, and disk work.

- **Smooth streaming:** reused provider connections, faster response parsing, and fewer copies let incoming replies reach the interface with less overhead.
- **Faster long conversations:** the agent avoids repeatedly copying full chat histories, rebuilding unchanged snapshots, and redrawing unchanged terminal content.
- **Quicker compaction:** leaner algorithms and parallel processing accelerate large context operations. CPU vector instructions on x86-64 and ARM64 speed up character counting, with a portable Rust fallback.
- **Less disk churn:** small session and event-log writes are grouped together, with forced flushes at delivery and other durability boundaries.
- **A leaner agent loop:** shared settings, fewer allocations, and work performed only when needed reduce the processing cost of each turn.

These improvements target the local work surrounding model requests and streamed responses. Regression tests and replay benchmarks check that faster paths preserve parsed responses, retained context, and saved data, with sequential or generic fallbacks where needed.

## What makes Optimus different

### Choose IPython, Node, Clang-Repl, or Direct tools

Optimus starts new chats in **IPython** mode. Press **F6** to cycle through **IPython → Node → Clang-Repl → Direct tools**. The header shows the current mode immediately after the model name, for example `gpt-6-astra · IPython [F6]`.

| Mode | How the agent works |
| --- | --- |
| **IPython** (default) | Uses a persistent Python workspace to coordinate commands, retain variables, invoke Python skills, and delegate through RLM. |
| **Node** | Uses a persistent JavaScript workspace with top-level `await`, Node modules, file access, command execution, and native subagents. Requires Node.js 22 or newer on the daemon’s PATH. |
| **Clang-Repl** | Uses a persistent C++17 workspace through LLVM Clang-Repl, with native image attachments and subagents. Requires `clang-repl` and C++ development headers. |
| **Direct tools** | Calls `bash`, `edit`, and the native `subagent` tool directly and inspects their results. Project Python scripts can still run through the shell. |

Switch during an existing conversation without clearing its history. An idle chat switches before its next model request; a busy chat shows the change as pending until the current tool batch finishes, then continues with the new mode. The switch updates the system prompt and available tools together. The selected mode is saved with the chat and restored on resume or attachment. Live mode switches keep the workspaces alive, so switching back can reuse their variables. Node and Clang-Repl variables are not saved across daemon restarts or session reopening. Cancelling or timing out a Node or Clang-Repl cell resets that workspace. JavaScript errors preserve Node state; C++ compiler errors can leave earlier declarations from that cell intact.

F6 and `/mode` also work in stopped chats, including after reopening them. Switching modes leaves the chat stopped: queued messages and goals do not resume, and no model request is made. If work is still settling after a stop, wait until the chat is idle before switching.

Use `/mode` to inspect the current mode, `/mode ipython`, `/mode node`, `/mode clang`, or `/mode direct` to select one, and `/mode cycle` to advance through all four. The older `/mode toggle` command retains its three-mode cycle for older clients. F6 is configurable as `app.executionMode.toggle` in `keybindings.json`.

Python, Node, and Clang-Repl cells share the **Ctrl+O** detail cycle. Collapsed cells show a short code summary, status, and line counts; expanding shows the full source, output, and diagnostics. This also applies to resumed chats, and the last selected detail level is remembered.

Python-only skills, the Python `rlm` API, kernel MCP connections, and automatic Matplotlib previews require IPython mode. Saved images can be attached in every mode: Node, Clang-Repl and Direct tools expose a native `attach_image` tool with a `paths` array. Save a chart or screenshot, then call that tool; no Python kernel or shell attachment command is needed. Image attachments render inline when terminal image display is enabled and are available to vision-capable models. Native subagent delegation works in Node, Clang-Repl and Direct tools as well. Other exposed tools, including Dynamic Jev, remain available in all four modes. Changing mode does not change the selected model, Jev settings, or autonomy settings.

In Node mode, the agent sends JavaScript to the `node` tool. It can use `require("node:fs/promises")`, async commands through `node:child_process`, and `await nodeImport("module-or-path")` for ESM. The cell timeout defaults to 60 seconds and can be set up to one hour. Python skills and the Python `rlm` API are available by switching back to IPython.

Node, Clang-Repl and Direct tools expose a native `subagent` tool with `spawn`, `list`, and `collect` actions. Ask the agent to delegate independent tasks; it can start multiple children without waiting for each one. Children inherit the execution mode, project directory, and tool restrictions, and appear in the normal agent roster. Spawn returns a child handle immediately; completion notices deliver results back to the parent chat. `collect` can wait up to 60 seconds for status and answer previews without cancelling unfinished children. Existing recursion limits and parent stop/cleanup behaviour apply. No Python cell or nested `optimus-agent -p` process is needed.

Each child snapshots its parent's mode at spawn, including the system prompt's execution language and available tools. Switching the parent later leaves existing children in their own mode. The inherited choice is saved in the child's transcript and restored when that chat is reopened.

In Clang-Repl mode, the system prompt tells the agent to send C++17 source to the `clang` tool. Includes, global variables, functions, and classes persist. Each cell is a complete source fragment; imperative work runs inside an immediately invoked lambda and prints its results explicitly. For example:

```cpp
#include <cstdio>
int answer = 40;
auto first = [] { std::printf("%d\n", answer + 2); return 0; }();
```

Use unique global names in later cells, or update existing variables from a lambda. The workspace does not replay past cells after a restart. The default timeout is 60 seconds, with a maximum of one hour. Install an LLVM distribution that includes [Clang-Repl](https://clang.llvm.org/docs/ClangRepl.html) and the platform's C++ headers; a regular `clang` compiler alone is insufficient. Optimus searches for `clang-repl` and versioned executables on PATH. Set `OPTIMUS_CLANG_REPL` to an executable path when needed. Clang-Repl runs as a contained child process using the same platform cleanup support as Node; availability of LLVM's interpreter varies by platform/distribution.

### A programmable workspace, not just a chat loop

The persistent Python REPL gives the agent a working environment that survives individual tool calls. It can inspect a repository, transform data, retain intermediate results, execute commands, and invoke skills through code.

Recursive language model (RLM) workflows let the agent delegate work into separate contexts rather than put every investigation into one growing conversation. Parent and child agents can exchange attributed messages and return results for review.

- Delegate independent investigations or implementation tasks in parallel.
- Use different configured models for different roles.
- Keep Python state and session history available for subsequent work.
- Extend the harness with Python skills, prompt templates, extensions, and MCP tools.

**Self-improving means improving the harness around the model—not training new model weights.** Refinement can preserve useful instructions, memories, skill descriptions, and subagent specifications for later work.

### Context management that understands the provider

Large context windows are useful, but they are not a reason to let every conversation grow indefinitely.

Optimus retains an inclusive **250,000-token automatic-compaction ceiling**. Models with smaller usable windows compact earlier to preserve their response reserve. The ceiling does **not** shrink the model's advertised context window or change its reasoning level.

The fork includes provider-native compaction and checkpoint replay for supported OpenAI/Codex routes, including Astra handling. Other routes use the supported summarization path unless a native-compaction endpoint has been explicitly verified. A shared model name does not imply that Azure, GitHub, Bedrock, or another gateway implements the same protocol.

Compaction work includes saved-checkpoint restoration, continuation of incomplete subagent work, and preservation of queued input. WebSocket handling retains connection reuse and incremental requests where supported, with bounded recovery that avoids transparently replaying a partially delivered response.

Claude summarization reserves extra output headroom for adaptive thinking and retries a confirmed output-token-limit stop once with a larger budget. The selected effort and original transcript remain unchanged; incomplete handoffs never replace the conversation.

Repeated compaction can erode enduring constraints, current decisions, verified evidence, and open work. The `compaction.taskState` setting opts in to a protected task-state ledger that carries this material across cycles; set it in global or project `settings.json`:

```json
{
  "compaction": {
    "taskState": "off"
  }
}
```

| `compaction.taskState` | Behavior |
| --- | --- |
| `off` (default) | No protected task state; the summarizer works from the retained window alone. |
| `prompt` (v1, legacy) | Keyword ledger built from the messages leaving the window and merged with the previous cycle's ledger. Superseded by evaluation evidence; kept for compatibility. |
| `typed` (v2) | Provenance-aware typed protected state with verifier-gated summaries. Opt-in. |

In `typed` mode, compaction classifies session material into typed information kinds such as constraints, decisions, verified evidence, and open work, each record carrying its source provenance. The ledger is merged with the one persisted by the previous compaction, rendered as a protected block sized from the summary output budget (one quarter, capped at 2,048 tokens), and supplied to the summarizer. Mandatory material that cannot fit that budget fails the compaction before any model call instead of being silently dropped. After summarization, the output is verified against the protected state: missing protected lines are appended back deterministically without a model call, a verified claim that nothing in the ledger still backs is downgraded in place to an explicit unverified annotation with its content kept, and a handoff that still drops or misrepresents mandatory state fails so the existing conversation is preserved.

Resolution follows the other compaction switches: an explicit setting wins, then the `PRIME_AGENT_COMPACTION_TASK_STATE` environment variable, then `off`. Unrecognized values fail safe to `off`.

Fast/service-tier selection remains separate from reasoning effort and context management, and depends on the provider. It is not a prerequisite for using Astra.

### Memory that you can inspect and correct

Optimus provides a continual harness with project-scoped memory and explicit controls for recall, learning, provenance, and recovery.

- **Separate scopes:** retain session-specific facts, reusable project knowledge, and global harness entries.
- **Selective recall:** bring relevant entries into context within bounded recall limits.
- **Evidence references:** associate learned entries with the material used to produce them.
- **Corrections and history:** inspect revisions, supersede outdated facts, and roll back unchanged edits.
- **Selected history import:** review and recover knowledge from chosen saved sessions instead of indiscriminately importing every conversation.
- **Optional sharing:** explicitly share selected project memories through a configured service. Host-specific facts and full transcripts are not automatically shared.

Recall and learning are independent controls. You can stop new automatic learning while continuing to use existing memory, or turn off recall without deleting the underlying knowledge.

```text
/memory status
/memory search deployment decisions
/memory history
/memory recall off
/memory learning off
```

Current project memory is stored in versioned JSON state. Ordinary recall does not require a separate vector database or an extra model request. **TencentDB integration is a future direction; it is not a requirement for the memory system that ships today.**

See [Project memory](https://github.com/telemusai/optimus-agent/blob/main/resources/agent/docs/project-memory.md) for source validation, imports, backups, sharing, and the Python memory API.

### Native Windows as a real operating environment

Optimus carries Windows-focused work across process management, Python execution, persistence, and session recovery. The current Windows path runs on native Windows with Git Bash; WSL is not required for that path.

The work includes safer worker recovery, Windows path handling, bounded persistence retries, Python skill packaging, and kernel interruption and cleanup behavior. Session browsing distinguishes main conversations from inactive subagents, while retaining access to child histories through their parents.

The terminal is a client of the running agent services. A terminal disconnect and a worker failure are different events, and the harness tracks them separately. Persistent deployments must also launch those services independently of disposable editor or terminal-host processes.

See [Windows setup](https://github.com/telemusai/optimus-agent/blob/main/resources/agent/docs/windows.md). Machine-specific gateways, credentials, scheduled tasks, and guarded installation packages are deployment configuration—not bundled public defaults.

### Long-running work with explicit controls

Goals, autonomous continuation, heartbeats, and schedules support work that spans multiple turns or sessions. Background agents can be detached and revisited, with saved history and execution state available for recovery.

Ask the agent to set a heartbeat, for example: “Check the subagents every five minutes and review completed results.” The native `heartbeat` tool creates, lists, updates and cancels agent-owned timers in IPython, Node, Clang-Repl and Direct tools. It returns a job ID and the next scheduled time; subagent completion notifications alone do not schedule a timer. Agent-owned heartbeats are separate from your `/heartbeat` setting. Intervals default to five minutes, with a ten-second minimum; `follow_up` delivery waits until the current turn finishes.

Use explicit budgets and stop controls. An idle worker is not proof of a completed task, and a successful tool call is not proof that the overall objective is finished. The fork adds bounded incomplete-child recovery and runtime-owned result delivery so parent agents are less dependent on a child remembering to send its final report.

### Multiple models, one harness

Optimus supports provider authentication, custom model definitions, and model-specific reasoning and tool behavior. Integrations include OpenAI/Codex, GitHub Copilot, Azure OpenAI/Foundry-compatible routes, Amazon Bedrock, and OpenAI-compatible services such as Ollama endpoints.

Use the model appropriate to each task: a planner or reviewer, an implementation agent, or a focused researcher. Authentication method, subscription entitlement, available models, image support, service tiers, and compaction capability vary by provider. Custom gateways require their own configuration.

See [Providers](https://github.com/telemusai/optimus-agent/blob/main/resources/agent/docs/providers.md) and [Custom models](https://github.com/telemusai/optimus-agent/blob/main/resources/agent/docs/models.md).

### Local model gateway recovery

Some deployments route model traffic through a local gateway (for example, a provider base URL like `http://127.0.0.1:43120/azure-openai/v1`). When the machine reboots or the gateway task stops, calls through such loopback providers fail with connection errors or timeouts, and background features that call the model — like automatic memory refinement — fail too.

Optimus can recover a down local gateway automatically. The feature is **off by default**; nothing runs until you opt in with the `localGateway` settings object (global or project `settings.json`):

```json
{
  "localGateway": {
    "autoStart": false,
    "startCommand": null,
    "probeTimeoutMs": 1500,
    "startTimeoutMs": 20000
  }
}
```

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `localGateway.autoStart` | boolean | `false` | Opt in to automatic recovery. Off by default. |
| `localGateway.startCommand` | string | - | Shell command that starts the local gateway task or service. |
| `localGateway.probeTimeoutMs` | number | `1500` | Timeout for each TCP connect probe against the gateway port, in milliseconds. |
| `localGateway.startTimeoutMs` | number | `20000` | Bounded wait after running the start command for the port to accept connections, in milliseconds. |

When enabled, the semantics are: detect that a failed model call used a loopback provider, run `startCommand` once, wait up to `startTimeoutMs` for the gateway port to accept connections, and retry the model call once. Recovery does not loop and does not restart a gateway that is already up.

Separately, when a refinement or other model-backed background operation still fails, the failure is now persisted — a record lands in the harness refinements log and a notice appears in the session transcript — so the loss is loud and auditable instead of silent. See [Settings](https://github.com/telemusai/optimus-agent/blob/main/resources/agent/docs/settings.md).

#### Claude Code login

When Claude Code is installed and signed in, Optimus automatically uses its saved OAuth login for the **Anthropic** provider and pins request headers to the installed `claude --version`. Optimus retains its native agent loop, tools, and execution modes. The provider picker identifies the source as `Claude Code <version> OAuth`.

Claude Code is optional. Without it, Optimus uses its own configured credentials; OAuth requests default to the bundled Claude Code version `2.1.283`.

Credentials stay in Claude Code's Keychain entry on macOS or `.credentials.json` on Linux/Windows. Optimus re-reads them before requests, refreshes expiring tokens, and writes rotated tokens back to the same store. A failed refresh reports an error instead of switching to a paid API key. Set `OPTIMUS_CLAUDE_CODE_AUTH=0` before starting the daemon to use Optimus's own credentials instead. See [Claude authentication and compatibility](resources/agent/docs/providers.md#claude-promax) for profile selection and limitations.

Claude Opus 5.5 is bundled with a **1,000,000-token context window**. You can override `contextWindow`, `maxInputTokens`, and `maxTokens` in `models.json`; see the [1M-context example](resources/agent/docs/models.md#claude-opus-55-with-a-1m-context-window). Model limits and the automatic-compaction ceiling are separate settings.

#### Kiro (experimental)

Optimus includes a native **Kiro** provider with 20 catalog entries, including Opus 5.5, Sonnet 5 and the GPT-5.6 models, preserving reported 1M context windows. It can reuse an existing Kiro CLI OIDC login or use `KIRO_API_KEY`. Optimus keeps control of its agent loop, tools and execution modes.

Select `kiro/claude-sonnet-5` in `/model`, or use `optimus-agent --provider kiro --model claude-sonnet-5`. Native tool round trips with Opus 5.5, Sonnet 5 and Haiku 4.5 have been validated using an existing CLI login. The service region defaults to `us-east-1`; configure `providers.kiro.region` in `models.json` to change it. See [Kiro setup, model discovery and limitations](resources/agent/docs/providers.md#kiro).

### DGX Auth Files

The bundled **DGX models** — `dgx-glm53` (GLM-5.3), `dgx-k3` (Kimi K3), and `dgx-deepseek41` (DeepSeek V4.1 Flash) — are served through an authenticated DGX gateway. They ship in every install with **zero credentials**: no API key, no gateway session header, no private endpoint. Public model metadata alone cannot serve a request.

A **DGX Auth File** activates them. It is a self-contained credential bundle — the gateway `baseUrl`, the `X-Pomerium-Authorization` session header, per-provider API keys, and the model definitions — in one JSON file with format id `optimus-dgx-auth/1`. A user with live DGX credentials exports the file and shares it; the recipient imports it, and the DGX models become usable.

```bash
# Machine with live DGX credentials (the sharer)
optimus-agent dgx-auth export                      # refreshes credentials, writes dgx-auth-YYYYMMDD-HHMMSS.json
optimus-agent dgx-auth export --out team.json      # choose a destination
optimus-agent dgx-auth export --providers dgx-k3   # export a subset of providers
optimus-agent dgx-auth export --no-refresh         # skip the pre-export credential refresh

# Recipient
optimus-agent dgx-auth import team.json
optimus-agent dgx-auth status                       # credential presence per DGX provider
```

By default, `export` refreshes the gateway credentials **before** reading them, so every exported file carries a freshly-minted session with its full lifetime ahead of it. The refresh runs the command configured in the `OPTIMUS_DGX_AUTH_REFRESH_CMD` environment variable — for example, a local Pomerium login script that opens the browser. That command must exit `0` after updating `models.json`; its stdout and stderr are never captured. Pass `--no-refresh` to skip it and export the credentials as they stand; `export` warns when the credentials are already expired at export time.

`import` merges the bundled DGX providers into `<agent-dir>/models.json`. An absent provider is inserted; a provider with identical credentials is skipped as unchanged; a provider with different credentials is refused unless `--force` is passed. Command output lists provider IDs, never key or header values. `status` shows credential presence per DGX provider, such as `apiKey: set` and `X-Pomerium-Authorization: set`.

**Access expires with the gateway session.** The file works only while the sharer's gateway login stays valid — at most about 48 hours. The default refresh starts each exported file from a freshly-minted session; with `--no-refresh`, the file keeps only whatever lifetime the current session has left. After expiry, requests fail authentication; the recipient needs a freshly exported file, which the sharer produces by running `export` again (the default refresh renews the login first). The file's `expiresAt` timestamp is a best-effort decode of the session header and may be absent; treat it as a hint, not a guarantee.

**The file is the credential.** It grants access to the sharer's DGX allocation until the gateway credentials expire.

- There is no revocation before expiry; anyone holding the file can use it for its full lifetime.
- Treat it like a password and share it only through a channel you trust with one.
- Never commit it to git, attach it to issues or pull requests, or paste it into chats.
- Delete the file when it is no longer needed.

This repository itself ships zero credentials. Bundled model registrations are public metadata only; every secret arrives through an auth file a user imports.

### Efficiency you can measure

The performance work targets both the host runtime and the conversation it manages:

- Asynchronous, ordered worker-state persistence reduces blocking filesystem work.
- Lossless tool-text deduplication reduces repeated text **on disk** without removing the visible tool result.
- Recent-first history loading reduces the amount of history transferred to the interface during supported reopen flows.
- Bounded retry behavior respects cancellation and avoids replaying visible partial output.
- Optional local metrics record request, tool, snapshot, compaction, retry, and reopen measurements where available.

**Detailed performance metrics are off by default and must be explicitly enabled before starting the agent.** There is currently no `/metrics` toggle. Set `PRIME_AGENT_PERFORMANCE_METRICS=1` in the environment inherited by the agent services; unset it or set it to `0` to disable collection on the next start.

Metrics normally go to `~/.prime/agent/performance-metrics`. Summarize a collected directory with:

```bash
node scripts/summarize-performance-metrics.mjs --dir /path/to/performance-metrics
```

The recorder does not store prompt bodies, tool arguments, credentials, or reasoning text. Unavailable measurements remain unavailable rather than being reported as zero. Ordinary `/usage` totals are useful, but are not a substitute for this diagnostic breakdown.

Experimental model-facing output reduction, iterative-summary consolidation, and per-variable snapshot storage remain opt-in. Their presence in the code is not a claim of measured speed, quality, or token savings. See [Performance changes](https://github.com/telemusai/optimus-agent/blob/main/docs/performance-update.md) and [Metrics](https://github.com/telemusai/optimus-agent/blob/main/docs/performance-metrics.md).

## OCC agent communication

OCC (Optimus Compact Communication) combines structured agent messaging with optional multi-agent reasoning. OCC3.1 is a text-based workflow; OCC3.2 is the existing experimental latent-state transport. Ordinary conversational messages can still use plain text.

| Level | What it does | Status on main |
| --- | --- | --- |
| **OCC-1 — structured English** | Uses a deterministic `KEY=VALUE` grammar for task identity, status, findings, evidence references, and next actions. Agents can validate and reconstruct the message without guessing. | Available throughout; the authoring format and fallback. |
| **OCC-2 — symbolic dialects** | Encodes eligible OCC-1 messages using a shared, versioned symbol codebook. The receiver reuses a codebook already present in its context instead of receiving the full legend with every message. | Enabled by default for chats without a saved preference; selected adaptively per message. |
| **OCC3.1 — TextMAS** | Planner, Critic and Refiner exchange text before the ordinary parent agent judges the drafts and answers or executes the task. | Off by default. Sequential and hierarchical modes use the selected ordinary model API; no latent server is required. These extra model calls consume tokens and add latency. |
| **OCC3.2 — latent communication** | Experimental native handoff of captured model state between compatible family agents. | Exposed through `occ3_handoff` only after configured activation and live verification. Both subagents must use explicitly OCC-3-supported models with matching exact model/runtime identity. Ordinary hosted APIs or an ordinary DGX model entry are not enough. |

OCC-2 negotiates a shared dialect and considers message size, codebook cost, available evaluation evidence, and recent decode failures. Enabling it does not force every message into symbols: small messages, incompatible peers, and messages rejected by the selection guards stay on OCC-1. Plain text and OCC-1 deltas keep their existing form. The enabled experimental path can use unevaluated dialects under reference cost assumptions, so enablement is not proof of savings for your model pair. Each symbolic message retains an OCC-1 fallback; invalid symbolic data uses the validated fallback and records a failure for future selection.

In the repository's DGX GLM 5.3 evaluation, OCC-2 reduced average **wire tokens per item** by 38.6% on the 60-item development split and 39.4% on the 54-item holdout, with the reported fidelity and comprehension checks passing. These results apply to that model pair and workload; they do not establish equivalent savings across other models or total session costs. Codebook setup has an upfront cost that must be amortized over repeated messages. See the [evaluation report](reports/occ2opt/FINAL-REPORT.md) and [holdout results](reports/occ2opt/LIVE-EVAL-HOLDOUT.md).

### Control OCC for the current chat

```text
/occ                     # open communication controls
/occ status              # show the independent modes
/occ 2 on                # enable adaptive OCC-2
/occ 2 off               # use OCC-1 only for structured messages
/occ 3 sequential        # enable OCC3.1 sequential TextMAS
/occ 3 hierarchical      # enable OCC3.1 independent drafts, then final judgement
/occ 3 off               # disable OCC3.1 only
/occ 3.1 sequential      # explicit OCC3.1 alias
/occ 3.2 on              # opt into latent communication for a supported model
/occ 3.2 off             # disable the latent preference only
```

Settings remain **per chat** and survive resume and daemon restart. Subagents dynamically inherit their nearest parent's saved preference unless they have their own override; unrelated chats and independent forks keep their own settings. Upgrading to v0.1.34 enables OCC-2 in chats with no saved preference, including resumed chats. A previously saved off preference stays off. OCC-1 remains available as the fallback in either mode.

OCC3.1 runs three tool-free preparation calls: **Planner**, **Critic**, then **Refiner**. Sequential mode passes earlier drafts to later stages. Hierarchical mode gives all three stages the same original context without peer drafts, then gives their text to the parent **Judger/executor**. The independent stages currently execute serially. The final parent keeps its normal tools and approval policy. Only genuine user turns in the root chat start this workflow; background messages, internal continuations and child sessions do not recursively multiply it. This is an Optimus product adaptation, not the exact benchmark harness or a claim that benchmark scores transfer to this workflow. See [OCC3.1 / OCC3.2](resources/agent/docs/occ3-modes.md) for costs, limits and failure handling.

**Command migration in v0.1.45:** `/occ 3 off` now controls TextMAS, not latent communication. Use `/occ 3.2 off` for latent. `/occ 3 on` gives migration guidance rather than silently enabling either feature. Bare `/occ 3`, `/occ 3.1` and `/occ 3.2` do not change a setting. The existing `/occ occ3 on|off` argument alias remains explicitly latent. There is no `/occ3` slash command. TextMAS controls require a host advertising `occ31_textmas`; older hosts remain usable but cannot enable this feature.

The OCC3.2 menu checks the selected model's `occ3` configuration and refuses enablement for unsupported models. For example, use the explicitly configured **DGX MTP (OCC-3)** model for both subagents, not its ordinary DGX MTP counterpart. `/occ status` reports the saved preference and configuration eligibility. When the selected model is OCC-3 configured but settings.json would decline activation, `/occ status` names the missing settings and `/occ 3.2 on` warns instead of reporting success. The chat override gates native actions and is inherited by subagents. With no override, an installed native connector follows the global opt-in. Installing the connector still requires the existing `agentCommunication.occ3Enabled` and `occ3Experimental` settings, a configured endpoint, and a successful live handshake. When activation declines for a model with an enabled `occ3` block, the daemon log records `occ3 activation declined reason=<code>`; ordinary models stay silent. Both sender and receiver require native permits and matching verified model/runtime identity.

Agents are instructed to use `occ3_handoff` when it is exposed and the pair is eligible, and ordinary OCC-2/OCC-1/TXT messaging otherwise. They discover the configured model and pass its exact provider/model selector to both subagents (for example, `dgx-glm53-occ3/glm-5.3` when listed), using its configured endpoints and credentials rather than remembered SSH routes. The first `occ3_handoff` call arms capture without sending; after `capture_armed`, the agent emits concise source content and calls it again for the same receiver. `agent_message.send` does not automatically transfer native state. The status bar shows delivery lights only; the **OCC3.1** light pulses while a TextMAS run is actively executing, and the **OCC3.2** light blinks while native latent transport is actively delivering, and that pulse still requires a completed native-use receipt; a preference, handshake, or queued handoff is not completion or proof of semantic accuracy. See the [agent-message guide](resources/agent/skills/agent-message/SKILL.md) for the supported API and fallback behavior.

## Jev integration

[Jev by TypeSafe AI](https://typesafe.ai/) is a System One model that returns typed judgments and probabilities. Optimus uses those judgments for bounded decisions around tools, code search, context, and ongoing work. With **Jev Dynamic**, the agent can also ask Jev task-specific questions through `jev_decide`, including choosing an option, assessing a yes/no condition, rating candidates, or sampling a coin-flip result. Your selected coding model handles the conversation and implementation.

**Official links:** [Jev website](https://typesafe.ai/) · [Get an API key](https://console.typesafe.ai/keys) · [Quick start](https://docs.typesafe.ai/introduction/quickstart) · [HTTP API](https://docs.typesafe.ai/api) · [Models and pricing](https://docs.typesafe.ai/models).

### Install the API key

Use a current [Rust installation](#rust-implementation). The native integration is included; enabling it does not require installing a separate Jev SDK. Jev is **off by default**, and adding a credential does not enable it.

1. Sign in to the [TypeSafe console and create an API key](https://console.typesafe.ai/keys).
2. Configure the key using the platform instructions below.
3. Open Optimus and run `/jev status` to check the credential source. Run `/jev models` for an explicit authenticated catalog request. Key presence alone does not verify API access; a catalog response verifies that request, not an inference or an applied feature.

**Windows:** enter `/jev key` in Optimus, then paste the key into its credential prompt. The saved credential is encrypted with Windows DPAPI at `<agent-dir>/jev/typesafe.jev-credential.json`. `/jev key clear` removes that saved credential; an environment-provided key can still take effect.

**Linux/macOS:** provide `TYPESAFE_API_KEY` in the environment used to start Optimus. For a single terminal session, this Bash example reads the key without echoing it or putting its value into shell history:

```bash
read -r -s -p "TypeSafe API key: " TYPESAFE_API_KEY
printf '\n'
export TYPESAFE_API_KEY
optimus-agent
```

If you already keep the key in a protected environment file, source that existing file in the same shell before launching instead. Already-running daemons/workers retain their environment; restart the relevant Optimus services with the configured environment when changing an environment-provided key.

On Linux/macOS, for persistent setup with the maintained `scripts/optimus-agent` launcher, its optional `<agent-dir>/jev/env` file accepts `TYPESAFE_API_KEY=your-key` (or `JEV_API_KEY=your-key`). Use a private editor to enter the key and restrict the file to its owner with `chmod 600`. It must be a regular file owned by the current user; symlinks are rejected. The launcher parses it as data, never as shell code. This file is plaintext, not an encrypted store. An existing key in the process environment takes precedence over the launcher file.

The maintained launcher defaults `<agent-dir>` to `~/.config/optimus-rust`; `PRIME_AGENT_CODING_AGENT_DIR` overrides it. Direct/source launches normally use `~/.prime/agent` and do not automatically load the launcher's `jev/env` file. Credential lookup uses the saved Windows credential first, then `TYPESAFE_API_KEY`, then `JEV_API_KEY`. Linux/macOS do not have the Windows DPAPI store: `/jev key` cannot save a credential there, and writing `KEY=value` at the DPAPI JSON path does not configure it. Keep keys out of source control, chat messages, and browser-side code.

### Enable the full Jev feature set

After configuring the API key, enter these commands in the Optimus TUI:

```text
/jev full-jev on
/jev full-jev status
/jev status
```

**Full-Jev is a persisted, global overlay for the active agent directory.** It enables Compare + Active, every registered feature gate, and independent request-local compaction across sessions using that directory. **Dynamic and additive memory retrieval are included automatically, including for existing full-Jev profiles.** Bare `/jev full-jev` also enables it. The overlay takes precedence over saved session, global, and inherited controls without overwriting them. A running older binary must be upgraded and restarted to gain the new features.

To leave full-Jev, use `/jev full-jev off`. This restores the saved settings, which may themselves enable Jev. While the overlay is active, individual mode, feature, compaction, and default edits are refused; turn the overlay off before customizing them.

For an immediate exit from the current chat, `/jev off` **while full-Jev is active** removes the global overlay and disables both decisions and compaction in that chat. Other chats return to their saved settings. Without the overlay, `/jev off` disables only decisions: also run `/jev compact off` to disable independent compaction.

The bordered agents bar keeps agent counts on the left and shows Jev on the right while decisions or independent compaction are enabled. It displays the mode, current activity, request count, API-reported input/output tokens, last request latency, and failures when space permits. Narrow terminals use compact totals or just the mode. `—` means unavailable; `+` marks partial token totals after missing usage, failed attempts, or cancellation. These are current-chat worker-lifetime counters, excluding child agents; restarting the worker resets them. Polling this display makes no extra TypeSafe requests.

Automatic activation disclosures disappear after five seconds. `/jev status`, `/jev full-jev status`, and `/jev help` remain available for deliberate inspection.

### Modes and individual controls

| Mode | Behavior |
| --- | --- |
| Off | No feature decision calls; independent compaction keeps its own setting. |
| Compare | Records shadow recommendations without applying feature decisions. Independently enabled compaction can still affect outgoing context. |
| Active | Applies accepted decisions only at supported native boundaries with the relevant feature gates enabled. |
| Compare + Active | Records comparisons and active outcomes from the same boundary request, without a duplicate comparison request. |

For a smaller configuration, leave the full-Jev overlay off and select individual controls:

```text
/jev                          # menu
/jev compare                  # shadow decisions (also: /jev on)
/jev active
/jev compare-active
/jev compact on               # independently enable request-local compaction
/jev compact status
/jev compact off
/jev off
/jev default compare          # default for sessions without an explicit mode
/jev default compact off
```

Outside full-Jev, an explicit session setting wins over its global default. Children inherit a snapshot of their parent's saved controls and can override it. `/jev on` means Compare; it does not enable full-Jev. Feature gates, mode, and compaction are separate settings. Only `tool_requirement` and `complexity` have feature defaults of true; the other gates default to false, and no decision calls occur while the mode is Off.

With the full-Jev overlay off, enter these commands individually in the Optimus TUI to enable the following feature gates. Select `/jev active` or `/jev compare-active` to allow supported effects, or `/jev compare` for shadow decisions:

```text
/jev feature tool_requirement on
/jev feature complexity on
/jev feature tool_candidates on
/jev feature context_relevance on
/jev feature code_search_relevance on
/jev feature code_search_filtering on
/jev feature code_search_reranking on
/jev feature line_find on
/jev feature memory_relevance on
/jev feature memory on
/jev feature result_sufficiency on
/jev feature loop_control on
/jev feature retry_classification on
/jev feature verification on
/jev feature trace_observer on
/jev feature skill_suggestion on
/jev feature guardrails_input on
/jev feature guardrails_output on
/jev feature retrieval_safety on
/jev feature citation_check on
/jev feature dynamic on
```

Replace `on` with `off` to disable an individual gate, and use `/jev status` to inspect the effective settings. These commands do not enable the full-Jev overlay or independent compaction. Dynamic requires Active or Compare + Active; Compare alone does not expose `jev_decide`.

### What full-Jev enables

| Area | Feature gates and bounded behavior |
| --- | --- |
| Tools and effort | `tool_requirement` can withdraw the outgoing request's tool catalog. `complexity` can move an already-set request reasoning effort one step. `tool_candidates` filters explicitly optional tools while protecting mandatory/internal tools and forced choices. |
| Context and memory | `context_relevance` filters eligible historical read/search context. The separate `memory` gate adds Jev-assisted memory retrieval in parallel with ordinary recall; normal results are preserved. `memory_relevance` remains the existing optional filter when additive recall is off. Stored memory and durable history are unchanged. |
| Code scanning and search | `code_search_relevance` scores supplied candidates; `code_search_filtering` permits eligible candidates to be removed; `code_search_reranking` orders eligible candidates by query relevance. `line_find` identifies relevant lines in supplied source reads, or reports that the answer is absent. |
| Retrieved evidence | `retrieval_safety` assesses candidate usefulness, possible prompt injection, and contradictions. `citation_check` assesses a claim against its supplied source span with a native quote check. These assessments do not establish facts outside the supplied evidence. |
| Skills and guardrails | `skill_suggestion` assesses the already-loaded skill catalog without loading or executing a skill. `guardrails_input` and `guardrails_output` add advisory input and post-output assessments; they do not grant permissions or create a security sandbox. |
| Progress and control | `result_sufficiency`, `loop_control`, `retry_classification`, `verification`, and `trace_observer` assess outcomes and progress. With full-Jev and an Active-capable mode, accepted control decisions can produce bounded host-owned feedback, queued follow-up, pause/escalation, retry suppression, or verification status. |
| Dynamic questions | `dynamic` exposes `jev_decide` so the agent can ask ad hoc Choice, Noul and Score questions, batch independent questions, and optionally sample Choice probabilities locally. |
| Compaction | The separate `compaction_enabled` control projects eligible old tool-call/result pairs into smaller outgoing context. Recent/protected messages, durable transcripts, and provider-native `/compact` behavior remain intact. It can also run with decision mode Off. |

Code search starts with deterministic retrieval such as `rg --json`, AST queries, or symbol tools. The Python runtime's `rlm.code_search.from_ripgrep(...)` and `rlm.code_search.present(candidates)` expose an explicit candidate set to the native host; keep the complete results in a variable and make `present(...)` the cell's only output. Jev judges bounded supplied candidates and source reads; enabling it does not create an index or scan every file automatically. Filtering requires both relevance and filtering gates plus an Active-capable mode; full-Jev supplies those settings. See the [code-search workflow](docs/JEV_SYSTEM_ONE.md#experimental-code-search-relevance).

For automatic decisions, the native host owns thresholds, freshness checks, deadlines, protected entries, and per-session control budgets. It rejects invalid, stale, unavailable, or insufficient-confidence decisions and retains baseline behavior. Jev cannot change the primary model/provider, grant permissions, execute tools itself, refill budgets, or declare a goal complete. Verification needs explicit correlated evidence; a successful tool call alone is insufficient. Active boundaries add API work and may add latency; quality and savings depend on the task.

### Retrieve memories with Jev

`/jev feature memory on` enables an additional retrieval lane; full-Jev includes it automatically. Normal keyword recall and Jev-assisted retrieval run concurrently. Jev judges a bounded shortlist drawn from the same permitted session, project, host, global, and shared memory sources, including entries with no query-word overlap. It adds at most two nonduplicate memories in a separate 2,000-character budget without displacing normal results. Smaller configured recall limits also constrain the supplement. Missing or changed source files and inactive entries remain excluded.

This is separate from `memory_relevance`, the existing filter over normal recall candidates. With `memory` enabled, normal recall is protected from that filter. In Compare, Jev records recommendations only; Active and Compare + Active can add accepted memories. `/memory recall off` disables both lanes. Unavailable, malformed, timed-out, cancelled, or stale Jev results leave normal recall intact. Each context request can assess up to 16 bounded, credential-redacted memory excerpts with a 1.5-second decision deadline. This is a shortlist search, not an exhaustive semantic index, and added context can increase tokens rather than save them.

### Ask Jev directly from chat

With full-Jev on, Dynamic is ready to use. To enable it individually while full-Jev is off:

```text
/jev active
/jev feature dynamic
```

`/jev feature dynamic` is shorthand for `/jev feature dynamic on`. `/jev feature dynamic off` disables it. Dynamic also works in Compare + Active. These explicit tool calls do not run a separate LLM comparison.

Then ask in ordinary chat:

```text
Get Jev to flip a coin.
Ask Jev whether this patch addresses the error in the supplied log.
Have Jev rate these three candidate solutions from poor to excellent.
```

The agent selects **Choice** for named options, **Noul** for a yes/no probability, or **Score** for an ordered rating. It supplies the relevant context and criteria and can batch up to 64 independent questions. Results include typed answers, probabilities, confidence where available, and the reported model, token usage, latency and attempt count. Dynamic usage contributes to the chat's Jev statistics without claiming estimated token savings.

For random choices, the tool draws fresh local randomness from Jev's returned Choice probabilities. A coin-flip request is therefore not a guaranteed fair 50/50 toss. The raw distribution is retained alongside the sampled result. See the [Jev Dynamic guide](resources/agent/docs/jev-dynamic.md) for the tool format, sampling, cancellation and daemon compatibility.

### System One API and model selection

Optimus sends JSON to `POST https://api.typesafe.ai/v1/systemone` with `Authorization: Bearer <API_KEY>` and `Content-Type: application/json`. The request contains a `model`, a shared `state` (text, object, or array), and a `questions` map. Each question has `type` and `instructions`; independent questions can share one request.

The [three primitives](https://docs.typesafe.ai/primitives) have different meanings:

| Type | Question shape | Answer fields |
| --- | --- | --- |
| `noul` | Yes/no judgment; optional true/false criteria | `noul`: probability of yes, from 0 to 1. Near 0.5 means uncertainty, not medium intensity. No separate confidence field. |
| `choice` | Choose among named options in `criteria` | `choice`, option `probabilities`, and `confidence`. |
| `score` | Assess an ordered rubric supplied in `criteria` | `score` (a probability-weighted level, possibly fractional), `legend`, `probabilities`, and `confidence`. |

With `TYPESAFE_API_KEY` exported in the current shell, this standalone example sends only synthetic task text:

```bash
curl --fail-with-body --silent --show-error \
  https://api.typesafe.ai/v1/systemone \
  -H "Authorization: Bearer ${TYPESAFE_API_KEY:?Set TYPESAFE_API_KEY first}" \
  -H 'Content-Type: application/json' \
  --data-binary @- <<'JSON'
{
  "model": "jev-latest",
  "state": {"task": "Explain this function using only the supplied source."},
  "questions": {
    "needs_file_edit": {
      "type": "noul",
      "instructions": "Does completing this task require modifying a source file?"
    }
  }
}
JSON
```

Read `answers.needs_file_edit.noul` from the JSON response. Answers use your question IDs; the response also identifies the resolved `model` and reports `usage.input_tokens` and `usage.output_tokens`. Probability and confidence describe model judgments, not guaranteed correctness. Application code should choose validated thresholds and preserve a fallback for uncertainty. See the [API reference](https://docs.typesafe.ai/api) and [confidence guide](https://docs.typesafe.ai/confidence).

Optimus defaults to `jev-latest`. `/jev model status` shows the requested model, `/jev model set <model-id>` saves an alias or versioned ID, and `/jev model reset` restores the default. These commands are local and do not validate API access. `/jev models` explicitly fetches `GET https://api.typesafe.ai/v1/models` with the configured credential; it does not automatically select a model. Pin a versioned ID when calibrating behavior and consult the [current model catalog, pricing, and limits](https://docs.typesafe.ai/models) before changing it.

For your own integrations, the official [Python SDK](https://docs.typesafe.ai/sdk/python) installs with `pip install typesafe-sdk`; the [JavaScript/TypeScript SDK](https://docs.typesafe.ai/sdk/javascript) installs with `npm install @typesafe-ai/sdk`. Both can read `TYPESAFE_API_KEY` from the server-side environment. They are optional for using Optimus's built-in Rust integration.

### Data sent, settings, and records

Enabled features and independent compaction send bounded task, code, context, or result excerpts to TypeSafe. The observation bridge omits raw tool arguments and redacts credential-shaped material while constructing bounded excerpts. Redaction is pattern-based: selected private text can still leave the machine. Choose modes and full-Jev's profile-wide scope with that disclosure in mind.

Dynamic sends the state, questions and criteria supplied to `jev_decide` to the configured Jev service. The observation bridge's excerpt redaction does not apply to that explicit payload.

Local Jev settings and records live under `<agent-dir>/jev/`. `jev-settings.json` holds saved controls and the full-Jev overlay; `records.jsonl` includes comparison and active-outcome records. `/jev status` reports credential source, configured gates, and observed or unknown telemetry without printing the key. Enabled, accepted, and applied are different states; an enabled gate or available credential does not prove a feature ran.

See [native System One design and validation](docs/JEV_SYSTEM_ONE.md), [questions and thresholds](docs/JEV_QUESTIONS_AND_THRESHOLDS.md), and [Jev observation data minimization](docs/JEV_DATA_MINIMIZATION.md) for detailed policies and limits.

## Telegram access

Pair a private Telegram bot chat with an Optimus session to send messages, inspect context, change supported session settings, or stop work from your phone.

Start with `/telegram` in the terminal. Setup walks through BotFather, token entry, and a one-time pairing link. Once paired, use `/help` in the bot chat to see the available commands.

The current connector supports one paired private account and text messages. Your computer and agent services must remain running. Pairing grants control of the connected session and its tools: keep the token and pairing link private.

See [Telegram setup and recovery](https://github.com/telemusai/optimus-agent/blob/main/resources/agent/docs/telegram.md).

## Implementation

Optimus has one application implementation: Rust. The original TypeScript application, its npm workspace, SDK examples, and Node release pipeline have been removed. Their history remains in Git.

| Location | Responsibility |
| --- | --- |
| `crates/pi-ai` | Model providers, streaming, authentication, and request/response types |
| `crates/pi-agent-core` | Agent execution and tool-call orchestration |
| `crates/pi-jev` | TypeSafe System One decisions and bounded native effects |
| `crates/pi-tui` | Terminal rendering and interaction |
| `crates/pi-coding-agent` | Application runtime, sessions, daemon/workers, tools, and integrations |
| `prime-agent-runtime` | Persistent Python execution kernel and host bridge |
| `resources/agent` | Bundled Python skills, themes, terminal images, HTML export assets, and reference documentation |

The Python runtime remains required for executing agent-generated Python and bundled skills. The resource bundle's `package.json` contains identity metadata read by Rust; it has no npm dependencies or entry point. JavaScript in the HTML session viewer runs in the browser. Optional developer utilities and the separately configured Windows cloud-model gateway may use Node; launching and building Optimus do not require Node or npm.

Native behavior and remaining limitations are documented in [Rust validation notes](docs/RUST_MAIN_READINESS.md). See also the [Rust-only validation record](docs/RUST_ONLY_VALIDATION.md). Removing the reference implementation does not establish feature parity for previously unsupported behavior.

## Get started

### Rust implementation

For an installed Rust release, launch it from your project directory with:

```bash
optimus-agent
```

The maintained launcher is [`scripts/optimus-agent`](scripts/optimus-agent). See [the installation layout and launcher guide](docs/RUST_LAUNCHER.md). In the TUI, `/model` opens searchable model selection; `/model <search>` prefills the search or selects an exact, unambiguous reference.

Reopen the last saved conversation in the current project with:

```bash
optimus-agent --continue
```

Automatic continuation skips empty drafts. To choose a particular saved session, use `optimus-agent --resume /path/to/session.jsonl`.

### Build and run from source

Install Rust/Cargo 1.98.0 or newer, Python 3.11 or newer, `uv`, and a Bash shell. Windows uses native Rust with Git Bash and the MSVC build tools. Then:

```bash
git clone https://github.com/telemusai/optimus-agent.git
cd optimus-agent
cargo build --locked -p pi-coding-agent --bin optimus-rust
./optimus-agent.sh --help
./optimus-agent.sh
```

`optimus-agent.sh` launches the Rust executable and preserves the caller's working directory. `OPTIMUS_RUST_BINARY` can select a release or cross-target executable. The native application prepares its Python environment through `uv` when tools first need it. Use the project's own environment when running its tests or code through Optimus.

To install a release build from this checkout:

```bash
./install.sh
```

The installer builds with Cargo, stages the executable with matching resources, checks `--version`, and activates a new release under `~/.local/share/optimus-rust/releases/`. It installs the `optimus-agent` launcher under `~/.local/bin`; add that directory to PATH. Previous releases and user configuration are retained. For an already-built executable, use `./install.sh --binary /path/to/optimus-rust` (or `optimus-rust.exe` on Windows). See [installation and release bundles](docs/RUST_LAUNCHER.md).

For a separate development profile on macOS/Linux:

```bash
PRIME_AGENT_CODING_AGENT_DIR="$PWD/.port-env/agent" \
  ./optimus-agent.sh --daemon-socket /tmp/optimus-dev-$UID.sock
```

Keep the resource bundle and Python runtime with the executable; copying the executable alone is not a complete installation. Existing `PRIME_AGENT_*` variables and `.prime` paths retain their names for configuration and session continuity. Do not run competing builds against the same active profile.

On first launch, use `/login` to configure a provider, `/model` to select a model, and `/effort` to choose its supported reasoning level. Use [the development guide](resources/agent/docs/development.md) for checks and profile isolation.

## Everyday commands

Use **Ctrl+S** to stash an unfinished prompt. After an ordinary prompt is accepted, the saved draft returns to an empty input box, including pasted content and image markers. Rejected submissions, session changes and newly typed text leave the stash intact.

| Command | Purpose |
| --- | --- |
| `/login` | Configure provider authentication |
| `/model`, `/effort` | Select a model and supported reasoning level |
| `/new`, `/resume`, `/name` | Start, reopen, or name a session |
| `/context`, `/usage` | Inspect context and recorded token usage |
| `/compact` | Request context compaction |
| `/memory` | Inspect and manage memory |
| `/refine` | Refine reusable harness instructions and knowledge |
| `/goal`, `/autonomous` | Manage objectives and autonomous continuation |
| `/heartbeat` | Configure recurring session prompts |
| `/tree`, `/fork`, `/clone` | Navigate or branch session history |
| `/telegram` | Manage the Telegram connection |
| `/occ` | Control OCC-2, OCC3.1 TextMAS and the supported-model OCC3.2 latent preference independently |
| `/jev` | Configure Jev credentials, models, full-Jev, Dynamic questions, individual feature gates, and compaction |
| `/settings`, `/mcp`, `/reload` | Configure and reload integrations and resources |

## Safety and compatibility

Optimus executes model-generated code and commands with the permissions of its host user. **A separate worker or Python process is not a security sandbox.** Use an external sandbox or restricted account for untrusted work, review changes, and keep recoverable checkpoints.

Preserve sessions, memory, configuration, and credentials when upgrading. New transcript encodings or checkpoint formats can require their matching readers; switching to an older executable is not automatically a safe rollback. Do not run competing builds against the same active profile.

## Documentation

- [Documentation index](https://github.com/telemusai/optimus-agent/blob/main/resources/agent/docs/index.md)
- [Architecture](https://github.com/telemusai/optimus-agent/blob/main/resources/agent/docs/architecture.md)
- [RLM workflows](https://github.com/telemusai/optimus-agent/blob/main/resources/agent/docs/rlm.md) and [Skills](https://github.com/telemusai/optimus-agent/blob/main/resources/agent/docs/skills.md)
- [Background agents](https://github.com/telemusai/optimus-agent/blob/main/resources/agent/docs/long-running-agents.md)
- [Project memory](https://github.com/telemusai/optimus-agent/blob/main/resources/agent/docs/project-memory.md)
- [MCP integrations](https://github.com/telemusai/optimus-agent/blob/main/resources/agent/docs/mcp-integrations.md)
- [Jev setup and API](#jev-integration), [Dynamic questions](resources/agent/docs/jev-dynamic.md), [native integration](docs/JEV_SYSTEM_ONE.md), and [official Jev website](https://typesafe.ai/)
- [Providers and authentication](https://github.com/telemusai/optimus-agent/blob/main/resources/agent/docs/providers.md)
- [Settings](https://github.com/telemusai/optimus-agent/blob/main/resources/agent/docs/settings.md)
- [Performance metrics](https://github.com/telemusai/optimus-agent/blob/main/docs/performance-metrics.md)
- [Development](https://github.com/telemusai/optimus-agent/blob/main/resources/agent/docs/development.md)

Some linked documentation retains upstream terminology. The source of truth for Optimus development is [telemusai/optimus-agent](https://github.com/telemusai/optimus-agent).

## Contributing

Keep changes focused, describe the behavior they alter, and test the affected paths. Preserve provider-specific contracts, memory scopes, session compatibility, and Windows behavior. Performance changes should include measurements; Rust contributions should demonstrate behavior, not just successful compilation.

See [AGENTS.md](https://github.com/telemusai/optimus-agent/blob/main/AGENTS.md) and [CONTRIBUTING.md](https://github.com/telemusai/optimus-agent/blob/main/CONTRIBUTING.md) for repository conventions.

## Foundations and acknowledgements

Optimus builds on [Prime Agent](https://github.com/PrimeIntellect-ai/prime-agent) and [Pi](https://github.com/earendil-works/pi). We thank the Prime Intellect team, Mario Zechner, and the contributors to both projects for the agent, RLM, continual-harness, provider, and terminal foundations.

The project retains that lineage while developing its own runtime, integrations, and operating model. Original copyright notices are preserved.

## License

[MIT](https://github.com/telemusai/optimus-agent/blob/main/LICENSE).

## Citation

If you use Optimus Agent in your research, please cite [The Unified Agent Hypothesis: Toward Synergistic Memory, Communication, and Coordination](https://doi.org/10.5281/zenodo.25596972):

```bibtex
@misc{quattrone2026unifiedagent,
  author = {Quattrone, Anthony and Khoury, Hisham and Naghizade, Elham},
  title = {The Unified Agent Hypothesis: Toward Synergistic Memory, Communication, and Coordination},
  year = {2026},
  month = dec,
  publisher = {Zenodo},
  version = {v1},
  doi = {10.5281/zenodo.25596972},
  url = {https://doi.org/10.5281/zenodo.25596972},
  note = {Preprint}
}
```
