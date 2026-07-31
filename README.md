# T-Search harness for .NET

[![CI](https://github.com/Neftedollar/t-search-harness-dotnet/actions/workflows/ci.yml/badge.svg)](https://github.com/Neftedollar/t-search-harness-dotnet/actions/workflows/ci.yml)
[![NuGet](https://img.shields.io/nuget/v/TSearch.Harness.svg)](https://www.nuget.org/packages/TSearch.Harness)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/Neftedollar/t-search-harness-dotnet/blob/main/LICENSE)

A C# port of the **[official T-Search harness](https://github.com/turbo-llm/t-search-harness)**,
built on **Microsoft Agent Framework** (`Microsoft.Agents.AI`) and `Microsoft.Extensions.AI`.

> **Unofficial community port.** Not affiliated with, endorsed by, or maintained by
> T-Technologies / T-Bank AI Research. The upstream Python harness is the reference
> implementation; this project tracks its behavior. See [NOTICE](https://github.com/Neftedollar/t-search-harness-dotnet/blob/main/NOTICE) for attribution.

The round-based agentic-search retriever for the **T-Search** model
([model card](https://huggingface.co/t-tech/T-Search)). A session runs up to N rounds; each round
starts with a fresh context and only chunks the model explicitly saves via `save_and_advance` carry
forward. Three tools drive the loop — `search_corpus`, `save_and_advance`, `finalize_ranking` — and
`RetrieveAsync(query)` returns a ranked `RetrievalResult`.

The prompts, tool schemas, and thresholds here are the operating point T-Search was trained for —
changing them changes the model's results.

## Install

```bash
dotnet add package TSearch.Harness
```

Requires **.NET 10**. Or build from source:

```bash
git clone https://github.com/Neftedollar/t-search-harness-dotnet
cd t-search-harness-dotnet
dotnet build && dotnet test
```

Dependencies: `Microsoft.Agents.AI`, `Microsoft.Extensions.AI`,
`Microsoft.Extensions.Logging.Abstractions`, `YamlDotNet`.

## Serving the model

You need an OpenAI-compatible endpoint serving `t-tech/T-Search`. **The server must be launched
with a tool-call parser and a reasoning parser** — see the
[model card](https://huggingface.co/t-tech/T-Search) for the reference SGLang command, which uses
`--reasoning-parser qwen3 --tool-call-parser qwen3_coder`.

Without them the model's tool calls arrive as ordinary assistant text, the harness sees no tool
calls at all, and the session force-terminates after two turns with
`TerminationReason.FreeTextLoop` and an empty ranking — with nothing in the result explaining why.
This is the most common first-run failure.

`AgentConfig.Model` must match the server's `--served-model-name`. The default sampling
(temperature 0.7, top-p 1.0) already matches the model card; don't change it.

## Usage

```csharp
using TSearch.Harness;
using TSearch.Harness.Clients;

var config = new AgentConfig { Model = "t-tech/T-Search" };

using var chat = OpenAICompatibleChatClient.Create("http://<sglang-host>:8000/v1", config.Model);
using var search = new HttpSearchClient("http://<search-host>:8000");

var agent = new RetrieverAgent(config, chat, search);
var result = await agent.RetrieveAsync("your query");

if (result.TerminationReason != TerminationReason.Finalized)
{
    Console.Error.WriteLine($"model never submitted a ranking: {result.TerminationReason}");
}

foreach (var doc in result.Documents)
{
    Console.WriteLine($"{doc.Rank} {doc.DocId} {doc.Score} {doc.Text}");
}
```

`RetrieveAsync` **does not throw** on model or backend failure — it returns a result whose
`TerminationReason` is something other than `Finalized`, with `Documents` holding a best-effort
fallback (possibly empty). Check it.

`RetrieveAsync` also takes optional per-call overrides and a cancellation token — all optional
parameters on the one method, not overloads:

```csharp
var result = await agent.RetrieveAsync(
    "your query",
    maxResults: 20,        // overrides AgentConfig.MaxResults for this call
    budgetTokens: 65536,   // overrides AgentConfig.BudgetTokens for this call
    cancellationToken: ct);
```

Unlike every other failure mode, cancellation *does* propagate: you get an
`OperationCanceledException`, not a partial result.

Pass an `ILogger<RetrieverAgent>` as the fourth argument for per-round progress, budget state, and
backend-failure warnings. A five-round session is dozens of LLM round-trips and can run for
minutes; this is the only visibility you get while it does.

### Configuration

`AgentConfig` is an immutable record — every property has a working default, so `new AgentConfig()`
is valid. `Model` is the one property with no usable default.

```csharp
var config = new AgentConfig { MaxRounds = 3 };                 // per property
var config = AgentConfig.FromYaml("agent.yaml");                // from YAML
var config = new AgentConfig().FromEnvironment();               // from the environment
```

> **YAML keys and environment variables use the Python harness's snake_case field names, not the
> C# property names.** `max_rounds` → `RETRIEVER_AGENT_MAX_ROUNDS`. Unrecognized keys are ignored
> without error, so a mistyped key silently leaves the default in place — which for this library
> means silently running a different operating point. The snake_case name of every property is in
> the [hyperparameters table](#hyperparameters).

## Search backend contract

**You bring your own retrieval.** This repo ships the agent harness and the search contract. To run
end-to-end you serve your own retrieval (vector DB + embedder, BM25, your existing search service,
…) over your own corpus and expose it through the one method below.

```csharp
Task<string> SearchAsync(string query, int topK, CancellationToken cancellationToken = default);
```

It returns a JSON **string** encoding a **list** of objects; each item is read as `docid` (string;
empty → skipped), `snippet` (string), `score` (number). `topK` is the count the agent requested in
its `search_corpus` call — the model can vary it per call.

- The harness does **not** truncate `snippet`. Return snippets already bounded in length, or large
  hits will overflow the round's context budget.
- The harness attempts the call **up to 3 times** (2 retries) with backoff, then surfaces the
  failure to the model as a tool error and the session continues. This covers every exception,
  including timeouts.
- An empty list is a valid result; malformed JSON is surfaced to the model rather than crashing.
- Hits already in the saved set or already seen this round are filtered out **before the model sees
  them**, so `search_corpus` can report `count: 0` on a call where you returned ten good hits.
- Implementations must be safe for concurrent calls if you share one agent across requests.
- The contract is a JSON string, not a typed list, on purpose: the backend's raw number tokens
  (`0.90` stays `0.90`) reach the model and the context estimate unchanged.

The simplest path is an in-process wrapper around your retriever — no HTTP server required:

```csharp
using System.Text.Json;
using TSearch.Harness.Clients;

internal sealed class MySearchClient(IMyIndex index) : ISearchClient
{
    public async Task<string> SearchAsync(string query, int topK, CancellationToken ct = default)
    {
        var hits = await index.QueryAsync(query, topK, ct);
        return JsonSerializer.Serialize(
            hits.Select(h => new { docid = h.Id, snippet = h.Text, score = h.Score }));
    }
}
```

If your retrieval already lives behind HTTP, use `HttpSearchClient`: point it at a backend taking
`POST /search {"query","top_k"} -> {"result":[{"doc_id","snippet","score"}]}`, or adapt the remap.
It owns its `HttpClient` when constructed from a URL, so dispose it — or hand it one from
`IHttpClientFactory` via the `HttpSearchClient(HttpClient)` overload in a long-lived service.

## Output contract

`RetrieveAsync` returns a `RetrievalResult`; the ranking is `result.Documents`, a list of
`RankedDocument`:

| member | meaning |
|--------|---------|
| `ChunkId` | the id of the retrieved chunk — the only id the harness carries |
| `DocId` | alias of `ChunkId` (the harness has no separate document id) |
| `Text` | the snippet the retriever saw during search |
| `Score` | backend relevance score (passed through from your search client) |
| `Rank` | 1-based position in the final ranking |
| `RetrievalQuery` | the query that first surfaced this chunk |

The retriever does **not** fetch full documents — `Text` is the snippet. This is the fixed hand-off:
take the ranking and feed it to whatever downstream you like (a generator, a re-ranker, your own
full-text fetch).

`RetrievalResult` also carries `TerminationReason` (the only way to know the retrieval actually
worked) and per-run telemetry: `RoundsCompleted`, `ToolCallCounts`, `RoundSummaries`,
`SearchesPerRound`, `RetrievedDocIds`, `FinalCoverageDeclaration`. The raw transcript is in
`Messages` / `AllRoundMessages`.

> The transcript embeds the full system prompt once per round. Read `Documents` if you only want
> the ranking, and avoid blindly logging the transcript — it re-exposes the harness prompt text.

`TerminationReason` values: `Finalized` (the model submitted a ranking), `MaxRoundsReached`,
`LlmError`, `FreeTextLoop`, `SearchLockLoop`. `ToWireString()` gives the Python spelling.

## Agent Framework integration

`RetrieverAgent` derives from `Microsoft.Agents.AI.AIAgent`, so it drops into workflows, handoffs,
and anything else that consumes an `AIAgent`:

```csharp
var response = await agent.RunAsync("your query");
var result = (RetrievalResult)response.AdditionalProperties!["retrieval_result"]!;
```

`response.Text` is a JSON array of `{"rank", "chunk_id", "score", "text"}` — note this is a
narrower, snake_case projection of `RankedDocument`, not the full record. The typed
`RetrievalResult` is on `AdditionalProperties["retrieval_result"]`. Sessions (`RetrieverSession`)
carry no state: each retrieval is self-contained by design, and `AgentRunOptions` is ignored.

**The harness drives the tool loop itself** rather than delegating to automatic function invocation.
That is deliberate and load-bearing: which tools are offered changes per turn (`save_and_advance` is
withdrawn on the last round), every tool result gets a state line appended, gates run before each
tool body, and a round boundary rebuilds the message list from scratch. So pass a plain
`IChatClient` — **do not** wrap it in `FunctionInvokingChatClient` / `.UseFunctionInvocation()`.

The agent does not take ownership of the injected `IChatClient` or `ISearchClient`; dispose them
yourself, after the last retrieval completes. One agent is safe to use concurrently provided both
injected clients are.

### Why a dedicated chat client

`OpenAICompatibleChatClient.Create` returns a `TSearchChatClient`, which builds the HTTP request
itself. The generic OpenAI adapter reshapes the request on its way out — it rewrites tool schemas
(injecting `additionalProperties`, reordering keys), sends `max_completion_tokens` instead of
`max_tokens`, silently drops `top_k` / `min_p` / `repetition_penalty`, adds `parallel_tool_calls`,
re-indents the model's own tool-call arguments when echoing them back, and omits `content` on
assistant turns carrying tool calls.

Every one of those changes what the model reads. Any `IChatClient` will *run*, but only
`TSearchChatClient` is byte-faithful to the trained operating point.

## Hyperparameters

You are **not expected to change these** — the defaults are the tuned operating point.

| property | YAML / env key | default | what it controls |
|----------|----------------|---------|------------------|
| `Model` | `model` | `null` | model name sent to the endpoint |
| `Temperature` / `TopP` | `temperature` / `top_p` | `0.7` / `1.0` | sampling per LLM turn |
| `MaxTokensPerTurn` | `max_tokens_per_turn` | `16384` | max generated tokens per assistant turn |
| `SamplingExtra` | `sampling_extra` | `{}` | extra sampling params (`top_k`, `min_p`, `repetition_penalty`, …) |
| `MaxRounds` | `max_rounds` | `5` | max rounds per session (a ceiling, not a target) |
| `BudgetTokens` | `budget_tokens` | `32768` | per-round context token budget |
| `MaxResults` | `max_results` | `10` | max documents in the final ranking |
| `HardLockRatio` | `hard_lock_ratio` | `0.75` | budget fraction at which `search_corpus` locks |
| `MinSearchesBeforeSave` | `min_searches_before_save` | `5` | `save_and_advance` is rejected before this many searches |
| `MinSavedPerSaveCall` | `min_saved_per_save_call` | `1` | minimum chunks `save_and_advance` must carry forward |
| `SavedSoftCap` | `saved_soft_cap` | `15` | soft cap on the saved set (advisory only) |
| `MinReasonLen` | `min_reason_len` | `20` | minimum length of a save/finalize reason |
| `MinRoundSummaryLen` | `min_round_summary_len` | `50` | minimum length of `round_summary` |
| `MinNextGoalLen` | `min_next_goal_len` | `30` | minimum length of `next_round_goal` |
| `FinalizeUnresolvedRejectRatio` | `finalize_unresolved_reject_ratio` | `0.5` | reject finalize at this unresolved fraction, unless last round |
| `FinalizeShortRankingThreshold` | `finalize_short_ranking_threshold` | `3` | shorter rankings get a "very short" warning |
| `DegenerateZeroNewThreshold` | `degenerate_zero_new_threshold` | `5` | zero-new-chunk searches before a state warning |
| `FreeTextGuardLimit` | `free_text_guard_limit` | `2` | no-tool-call turns before force-terminate |
| `LockedSearchStreakLimit` | `locked_search_streak_limit` | `2` | locked-search turns before force-terminate |
| `MaxTurnsPerRound` | `max_turns_per_round` | `60` | safety cap on assistant turns per round |
| `LlmTimeoutSeconds` | `llm_timeout_s` | `600` | chat client request timeout, seconds |
| `LlmMaxTries` | `llm_max_tries` | `5` | attempts per turn before the session ends with `LlmError` |

`LlmMaxTries` is .NET-only; upstream hardcodes the same value.

> `BudgetTokens` and `HardLockRatio` are quoted **literally** in the system prompt ("32K",
> "at 75%"), which is not substituted from config — matching upstream. Change them and the model
> reads numbers that no longer describe the gate it is subject to.

The prompts (`Prompts.cs`) and tool schemas (`Tools/schemas.yaml`) *are* the harness — that text
drives what the model does.

## Parity with the Python harness

The port is behavioral, not cosmetic. The test suite asserts it against fixtures copied from — or
generated by executing — the upstream project:

- **System prompt** — byte-for-byte against `_system_prompt_reference.txt`.
- **Round re-entry message** — byte-for-byte against fixtures produced by running upstream's own
  `build_round_n_messages`, including the last-round variant.
- **Tool schemas** — structurally against `_schemas_reference.json`, including `__KEY__`
  threshold substitution.
- **The HTTP request body** — tool schemas verbatim, `max_tokens`, sampling parameters, message
  shape, and verbatim echo of the model's tool-call arguments.
- **State line** — every advisory tier, note ordering, and the truncating percentage.
- **Gate rejections** — the exact strings from upstream's `test_tool_gates.py`.
- **Round loop** — the scripted session from `test_round_loop.py`, plus the hard lock, all five
  termination reasons, and the parallel-call short-circuits.
- **Context budget** — the estimate is `len(json.dumps(messages, ensure_ascii=False)) // 4`, so the
  serializer reproduces CPython's separators, escaping, float `repr`, and code-point length,
  checked against a CPython-generated corpus.
- **Python duck typing** — `str(None)` → `"None"`, `args.get(k) or []` swallowing falsy values,
  `isinstance(x, int)` rejecting `3.0`.

Deliberate divergences, all idiom-level:

| area | Python | here | why |
|------|--------|------|-----|
| async | sync | `Task`-based throughout | .NET idiom; the loop is I/O-bound |
| LLM seam | custom `LLMClient` protocol | `IChatClient` | the framework-native abstraction |
| env binding | implicit on every `AgentConfig()` | explicit `FromEnvironment()` | a library silently reading the environment is surprising in .NET |
| `termination_reason` | string | `TerminationReason` enum | `ToWireString()` gives the Python spelling back |
| tie-breaks | set iteration order | insertion order | the fallback ranking is deterministic run to run |
| retry clock | `time.sleep` | injectable `TimeProvider` | retry paths are testable without real delays |

## Layout

```
src/TSearch.Harness/
  AgentConfig.cs        knobs, YAML/env binding, schema token substitution
  RetrieverAgent.cs     the round loop + AIAgent surface
  Types.cs              the public result contract: RetrievalResult, RankedDocument, …
  Prompts.cs            system prompt and round re-entry template  [upstream text]
  ContextBuilder.cs     per-round message construction
  StateLine.cs          the bracketed status line on every tool result
  FinalRanking.cs       finalize result → ranked documents, with fallback
  SessionState.cs       per-session mutable state
  Tools/                schemas.yaml [upstream] + the three tools and their gates
  Clients/              ISearchClient, HttpSearchClient, TSearchChatClient
  Internal/             CPython-compatible JSON/repr, transcript conversion
tests/TSearch.Harness.Tests/
  Fixtures/             reference prompt, schemas, and CPython-generated corpora
```

## License

[Apache 2.0](https://github.com/Neftedollar/t-search-harness-dotnet/blob/main/LICENSE), matching the
upstream harness. This is a derivative work; see
[NOTICE](https://github.com/Neftedollar/t-search-harness-dotnet/blob/main/NOTICE) for what was
copied and what was changed.
