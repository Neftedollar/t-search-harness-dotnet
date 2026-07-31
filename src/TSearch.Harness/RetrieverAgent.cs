// Portions of this file reproduce model-visible text from the t-search-harness project
// (https://github.com/turbo-llm/t-search-harness), licensed under Apache-2.0. That text is the
// operating point T-Search was trained against and must not be edited. See NOTICE.

using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Agents.AI;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using TSearch.Harness.Clients;
using TSearch.Harness.Internal;
using TSearch.Harness.Tools;

namespace TSearch.Harness;

/// <summary>
/// The conversation session for a <see cref="RetrieverAgent"/>.
/// </summary>
/// <remarks>
/// Every retrieval is self-contained — the round loop builds its own context and only chunks the
/// model saves cross a round boundary — so a session carries no state between runs.
/// </remarks>
public sealed class RetrieverSession : AgentSession;

/// <summary>
/// The round-based agentic-search retriever for the T-Search model.
/// </summary>
/// <remarks>
/// <para>
/// A session runs up to <see cref="AgentConfig.MaxRounds"/> rounds; each round starts with a fresh
/// context and only chunks the model explicitly saves via <c>save_and_advance</c> carry forward.
/// Three tools drive the loop — <c>search_corpus</c>, <c>save_and_advance</c>,
/// <c>finalize_ranking</c> — and <see cref="RetrieveAsync"/> returns a ranked
/// <see cref="RetrievalResult"/>.
/// </para>
/// <para>
/// The harness drives the tool loop itself rather than delegating to automatic function invocation:
/// which tools are offered changes per turn, every tool result carries an appended state line, and
/// a round boundary rebuilds the message list from scratch. That control is the harness — it is the
/// operating point T-Search was trained against.
/// </para>
/// <para>Thread-safe: all mutable state lives inside a <see cref="RetrieveAsync"/> call.</para>
/// </remarks>
public sealed class RetrieverAgent : AIAgent
{
    private static readonly string[] s_topLevelSamplingKeys =
        ["temperature", "top_p", "presence_penalty", "frequency_penalty"];

    private static readonly string[] s_extraBodySamplingKeys =
        ["top_k", "min_p", "repetition_penalty"];

    private readonly AgentConfig _config;
    private readonly IChatClient _chatClient;
    private readonly ISearchClient _searchClient;
    private readonly Dictionary<string, HarnessTool> _tools;
    private readonly ILogger _log;
    private readonly TimeProvider _timeProvider;

    /// <summary>Creates a retriever over a chat client and a search backend.</summary>
    /// <param name="config">The tuned operating point; defaults are the trained configuration.</param>
    /// <param name="chatClient">
    /// An OpenAI-compatible chat client, ideally <see cref="TSearchChatClient"/>. Do not wrap it in
    /// automatic function invocation — the harness invokes the tools itself. The agent does not
    /// take ownership: dispose it yourself, and not before the last retrieval completes.
    /// </param>
    /// <param name="searchClient">
    /// Your corpus search backend. Not owned by the agent; dispose it yourself if it needs it.
    /// </param>
    /// <param name="logger">Optional logger for per-round progress and backend failures.</param>
    /// <param name="timeProvider">
    /// Optional clock driving retry backoff; defaults to <see cref="TimeProvider.System"/>. Supply
    /// a fake one to exercise retry paths without real delays.
    /// </param>
    public RetrieverAgent(
        AgentConfig config,
        IChatClient chatClient,
        ISearchClient searchClient,
        ILogger<RetrieverAgent>? logger = null,
        TimeProvider? timeProvider = null)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(chatClient);
        ArgumentNullException.ThrowIfNull(searchClient);

        _config = config;
        _chatClient = chatClient;
        _searchClient = searchClient;
        _log = logger ?? (ILogger)NullLogger<RetrieverAgent>.Instance;
        _timeProvider = timeProvider ?? TimeProvider.System;

        var schemas = ToolSchemaLoader.Load(config);
        _tools = new Dictionary<string, HarnessTool>(StringComparer.Ordinal)
        {
            ["search_corpus"] = new SearchTool(config, schemas["search_corpus"], _log, _timeProvider),
            ["save_and_advance"] = new SaveAndAdvanceTool(config, schemas["save_and_advance"]),
            ["finalize_ranking"] = new FinalizeTool(config, schemas["finalize_ranking"]),
        };

        var nonDefault = config.NonDefaultValues();
        if (nonDefault.Count > 0)
        {
            _log.LogInformation("non-default config: {Config}", string.Join(", ", nonDefault.Select(kv => $"{kv.Key}={kv.Value}")));
        }
    }

    /// <inheritdoc />
    public override string? Name => "t-search-retriever";

    /// <inheritdoc />
    public override string? Description =>
        "Round-based agentic retriever: searches a corpus over multiple rounds and returns a ranked evidence set.";

    /// <summary>
    /// Runs the round-based retrieval loop and returns ranked documents.
    /// </summary>
    /// <param name="query">The user query.</param>
    /// <param name="maxResults">Max documents in the final ranking; defaults to the config value.</param>
    /// <param name="budgetTokens">Per-round token budget; defaults to the config value.</param>
    /// <param name="cancellationToken">Cancels the session.</param>
    /// <returns>The ranking plus per-run telemetry and the raw transcript.</returns>
    public async Task<RetrievalResult> RetrieveAsync(
        string query,
        int? maxResults = null,
        int? budgetTokens = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(query);

        var config = _config;
        var maxRounds = config.MaxRounds;
        var resultLimit = maxResults ?? config.MaxResults;
        var roundBudget = budgetTokens ?? config.BudgetTokens;

        var state = new SessionState();
        var budget = new ContextBudget(roundBudget, config.HardLockRatio);

        var searchCalls = 0;
        var searchTurns = 0;
        var saveAndAdvanceCalls = 0;
        var finalizeCalls = 0;
        var finalizeRejected = 0;
        var saveRejected = 0;

        var allRoundMessages = new List<IReadOnlyList<TranscriptMessage>>();
        var lastRoundSearchesSnapshot = 0;

        var messages = ContextBuilder.BuildInitialMessages(query, maxRounds);

        var termination = TerminationReason.MaxRoundsReached;
        IReadOnlyList<RankedEntry> finalizedRanking = [];
        var consecutiveEmptyAssistant = 0;
        var turnsThisRound = 0;

        while (state.CurrentRound <= maxRounds)
        {
            budget.CurrentTokens = Transcript.EstimateTokens(messages);
            var hardLocked = budget.HardLocked;
            var isLastRound = state.CurrentRound >= maxRounds;

            if (turnsThisRound >= config.MaxTurnsPerRound)
            {
                _log.LogWarning(
                    "round={Round} hit turn cap ({Cap}); terminating",
                    state.CurrentRound,
                    config.MaxTurnsPerRound);
                termination = TerminationReason.MaxRoundsReached;
                break;
            }

            var allowedTools = new List<HarnessTool> { _tools["search_corpus"] };
            if (!isLastRound)
            {
                allowedTools.Add(_tools["save_and_advance"]);
            }

            allowedTools.Add(_tools["finalize_ranking"]);
            var allowedToolNames = allowedTools.Select(tool => tool.Name).ToHashSet(StringComparer.Ordinal);

            _log.LogInformation(
                "round={Round} turn={Turn} tokens~{Tokens}/{Budget} saved={Saved} " +
                "searches_this_round={Searches} hard_locked={HardLocked} last_round={LastRound}",
                state.CurrentRound,
                turnsThisRound,
                budget.CurrentTokens,
                budget.MaxTokens,
                state.PersistentSaved.Count,
                state.SearchesThisRound,
                hardLocked,
                isLastRound);

            var turn = await CallModelAsync(messages, allowedTools, cancellationToken).ConfigureAwait(false);
            if (turn is null)
            {
                termination = TerminationReason.LlmError;
                break;
            }

            turnsThisRound++;

            if (turn.Usage?.InputTokenCount is > 0)
            {
                budget.CurrentTokens = (int)(turn.Usage.InputTokenCount.Value + (turn.Usage.OutputTokenCount ?? 0));
            }

            var assistantMessage = new TranscriptMessage(
                "assistant",
                WrapInlineReasoning(turn.Reasoning, turn.Content),
                turn.ToolCalls.Count > 0
                    ? [.. turn.ToolCalls.Select(call => new TranscriptToolCall(call.Id, "function", call.Name, call.RawArguments))]
                    : null);
            messages.Add(assistantMessage);

            if (turn.ToolCalls.Count == 0)
            {
                consecutiveEmptyAssistant++;
                _log.LogWarning(
                    "round={Round} empty assistant (no tool_calls), streak={Streak}",
                    state.CurrentRound,
                    consecutiveEmptyAssistant);

                if (consecutiveEmptyAssistant >= config.FreeTextGuardLimit)
                {
                    termination = TerminationReason.FreeTextLoop;
                    break;
                }

                messages.Add(new TranscriptMessage(
                    "user",
                    "Every turn must contain tool calls. Your last " +
                    "message had no tool call. Make a tool call now: " +
                    "search_corpus, save_and_advance, or " +
                    "finalize_ranking."));
                continue;
            }

            consecutiveEmptyAssistant = 0;

            PendingAdvance? pendingAdvance = null;
            var pendingFinalize = false;
            var turnHadProgressCall = false;
            var turnHadLockedSearch = false;
            var turnHadSuccessfulSearch = false;

            foreach (var call in turn.ToolCalls)
            {
                string payload;

                if (!allowedToolNames.Contains(call.Name))
                {
                    payload = PythonJson.Dumps(new JsonObject
                    {
                        ["error"] =
                            $"Tool '{call.Name}' is not available in this turn. " +
                            $"Allowed tools: {PythonRepr.List(allowedToolNames.Order(StringComparer.Ordinal))}.",
                    });
                }
                else if (pendingAdvance is not null)
                {
                    payload = PythonJson.Dumps(new JsonObject
                    {
                        ["error"] = "round already advanced by an earlier tool call in this turn; this call is ignored.",
                    });
                }
                else if (pendingFinalize)
                {
                    payload = PythonJson.Dumps(new JsonObject
                    {
                        ["error"] = "session already ended by finalize_ranking earlier in this turn; this call is ignored.",
                    });
                }
                else if (_tools.TryGetValue(call.Name, out var tool))
                {
                    var context = new ToolContext(hardLocked, isLastRound, _searchClient);
                    var gated = tool.Gate(call.Arguments, state, context);
                    var result = gated ?? await tool.ExecuteAsync(call.Arguments, state, context, cancellationToken)
                        .ConfigureAwait(false);
                    payload = result.Payload;

                    switch (call.Name)
                    {
                        case "search_corpus":
                            if (result.LockedSearch)
                            {
                                turnHadLockedSearch = true;
                            }
                            else if (result.Accepted)
                            {
                                searchCalls++;
                                turnHadProgressCall = true;
                                turnHadSuccessfulSearch = true;
                            }

                            break;

                        case "save_and_advance":
                            if (result.Accepted)
                            {
                                pendingAdvance = result.PendingAdvance;
                                saveAndAdvanceCalls++;
                                turnHadProgressCall = true;
                            }
                            else
                            {
                                saveRejected++;
                            }

                            break;

                        case "finalize_ranking":
                            if (result.Accepted)
                            {
                                finalizedRanking = result.FinalizedRanking;
                                pendingFinalize = true;
                                finalizeCalls++;
                                turnHadProgressCall = true;
                            }
                            else
                            {
                                finalizeRejected++;
                                state.FinalizeRejectCount++;
                            }

                            break;
                    }
                }
                else
                {
                    payload = PythonJson.Dumps(new JsonObject { ["error"] = $"Unknown tool: {call.Name}" });
                }

                var stateLine = StateLine.Render(budget, state, config, hardLocked, isLastRound, maxRounds);
                messages.Add(new TranscriptMessage("tool", $"{payload}\n\n{stateLine}", ToolCallId: call.Id));
            }

            if (turnHadSuccessfulSearch)
            {
                searchTurns++;
            }

            if (turnHadProgressCall)
            {
                state.LockedSearchTurnsStreak = 0;
            }
            else if (turnHadLockedSearch)
            {
                state.LockedSearchTurnsStreak++;
                if (state.LockedSearchTurnsStreak >= config.LockedSearchStreakLimit)
                {
                    _log.LogWarning("round={Round} locked-search streak hit limit; terminating", state.CurrentRound);
                    termination = TerminationReason.SearchLockLoop;
                    break;
                }
            }

            if (pendingFinalize)
            {
                termination = TerminationReason.Finalized;
                break;
            }

            if (pendingAdvance is not null)
            {
                state.RoundSummaries.Add(new RoundSummary(
                    Round: state.CurrentRound,
                    Goal: pendingAdvance.GoalCarriedFromPrevRound,
                    Summary: pendingAdvance.RoundSummary,
                    CoveredConcepts: pendingAdvance.CoveredConcepts,
                    UnresolvedConcepts: pendingAdvance.UnresolvedConcepts,
                    NextRoundGoal: pendingAdvance.NextRoundGoal));

                state.SearchesPerRound.Add(state.SearchesThisRound);
                lastRoundSearchesSnapshot = state.SearchesThisRound;
                allRoundMessages.Add(messages.ToList());

                state.CurrentRound++;
                state.ResetForNewRound();
                turnsThisRound = 0;

                if (state.CurrentRound > maxRounds)
                {
                    termination = TerminationReason.MaxRoundsReached;
                    break;
                }

                messages = ContextBuilder.BuildRoundNMessages(query, state, pendingAdvance.NextRoundGoal, maxRounds);
            }
        }

        var trailingSearches = state.SearchesThisRound != 0 ? state.SearchesThisRound : lastRoundSearchesSnapshot;
        while (state.SearchesPerRound.Count < state.CurrentRound)
        {
            state.SearchesPerRound.Add(trailingSearches);
        }

        allRoundMessages.Add(messages.ToList());

        var documents = FinalRanking.Build(finalizedRanking, state, resultLimit);

        var persistentSavedFinal = state.PersistentSaved.Values
            .Select(chunk => new SavedChunkInfo(chunk.ChunkId, chunk.Reason, chunk.RoundSaved, chunk.Score))
            .ToList();

        var roundsCompleted = termination == TerminationReason.Finalized
            ? state.CurrentRound
            : Math.Min(state.CurrentRound, maxRounds);

        _log.LogInformation(
            "retrieve done: termination={Termination} rounds_completed={Rounds} search_calls={SearchCalls} " +
            "search_turns={SearchTurns} save_and_advance={Saves} finalize={Finalizes} save_rejected={SaveRejected} " +
            "finalize_rejected={FinalizeRejected} saved_final={SavedFinal} search_duplicates={Duplicates}",
            termination.ToWireString(),
            roundsCompleted,
            searchCalls,
            searchTurns,
            saveAndAdvanceCalls,
            finalizeCalls,
            saveRejected,
            finalizeRejected,
            state.PersistentSaved.Count,
            state.SearchDuplicateCount);

        return new RetrievalResult
        {
            Query = query,
            Documents = documents,
            TotalSearchCalls = searchCalls,
            TotalSearchTurns = searchTurns,
            TotalFinalizeCalls = finalizeCalls,
            RoundsCompleted = roundsCompleted,
            TerminationReason = termination,
            SaveAndAdvanceCount = saveAndAdvanceCalls,
            Messages = messages,
            AllRoundMessages = allRoundMessages,
            PersistentSavedFinal = persistentSavedFinal,
            RoundSummaries = state.RoundSummaries,
            SearchesPerRound = state.SearchesPerRound,
            ToolCallCounts = new ToolCallCounts(
                Search: searchCalls,
                SearchTurns: searchTurns,
                SaveAndAdvance: saveAndAdvanceCalls,
                FinalizeRanking: finalizeCalls,
                SaveRejected: saveRejected,
                FinalizeRejected: finalizeRejected),
            RetrievedDocIds = [.. state.GlobalSeenChunkIds.Order(StringComparer.Ordinal)],
            FinalCoverageDeclaration = state.FinalCoverage,
            FinalizeRejectCount = state.FinalizeRejectCount,
            SearchDuplicateCount = state.SearchDuplicateCount,
        };
    }

    // ── chat-client turn ────────────────────────────────────────────────────

    private sealed record ModelToolCall(string Id, string Name, JsonObject Arguments, string RawArguments);

    private sealed record ModelTurn(
        string Content,
        string? Reasoning,
        IReadOnlyList<ModelToolCall> ToolCalls,
        UsageDetails? Usage);

    /// <summary>Runs one chat turn with retry, returning null when every attempt fails.</summary>
    private async Task<ModelTurn?> CallModelAsync(
        IReadOnlyList<TranscriptMessage> messages,
        IReadOnlyList<HarnessTool> tools,
        CancellationToken cancellationToken)
    {
        var options = BuildChatOptions(tools);
        var chatMessages = Transcript.ToChatMessages(messages);

        for (var attempt = 0; attempt < _config.LlmMaxTries; attempt++)
        {
            try
            {
                using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(_config.LlmTimeoutSeconds));
                using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, timeout.Token);

                var response = await _chatClient.GetResponseAsync(chatMessages, options, linked.Token)
                    .ConfigureAwait(false);
                return ReadTurn(response);
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                // The caller cancelled; that is not a failed turn.
                throw;
            }
            catch (Exception exception) when (IsTransient(exception))
            {
                var wait = Math.Min(Math.Pow(2, attempt) + Random.Shared.NextDouble(), 30);
                _log.LogWarning(
                    "LLM call attempt {Attempt} failed: {Error} – retrying in {Wait:F1}s",
                    attempt + 1,
                    exception.Message,
                    wait);
                await Task.Delay(TimeSpan.FromSeconds(wait), _timeProvider, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception exception)
            {
                _log.LogError(exception, "Unexpected LLM error");
                return null;
            }
        }

        _log.LogError("All LLM retries exhausted");
        return null;
    }

    /// <summary>
    /// Transport and API-status failures are retried; anything else ends the session, mirroring
    /// the Python harness, which retries on <c>APIError</c> — the base of every status error —
    /// plus connection and timeout errors.
    /// </summary>
    /// <remarks>
    /// Caller cancellation is filtered out before this runs, so a remaining
    /// <see cref="OperationCanceledException"/> can only be this attempt's own timeout, which is
    /// exactly the case Python retries.
    /// </remarks>
    private static bool IsTransient(Exception exception) =>
        exception is ChatEndpointException
            or HttpRequestException
            or TimeoutException
            or IOException
            or OperationCanceledException;

    private static ModelTurn ReadTurn(ChatResponse response)
    {
        var content = new StringBuilder();
        var reasoning = new StringBuilder();
        var toolCalls = new List<ModelToolCall>();

        foreach (var message in response.Messages)
        {
            if (message.Role != ChatRole.Assistant)
            {
                continue;
            }

            foreach (var item in message.Contents)
            {
                switch (item)
                {
                    case TextReasoningContent thinking:
                        reasoning.Append(thinking.Text);
                        break;

                    case TextContent text:
                        content.Append(text.Text);
                        break;

                    case FunctionCallContent call:
                        var arguments = Transcript.ArgumentsToJson(call.Arguments);

                        // Prefer the model's own argument text so the transcript — and the next
                        // request that replays it — carries exactly what came off the wire.
                        var raw = call.AdditionalProperties?.TryGetValue(TSearchChatClient.RawArgumentsKey, out var stored) == true
                                  && stored is string rawText
                            ? rawText
                            : PythonJson.Dumps(arguments);

                        toolCalls.Add(new ModelToolCall(call.CallId, call.Name, arguments, raw));
                        break;
                }
            }
        }

        return new ModelTurn(
            content.ToString(),
            reasoning.Length > 0 ? reasoning.ToString() : null,
            toolCalls,
            response.Usage);
    }

    /// <summary>Folds reasoning into assistant content as a <c>&lt;think&gt;</c> prefix.</summary>
    private static string WrapInlineReasoning(string? reasoning, string content)
    {
        if (string.IsNullOrEmpty(reasoning))
        {
            return content;
        }

        return string.IsNullOrEmpty(content)
            ? $"<think>\n{reasoning}\n</think>"
            : $"<think>\n{reasoning}\n</think>\n\n{content}";
    }

    private ChatOptions BuildChatOptions(IReadOnlyList<HarnessTool> tools)
    {
        var options = new ChatOptions
        {
            ModelId = _config.Model,
            // ChatOptions carries these as float; the config keeps Python's double precision.
            Temperature = (float)_config.Temperature,
            TopP = (float)_config.TopP,
            MaxOutputTokens = _config.MaxTokensPerTurn,
            ToolMode = ChatToolMode.Auto,
            AllowMultipleToolCalls = true,
            Tools = [.. tools.Select(tool => tool.Schema.Declaration)],
        };

        // ChatOptions carries temperature/top_p as float, which would put 0.699999988079071 on the
        // wire. Pass the configured doubles alongside so a parity-faithful client emits 0.7.
        options.AdditionalProperties = new AdditionalPropertiesDictionary
        {
            ["temperature"] = _config.Temperature,
            ["top_p"] = _config.TopP,
        };

        foreach (var (key, value) in _config.SamplingExtra)
        {
            if (value is null)
            {
                continue;
            }

            var recognized = s_topLevelSamplingKeys.Contains(key, StringComparer.Ordinal);
            if (recognized)
            {
                ApplyTopLevelSampling(options, key, value);
            }
            else if (s_extraBodySamplingKeys.Contains(key, StringComparer.Ordinal))
            {
                recognized = true;
                if (key == "top_k" && TryToDouble(value, out var topK))
                {
                    options.TopK = (int)topK;
                }
            }

            if (recognized)
            {
                // Also record it verbatim: top_k / min_p / repetition_penalty have no ChatOptions
                // property, and TSearchChatClient reads this to put them on the wire the way
                // Python's extra_body does.
                options.AdditionalProperties[key] = value;
            }
            else
            {
                _log.LogWarning("sampling_extra key '{Key}' is not recognized and was dropped", key);
            }
        }

        return options;
    }

    /// <summary>
    /// Reads a sampling value as a number. Values can arrive as CLR primitives or, when they came
    /// from YAML or JSON, as <see cref="JsonValue"/> nodes.
    /// </summary>
    private static bool TryToDouble(object value, out double result)
    {
        if (value is JsonValue node)
        {
            return double.TryParse(node.ToJsonString(), NumberStyles.Float, CultureInfo.InvariantCulture, out result);
        }

        if (value is IConvertible)
        {
            result = Convert.ToDouble(value, CultureInfo.InvariantCulture);
            return true;
        }

        result = 0;
        return false;
    }

    private static void ApplyTopLevelSampling(ChatOptions options, string key, object value)
    {
        if (!TryToDouble(value, out var parsed))
        {
            return;
        }

        var number = (float)parsed;
        switch (key)
        {
            case "temperature":
                options.Temperature = number;
                break;
            case "top_p":
                options.TopP = number;
                break;
            case "presence_penalty":
                options.PresencePenalty = number;
                break;
            case "frequency_penalty":
                options.FrequencyPenalty = number;
                break;
        }
    }

    // ── AIAgent surface ─────────────────────────────────────────────────────

    /// <inheritdoc />
    protected override ValueTask<AgentSession> CreateSessionCoreAsync(CancellationToken cancellationToken = default) =>
        ValueTask.FromResult<AgentSession>(new RetrieverSession());

    /// <inheritdoc />
    protected override ValueTask<JsonElement> SerializeSessionCoreAsync(
        AgentSession session,
        JsonSerializerOptions? jsonSerializerOptions = null,
        CancellationToken cancellationToken = default) =>
        ValueTask.FromResult(JsonDocument.Parse("{}").RootElement.Clone());

    /// <inheritdoc />
    protected override ValueTask<AgentSession> DeserializeSessionCoreAsync(
        JsonElement serializedState,
        JsonSerializerOptions? jsonSerializerOptions = null,
        CancellationToken cancellationToken = default) =>
        ValueTask.FromResult<AgentSession>(new RetrieverSession());

    /// <summary>
    /// Runs the retriever as a plain agent: the last user message is the query, and the response
    /// carries the ranking as JSON.
    /// </summary>
    /// <remarks>
    /// The full <see cref="RetrievalResult"/> — telemetry and transcript — is attached to the
    /// response's <see cref="AgentResponse.AdditionalProperties"/> under <c>retrieval_result</c>.
    /// Call <see cref="RetrieveAsync"/> directly when you want it typed.
    /// </remarks>
    protected override async Task<AgentResponse> RunCoreAsync(
        IEnumerable<ChatMessage> messages,
        AgentSession? session = null,
        AgentRunOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(messages);

        // Materialize once: a single-pass enumerable would yield nothing on a second scan and the
        // query would silently become empty.
        var input = messages as IReadOnlyList<ChatMessage> ?? [.. messages];
        var query = input.LastOrDefault(message => message.Role == ChatRole.User)?.Text
                    ?? input.LastOrDefault()?.Text
                    ?? string.Empty;

        var result = await RetrieveAsync(query, cancellationToken: cancellationToken).ConfigureAwait(false);

        var ranking = new JsonArray();
        foreach (var document in result.Documents)
        {
            ranking.Add((JsonNode)new JsonObject
            {
                ["rank"] = document.Rank,
                ["chunk_id"] = document.ChunkId,
                ["score"] = JsonHelpers.PyFloat(document.Score),
                ["text"] = document.Text,
            });
        }

        return new AgentResponse(new ChatMessage(ChatRole.Assistant, PythonJson.Dumps(ranking)))
        {
            AgentId = Id,
            AdditionalProperties = new AdditionalPropertiesDictionary { ["retrieval_result"] = result },
        };
    }

    /// <inheritdoc />
    protected override async IAsyncEnumerable<AgentResponseUpdate> RunCoreStreamingAsync(
        IEnumerable<ChatMessage> messages,
        AgentSession? session = null,
        AgentRunOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        // The round loop has no meaningful partial output — a ranking is only valid once the
        // session finalizes — so the streaming surface yields the completed response.
        var response = await RunCoreAsync(messages, session, options, cancellationToken).ConfigureAwait(false);
        foreach (var update in response.ToAgentResponseUpdates())
        {
            yield return update;
        }
    }
}
