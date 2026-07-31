using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Extensions.Logging;
using TSearch.Harness.Clients;
using TSearch.Harness.Internal;

namespace TSearch.Harness.Tools;

/// <summary>
/// <c>search_corpus</c>: semantic search with saved-set / within-round dedup and
/// hard-lock / duplicate-query gates.
/// </summary>
internal sealed class SearchTool : HarnessTool
{
    private const int SearchBackendRetries = 3;

    private readonly int _defaultTopK;
    private readonly ILogger _log;
    private readonly TimeProvider _timeProvider;

    public SearchTool(AgentConfig config, ToolSchema schema, ILogger log, TimeProvider? timeProvider = null)
        : base(config, schema)
    {
        _log = log;
        _timeProvider = timeProvider ?? TimeProvider.System;
        _defaultTopK = TryReadInt(schema.Parameters["properties"]?["top_k"]?["default"], out var declared) && declared > 0
            ? declared
            : 5;
    }

    /// <summary>
    /// Coerces a model-supplied <c>top_k</c>, falling back to the schema default.
    /// </summary>
    /// <remarks>
    /// Python accepts a positive <c>int</c> that is not a <c>bool</c>. The value can arrive either
    /// as a parsed JSON number or as a boxed CLR integer depending on the chat client, so both
    /// have to be read.
    /// </remarks>
    private int CoerceTopK(JsonNode? raw) => TryReadInt(raw, out var topK) && topK > 0 ? topK : _defaultTopK;

    /// <summary>Reads a node as an integer, rejecting booleans and non-integral numbers.</summary>
    private static bool TryReadInt(JsonNode? node, out int result)
    {
        result = 0;
        if (node is not JsonValue value)
        {
            return false;
        }

        // A JSON bool would convert cleanly to 1/0; Python explicitly excludes it.
        if (value.TryGetValue<bool>(out _))
        {
            return false;
        }

        if (value.GetValueKind() != JsonValueKind.Number)
        {
            return false;
        }

        // Compare against the number's own text so a fractional literal such as 3.0 is rejected,
        // matching Python, where isinstance(3.0, int) is False. This reads the same whether the
        // node is JsonElement-backed (our client) or holds a boxed CLR number (a foreign client).
        return int.TryParse(
            value.ToJsonString(),
            NumberStyles.AllowLeadingSign,
            CultureInfo.InvariantCulture,
            out result);
    }

    /// <inheritdoc />
    public override ToolResult? Gate(JsonObject args, SessionState state, ToolContext context)
    {
        if (context.HardLocked)
        {
            var lockPct = ((int)(Config.HardLockRatio * 100)).ToString(CultureInfo.InvariantCulture);
            var lockMessage =
                $"Round budget at {lockPct}%+. search_corpus is locked for this round. " +
                "Required: call save_and_advance (saved_chunks, drop_from_saved, " +
                "covered_concepts, unresolved_concepts, round_summary, next_round_goal) " +
                "to advance to the next round with fresh context, OR call finalize_ranking " +
                "(ranking, covered_concepts, unresolved_concepts) if current evidence is sufficient.";

            var payload = new JsonObject
            {
                ["error"] = lockMessage,
                ["is_last_round"] = context.IsLastRound,
                ["saved_set_size"] = state.PersistentSaved.Count,
            };
            return new ToolResult { Payload = PythonJson.Dumps(payload), LockedSearch = true };
        }

        var rawQuery = JsonHelpers.PyGet(args, "query").Trim();
        var normalized = string.Join(' ', rawQuery.ToLowerInvariant().Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));

        if (normalized.Length > 0 && state.SearchHistory.Contains(normalized))
        {
            state.SearchDuplicateCount++;
            state.ConsecutiveZeroNewThisRound++;
            var previousRound = state.SearchHistoryRound.GetValueOrDefault(normalized, 0);
            var payload = new JsonObject
            {
                ["error"] = "duplicate_query",
                ["note"] =
                    $"Query '{rawQuery}' was already issued in round {previousRound.ToString(CultureInfo.InvariantCulture)}. " +
                    "Vary terms, paraphrase, or pivot to a different angle.",
            };
            return new ToolResult { Payload = PythonJson.Dumps(payload) };
        }

        if (normalized.Length > 0)
        {
            state.SearchHistory.Add(normalized);
            state.SearchHistoryRound[normalized] = state.CurrentRound;
        }

        return null;
    }

    /// <inheritdoc />
    public override async ValueTask<ToolResult> ExecuteAsync(
        JsonObject args,
        SessionState state,
        ToolContext context,
        CancellationToken cancellationToken = default)
    {
        var payload = await SearchAsync(args, state, context.Search, cancellationToken).ConfigureAwait(false);
        return new ToolResult { Payload = payload, Accepted = true };
    }

    /// <summary>Calls the backend and formats accepted hits for the model.</summary>
    private async Task<string> SearchAsync(
        JsonObject args,
        SessionState state,
        ISearchClient? search,
        CancellationToken cancellationToken)
    {
        var query = JsonHelpers.PyGet(args, "query").Trim();
        if (query.Length == 0)
        {
            return PythonJson.Dumps(new JsonObject { ["error"] = "Empty query." });
        }

        var topK = CoerceTopK(args["top_k"]);

        state.SearchesThisRound++;

        string? lastError = null;
        string? rawJson = null;
        for (var attempt = 0; attempt < SearchBackendRetries; attempt++)
        {
            try
            {
                // A missing client surfaces to the model as a backend error, the same way the
                // Python harness reports the AttributeError it would raise here.
                rawJson = search is null
                    ? throw new InvalidOperationException("no search client was supplied to the agent")
                    : await search.SearchAsync(query, topK, cancellationToken).ConfigureAwait(false);
                break;
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                // The caller cancelled the session; that is not a backend failure.
                throw;
            }
            catch (Exception exception)
            {
                // Every other failure — including an HttpClient timeout, which surfaces as a
                // TaskCanceledException — is surfaced to the model rather than ending the session,
                // matching Python's bare `except Exception`.
                var message = exception.Message;
                lastError = $"{exception.GetType().Name}: {message[..Math.Min(200, message.Length)]}";
                var wait = Math.Min(Math.Pow(2, attempt) + Random.Shared.NextDouble(), 10);
                _log.LogWarning(
                    "search backend call failed (attempt {Attempt}/{Total}): {Error} — retrying in {Wait:F1}s",
                    attempt + 1,
                    SearchBackendRetries,
                    lastError,
                    wait);
                await Task.Delay(TimeSpan.FromSeconds(wait), _timeProvider, cancellationToken).ConfigureAwait(false);
            }
        }

        if (rawJson is null)
        {
            return PythonJson.Dumps(new JsonObject
            {
                ["error"] =
                    "Search backend unavailable after retries. Try a different query, " +
                    "call save_and_advance with what you have, or finalize_ranking.",
                ["backend_error"] = lastError,
            });
        }

        JsonNode? parsed;
        try
        {
            parsed = JsonNode.Parse(rawJson);
        }
        catch (JsonException)
        {
            return PythonJson.Dumps(new JsonObject { ["error"] = "Backend search returned invalid JSON." });
        }

        if (parsed is not JsonArray results)
        {
            return PythonJson.Dumps(new JsonObject { ["error"] = "Backend search returned invalid JSON." });
        }

        var accepted = new JsonArray();
        var newThisTurn = 0;
        var filteredAlreadySaved = 0;
        var filteredSeenThisRound = 0;

        foreach (var hit in results)
        {
            if (hit is not JsonObject item)
            {
                continue;
            }

            var docId = item.TryGetPropertyValue("docid", out var docIdNode)
                ? JsonHelpers.PyStr(docIdNode)
                : string.Empty;
            if (docId.Length == 0)
            {
                continue;
            }

            var snippet = item.TryGetPropertyValue("snippet", out var snippetNode)
                ? snippetNode
                : JsonValue.Create(string.Empty);
            var score = item.TryGetPropertyValue("score", out var scoreNode)
                ? scoreNode
                : JsonValue.Create(0.0);

            if (state.PersistentSaved.ContainsKey(docId))
            {
                filteredAlreadySaved++;
                continue;
            }

            if (state.SeenThisRound.Contains(docId))
            {
                filteredSeenThisRound++;
                continue;
            }

            state.SeenThisRound.Add(docId);
            state.GlobalSeenChunkIds.Add(docId);
            state.ChunkScoreCache[docId] = JsonHelpers.TryToDouble(score, out var numericScore) ? numericScore : 0.0;

            if (!state.ChunkSnippetCache.ContainsKey(docId))
            {
                state.ChunkSnippetCache[docId] = JsonHelpers.PyStr(snippet);
                state.ChunkFirstQuery[docId] = query;
            }

            accepted.Add((JsonNode)new JsonObject
            {
                ["chunk_id"] = docId,
                ["snippet"] = snippet?.DeepClone(),
                ["score"] = score?.DeepClone(),
            });
            newThisTurn++;
        }

        state.ConsecutiveZeroNewThisRound = newThisTurn == 0 ? state.ConsecutiveZeroNewThisRound + 1 : 0;

        var response = new JsonObject
        {
            ["results"] = accepted,
            ["count"] = accepted.Count,
            ["new_this_turn"] = newThisTurn,
        };

        if (filteredAlreadySaved > 0 || filteredSeenThisRound > 0)
        {
            response["filtered"] = new JsonObject
            {
                ["already_in_saved"] = filteredAlreadySaved,
                ["already_seen_this_round"] = filteredSeenThisRound,
            };
        }

        return PythonJson.Dumps(response);
    }
}
