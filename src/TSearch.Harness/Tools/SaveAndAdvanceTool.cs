using System.Globalization;
using System.Text.Json.Nodes;
using TSearch.Harness.Internal;

namespace TSearch.Harness.Tools;

/// <summary>
/// <c>save_and_advance</c>: end the round and carry the saved set into the next round.
/// </summary>
internal sealed class SaveAndAdvanceTool(AgentConfig config, ToolSchema schema) : HarnessTool(config, schema)
{
    /// <inheritdoc />
    public override ToolResult? Gate(JsonObject args, SessionState state, ToolContext context)
    {
        if (!context.IsLastRound)
        {
            return null;
        }

        var payload = new JsonObject
        {
            ["error"] = "this is the last round; save_and_advance is disabled. Call finalize_ranking.",
        };
        return new ToolResult { Payload = PythonJson.Dumps(payload) };
    }

    /// <inheritdoc />
    public override ValueTask<ToolResult> ExecuteAsync(
        JsonObject args,
        SessionState state,
        ToolContext context,
        CancellationToken cancellationToken = default) =>
        ValueTask.FromResult(SaveAndAdvance(args, state));

    private ToolResult SaveAndAdvance(JsonObject args, SessionState state)
    {
        static ToolResult Reject(string message, Action<JsonObject>? extra = null)
        {
            var payload = new JsonObject { ["accepted"] = false, ["error"] = message };
            extra?.Invoke(payload);
            return new ToolResult { Payload = PythonJson.Dumps(payload) };
        }

        static string Len(int value) => value.ToString(CultureInfo.InvariantCulture);

        // Python reads these as `args.get(key) or []`, so any falsy value — "", 0, false, {} —
        // is an empty list rather than a type error.
        if (!JsonHelpers.TryGetPyList(args, "saved_chunks", out var savedChunksRaw))
        {
            return Reject("saved_chunks must be an array of {chunk_id, reason}.");
        }

        if (!JsonHelpers.TryGetPyList(args, "drop_from_saved", out var dropFromSavedRaw))
        {
            return Reject("drop_from_saved must be an array of chunk_ids.");
        }

        if (!IsStringOrMissing(args, "round_summary") || !IsStringOrMissing(args, "next_round_goal"))
        {
            return Reject("round_summary and next_round_goal must be strings.");
        }

        var roundSummary = JsonHelpers.GetString(args, "round_summary");
        var nextRoundGoal = JsonHelpers.GetString(args, "next_round_goal");

        var coveredRaw = args["covered_concepts"];
        var unresolvedRaw = args["unresolved_concepts"];
        if (coveredRaw is not JsonArray coveredArray || unresolvedRaw is not JsonArray unresolvedArray)
        {
            return Reject(
                "covered_concepts and unresolved_concepts must be arrays of strings " +
                "(one of them may be empty, but both must be present as arrays).");
        }

        var coveredConcepts = JsonHelpers.NormalizeConcepts(coveredArray);
        var unresolvedConcepts = JsonHelpers.NormalizeConcepts(unresolvedArray);

        if (coveredConcepts.Count == 0 && unresolvedConcepts.Count == 0)
        {
            return Reject(
                "At least one of covered_concepts or unresolved_concepts must be non-empty. " +
                "Decompose your query into atomic concepts and declare which are supported vs. still open.");
        }

        var overlap = coveredConcepts.Intersect(unresolvedConcepts, StringComparer.Ordinal)
            .Order(StringComparer.Ordinal)
            .ToList();
        if (overlap.Count > 0)
        {
            return Reject(
                "covered_concepts and unresolved_concepts overlap: " +
                $"{PythonRepr.List(overlap)}. A concept is either supported by evidence or still open — pick one.");
        }

        var dropIds = new List<string>();
        foreach (var item in dropFromSavedRaw)
        {
            var id = JsonHelpers.PyStr(item);
            if (id.Length > 0)
            {
                dropIds.Add(id);
            }
        }

        var normalizedSaved = new List<RankedEntry>();
        foreach (var item in savedChunksRaw)
        {
            if (item is not JsonObject chunk)
            {
                continue;
            }

            var chunkId = JsonHelpers.PyGet(chunk, "chunk_id").Trim();
            var reason = JsonHelpers.PyGet(chunk, "reason").Trim();
            if (chunkId.Length == 0)
            {
                continue;
            }

            normalizedSaved.Add(new RankedEntry(chunkId, reason));
        }

        if (state.SearchesThisRound < Config.MinSearchesBeforeSave)
        {
            return Reject(
                $"save_and_advance requires at least {Len(Config.MinSearchesBeforeSave)} searches this round " +
                $"(you made {Len(state.SearchesThisRound)}).");
        }

        if (normalizedSaved.Count < Config.MinSavedPerSaveCall)
        {
            return Reject(
                $"save_and_advance requires saving at least {Len(Config.MinSavedPerSaveCall)} chunk. " +
                $"If no chunk is worth saving after {Len(Config.MinSearchesBeforeSave)}+ searches, call " +
                "finalize_ranking with prior saved chunks, or keep searching.");
        }

        if (roundSummary.Trim().Length < Config.MinRoundSummaryLen)
        {
            return Reject(
                $"round_summary too short (len={Len(roundSummary.Trim().Length)}, min={Len(Config.MinRoundSummaryLen)}). " +
                "Describe what you covered, what's remaining, new leads, and what didn't work.");
        }

        if (nextRoundGoal.Trim().Length < Config.MinNextGoalLen)
        {
            return Reject(
                $"next_round_goal too short (len={Len(nextRoundGoal.Trim().Length)}, min={Len(Config.MinNextGoalLen)}). " +
                "State the concept to pursue and specific angles to try.");
        }

        var savedIds = normalizedSaved.Select(entry => entry.ChunkId).ToHashSet(StringComparer.Ordinal);
        var dropIdSet = new HashSet<string>(dropIds, StringComparer.Ordinal);
        var savedDropOverlap = savedIds.Intersect(dropIdSet, StringComparer.Ordinal)
            .Order(StringComparer.Ordinal)
            .ToList();
        if (savedDropOverlap.Count > 0)
        {
            return Reject(
                $"chunk_ids cannot appear in both saved_chunks and drop_from_saved: {PythonRepr.List(savedDropOverlap)}");
        }

        foreach (var chunkId in dropIdSet)
        {
            if (!state.PersistentSaved.ContainsKey(chunkId))
            {
                return Reject(
                    $"drop_from_saved references chunk_id '{chunkId}' which is not in your currently-saved set.",
                    payload => payload["current_saved_sample"] =
                        JsonHelpers.ToJsonArray(state.PersistentSaved.Keys.Take(10)));
            }
        }

        foreach (var entry in normalizedSaved)
        {
            if (entry.Reason.Length < Config.MinReasonLen)
            {
                return Reject(
                    $"reason for chunk_id '{entry.ChunkId}' too short " +
                    $"(len={Len(entry.Reason.Length)}, min={Len(Config.MinReasonLen)}). " +
                    "Name the specific fact or entity this chunk contributes.");
            }

            var isValidSource = state.SeenThisRound.Contains(entry.ChunkId) ||
                                state.PersistentSaved.ContainsKey(entry.ChunkId);
            if (!isValidSource)
            {
                return Reject(
                    $"chunk_id '{entry.ChunkId}' is not in this round's search results or in your saved set. " +
                    "You can only save chunks you actually received via search this round, or update reasons " +
                    "for chunks already in your saved set.",
                    payload =>
                    {
                        payload["seen_this_round_sample"] = JsonHelpers.ToJsonArray(state.SeenThisRound.Take(10));
                        payload["persistent_saved_sample"] = JsonHelpers.ToJsonArray(state.PersistentSaved.Keys.Take(10));
                    });
            }
        }

        foreach (var chunkId in dropIdSet)
        {
            state.PersistentSaved.Remove(chunkId);
        }

        var newlyAdded = 0;
        var updatedReason = 0;
        foreach (var entry in normalizedSaved)
        {
            if (state.PersistentSaved.TryGetValue(entry.ChunkId, out var existing))
            {
                existing.Reason = entry.Reason;
                updatedReason++;
            }
            else
            {
                state.PersistentSaved[entry.ChunkId] = new SavedChunk(
                    entry.ChunkId,
                    state.ChunkSnippetCache.GetValueOrDefault(entry.ChunkId, string.Empty),
                    entry.Reason,
                    state.CurrentRound,
                    state.ChunkScoreCache.GetValueOrDefault(entry.ChunkId, 0.0));
                newlyAdded++;
            }
        }

        var pending = new PendingAdvance(
            RoundSummary: roundSummary.Trim(),
            NextRoundGoal: nextRoundGoal.Trim(),
            CoveredConcepts: coveredConcepts,
            UnresolvedConcepts: unresolvedConcepts,
            GoalCarriedFromPrevRound: state.RoundSummaries.Count > 0
                ? state.RoundSummaries[^1].NextRoundGoal
                : "initial decomposition of the query");

        var result = new JsonObject
        {
            ["accepted"] = true,
            ["round_closed"] = state.CurrentRound,
            ["next_round"] = state.CurrentRound + 1,
            ["saved_set_size_after"] = state.PersistentSaved.Count,
            ["newly_added"] = newlyAdded,
            ["updated_reason"] = updatedReason,
            ["dropped"] = dropIdSet.Count,
        };

        if (state.PersistentSaved.Count > Config.SavedSoftCap)
        {
            result["warning"] =
                $"saved set has {Len(state.PersistentSaved.Count)} chunks — over the soft cap of " +
                $"{Len(Config.SavedSoftCap)}. Consider using drop_from_saved in the next save_and_advance " +
                "to trim redundant entries.";
        }

        if (state.RoundSummaries.Count > 0)
        {
            var previousUnresolved = state.RoundSummaries[^1].UnresolvedConcepts.ToHashSet(StringComparer.Ordinal);
            var currentUnresolved = unresolvedConcepts.ToHashSet(StringComparer.Ordinal);
            if (currentUnresolved.Count > 0 && currentUnresolved.SetEquals(previousUnresolved))
            {
                result["advisory"] =
                    "unresolved_concepts is unchanged from last round. If another round's search angles " +
                    "wouldn't realistically close them, the remaining evidence may not be in the corpus — " +
                    "consider finalize_ranking and declaring the residual concepts as honestly unresolved.";
            }
        }

        return new ToolResult
        {
            Payload = PythonJson.Dumps(result),
            Accepted = true,
            PendingAdvance = pending,
        };
    }

    /// <summary>
    /// True when the key is absent — the harness defaults it to <c>""</c> and lets the length gate
    /// reject it — or holds an actual string. An explicit JSON null is a type error, as in Python.
    /// </summary>
    private static bool IsStringOrMissing(JsonObject args, string key) =>
        !args.TryGetPropertyValue(key, out var node)
            ? true
            : node is JsonValue value && value.TryGetValue<string>(out _);
}
