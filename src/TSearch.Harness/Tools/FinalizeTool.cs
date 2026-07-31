using System.Globalization;
using System.Text.Json.Nodes;
using TSearch.Harness.Internal;

namespace TSearch.Harness.Tools;

/// <summary><c>finalize_ranking</c>: submit the final ranked list and end the session.</summary>
internal sealed class FinalizeTool(AgentConfig config, ToolSchema schema) : HarnessTool(config, schema)
{
    /// <inheritdoc />
    public override ValueTask<ToolResult> ExecuteAsync(
        JsonObject args,
        SessionState state,
        ToolContext context,
        CancellationToken cancellationToken = default) =>
        ValueTask.FromResult(Finalize(args, state, context.IsLastRound));

    private ToolResult Finalize(JsonObject args, SessionState state, bool isLastRound)
    {
        static ToolResult Reject(JsonObject payload) =>
            new() { Payload = PythonJson.Dumps(payload) };

        static string N(int value) => value.ToString(CultureInfo.InvariantCulture);

        var ranking = args["ranking"] as JsonArray ?? [];

        if (ranking.Count == 0)
        {
            return Reject(new JsonObject
            {
                ["accepted"] = false,
                ["error"] =
                    "Empty ranking rejected. Submit your best candidates " +
                    "from your current context (saved chunks + this round's seen).",
                ["saved_set_size"] = state.PersistentSaved.Count,
                ["saved_sample"] = JsonHelpers.ToJsonArray(state.PersistentSaved.Keys.Take(10)),
                ["seen_this_round_size"] = state.SeenThisRound.Count,
            });
        }

        if (args["covered_concepts"] is not JsonArray coveredArray ||
            args["unresolved_concepts"] is not JsonArray unresolvedArray)
        {
            return Reject(new JsonObject
            {
                ["accepted"] = false,
                ["error"] =
                    "covered_concepts and unresolved_concepts are required " +
                    "(arrays of strings). Declare which atoms of your query " +
                    "decomposition are supported by the final ranking and which " +
                    "are still open.",
            });
        }

        var coveredConcepts = JsonHelpers.NormalizeConcepts(coveredArray);
        var unresolvedConcepts = JsonHelpers.NormalizeConcepts(unresolvedArray);

        if (coveredConcepts.Count == 0 && unresolvedConcepts.Count == 0)
        {
            return Reject(new JsonObject
            {
                ["accepted"] = false,
                ["error"] =
                    "At least one of covered_concepts or unresolved_concepts " +
                    "must be non-empty. Decompose your query and declare coverage.",
            });
        }

        var overlap = coveredConcepts.Intersect(unresolvedConcepts, StringComparer.Ordinal)
            .Order(StringComparer.Ordinal)
            .ToList();
        if (overlap.Count > 0)
        {
            return Reject(new JsonObject
            {
                ["accepted"] = false,
                ["error"] =
                    "covered_concepts and unresolved_concepts overlap: " +
                    $"{PythonRepr.List(overlap)}. Pick one bucket per concept.",
            });
        }

        var totalConcepts = coveredConcepts.Count + unresolvedConcepts.Count;
        var unresolvedRatio = totalConcepts > 0 ? unresolvedConcepts.Count / (double)totalConcepts : 0.0;
        if (!isLastRound && unresolvedRatio >= Config.FinalizeUnresolvedRejectRatio)
        {
            return Reject(new JsonObject
            {
                ["accepted"] = false,
                ["error"] =
                    "finalize_ranking rejected: " +
                    $"{N(unresolvedConcepts.Count)}/{N(totalConcepts)} " +
                    $"concepts still unresolved ({N((int)(unresolvedRatio * 100))}%). " +
                    "Finalize is for when the query is actually covered. " +
                    "Call save_and_advance instead to continue in a fresh " +
                    "round targeting the unresolved concepts.",
                ["covered_declared"] = JsonHelpers.ToJsonArray(coveredConcepts),
                ["unresolved_declared"] = JsonHelpers.ToJsonArray(unresolvedConcepts),
                ["unresolved_ratio"] = JsonHelpers.PyFloat(PythonJson.Round(unresolvedRatio, 2)),
                ["is_last_round"] = isLastRound,
            });
        }

        var normalized = new List<RankedEntry>();
        var invalidEntries = new List<string>();
        var shortReasons = new List<string>();

        foreach (var item in ranking)
        {
            if (item is not JsonObject entry)
            {
                continue;
            }

            var chunkId = JsonHelpers.PyGet(entry, "chunk_id").Trim();
            var reason = JsonHelpers.PyGet(entry, "reason").Trim();
            if (chunkId.Length == 0)
            {
                continue;
            }

            var isValidId = state.SeenThisRound.Contains(chunkId) || state.PersistentSaved.ContainsKey(chunkId);
            if (!isValidId)
            {
                invalidEntries.Add(chunkId);
                continue;
            }

            if (reason.Length < Config.MinReasonLen)
            {
                shortReasons.Add(chunkId);
                continue;
            }

            normalized.Add(new RankedEntry(chunkId, reason));
        }

        if (normalized.Count == 0)
        {
            return Reject(new JsonObject
            {
                ["accepted"] = false,
                ["error"] =
                    "Your ranking contains 0 valid entries after " +
                    "validation. chunk_ids must come from your saved " +
                    "set or from this round's search results. Reasons " +
                    $"must be ≥{N(Config.MinReasonLen)} chars.",
                ["invalid_chunk_ids"] = JsonHelpers.ToJsonArray(invalidEntries.Take(20)),
                ["short_reason_ids"] = JsonHelpers.ToJsonArray(shortReasons.Take(20)),
                ["saved_sample"] = JsonHelpers.ToJsonArray(state.PersistentSaved.Keys.Take(10)),
                ["seen_this_round_sample"] = JsonHelpers.ToJsonArray(state.SeenThisRound.Take(10)),
            });
        }

        var payload = new JsonObject
        {
            ["accepted"] = true,
            ["n_ranked_submitted"] = ranking.Count,
            ["n_ranked_valid"] = normalized.Count,
            ["covered_concepts"] = JsonHelpers.ToJsonArray(coveredConcepts),
            ["unresolved_concepts"] = JsonHelpers.ToJsonArray(unresolvedConcepts),
        };

        state.FinalCoverage = new CoverageDeclaration(coveredConcepts, unresolvedConcepts);

        if (invalidEntries.Count > 0)
        {
            payload["dropped_invalid_chunk_ids"] = JsonHelpers.ToJsonArray(invalidEntries.Take(20));
        }

        if (shortReasons.Count > 0)
        {
            payload["dropped_short_reason_ids"] = JsonHelpers.ToJsonArray(shortReasons.Take(20));
        }

        if (normalized.Count < Config.FinalizeShortRankingThreshold)
        {
            payload["warning"] =
                "Very short ranking accepted, but multi-hop queries usually " +
                "need 4-8 evidence documents — confirm this is intentional.";
        }

        return new ToolResult
        {
            Payload = PythonJson.Dumps(payload),
            Accepted = true,
            FinalizedRanking = normalized,
        };
    }
}
