// Portions of this file reproduce model-visible text from the t-search-harness project
// (https://github.com/turbo-llm/t-search-harness), licensed under Apache-2.0. That text is the
// operating point T-Search was trained against and must not be edited. See NOTICE.

using System.Globalization;
using System.Text;
using TSearch.Harness.Internal;

namespace TSearch.Harness;

/// <summary>Builds the message list each round starts from.</summary>
internal static class ContextBuilder
{
    /// <summary>Builds the round-1 message list: the system prompt plus the query.</summary>
    /// <param name="query">The user query.</param>
    /// <param name="maxRounds">The configured round ceiling.</param>
    public static List<TranscriptMessage> BuildInitialMessages(string query, int maxRounds) =>
    [
        new TranscriptMessage("system", Prompts.RenderSystemPrompt(maxRounds)),
        new TranscriptMessage("user", $"Query: {query}"),
    ];

    /// <summary>
    /// Rebuilds context for round N ≥ 2 with the saved chunks and round history — the only state
    /// that crosses a round boundary.
    /// </summary>
    /// <param name="query">The user query.</param>
    /// <param name="state">The session state carrying saved chunks and round summaries.</param>
    /// <param name="roundGoal">The goal carried from the previous round.</param>
    /// <param name="maxRounds">The configured round ceiling.</param>
    public static List<TranscriptMessage> BuildRoundNMessages(
        string query,
        SessionState state,
        string roundGoal,
        int maxRounds)
    {
        string savedBlock;
        if (state.PersistentSaved.Count > 0)
        {
            var savedLines = new List<string>();
            foreach (var chunk in state.PersistentSaved.Values)
            {
                savedLines.Add(
                    $"## chunk_id: {chunk.ChunkId} (saved in round {chunk.RoundSaved.ToString(CultureInfo.InvariantCulture)})\n" +
                    $"Reason: {chunk.Reason}\n" +
                    $"Snippet:\n{chunk.Snippet}\n\n---");
            }

            savedBlock = string.Join("\n", savedLines);
        }
        else
        {
            savedBlock = "_(no saved chunks yet)_";
        }

        var historyLines = new List<string>();
        var overallCovered = new List<string>();
        var overallSeenConcepts = new List<string>();
        foreach (var summary in state.RoundSummaries)
        {
            var goalText = string.IsNullOrEmpty(summary.Goal) ? "initial decomposition of the query" : summary.Goal;
            var covered = summary.CoveredConcepts;
            var unresolved = summary.UnresolvedConcepts;

            foreach (var concept in covered)
            {
                if (!overallCovered.Contains(concept, StringComparer.Ordinal))
                {
                    overallCovered.Add(concept);
                }
            }

            foreach (var concept in covered.Concat(unresolved))
            {
                if (!overallSeenConcepts.Contains(concept, StringComparer.Ordinal))
                {
                    overallSeenConcepts.Add(concept);
                }
            }

            historyLines.Add(
                $"## Round {summary.Round.ToString(CultureInfo.InvariantCulture)}\n" +
                $"Goal: {goalText}\n" +
                $"Covered concepts (declared in save): {PythonRepr.List(covered)}\n" +
                $"Unresolved concepts (declared in save): {PythonRepr.List(unresolved)}\n" +
                $"Summary:\n{summary.Summary}");
        }

        var historyBlock = historyLines.Count > 0 ? string.Join("\n\n", historyLines) : "_(empty)_";

        var stillUnresolved = overallSeenConcepts
            .Where(c => !overallCovered.Contains(c, StringComparer.Ordinal))
            .ToList();
        var coverageState = new StringBuilder()
            .Append("Covered overall: ").Append(PythonRepr.List(overallCovered)).Append('\n')
            .Append("Still unresolved: ").Append(PythonRepr.List(stillUnresolved))
            .ToString();

        var saveToolNote = Prompts.RenderSaveNote(maxRounds, enabled: state.CurrentRound < maxRounds);

        var userContent = Prompts.RenderRoundNReentry(
            originalQuery: query,
            savedBlock: savedBlock,
            historyBlock: historyBlock,
            coverageState: coverageState,
            currentRound: state.CurrentRound,
            maxRounds: maxRounds,
            prevRound: state.CurrentRound - 1,
            roundGoal: string.IsNullOrEmpty(roundGoal) ? "_(no explicit goal carried)_" : roundGoal,
            saveToolNote: saveToolNote);

        return
        [
            new TranscriptMessage("system", Prompts.RenderSystemPrompt(maxRounds)),
            new TranscriptMessage("user", userContent),
        ];
    }
}
