using System.Globalization;

namespace TSearch.Harness;

/// <summary>Renders the bracketed status line the harness appends to every tool result.</summary>
internal static class StateLine
{
    /// <summary>
    /// Renders the status line plus any budget, degenerate-state, or locked-search advisories.
    /// </summary>
    /// <param name="budget">The round token budget.</param>
    /// <param name="state">The session state.</param>
    /// <param name="config">The agent config, for the degenerate zero-new threshold.</param>
    /// <param name="hardLocked">Whether <c>search_corpus</c> is currently locked.</param>
    /// <param name="isLastRound">Whether this is the last round.</param>
    /// <param name="maxRounds">The configured round ceiling.</param>
    public static string Render(
        ContextBudget budget,
        SessionState state,
        AgentConfig config,
        bool hardLocked,
        bool isLastRound,
        int maxRounds)
    {
        var pct = (int)(budget.CurrentTokens / (double)Math.Max(budget.MaxTokens, 1) * 100);
        static string N(int value) => value.ToString(CultureInfo.InvariantCulture);

        var line =
            $"[Round {N(state.CurrentRound)}/{N(maxRounds)} | " +
            $"Budget: {N(budget.CurrentTokens)}/{N(budget.MaxTokens)} ({N(pct)}%) | " +
            $"Saved: {N(state.PersistentSaved.Count)} chunks | " +
            $"Searches this round: {N(state.SearchesThisRound)}]";

        var notes = new List<string>();
        if (hardLocked)
        {
            notes.Add(isLastRound
                ? "[Budget at 75%+ in LAST round: search_corpus is locked. " +
                  "Call finalize_ranking (ranking + covered_concepts + " +
                  "unresolved_concepts) with your best candidates.]"
                : "[Budget at 75%+: search_corpus is locked. Call " +
                  "save_and_advance (saved_chunks + drop_from_saved + " +
                  "covered_concepts + unresolved_concepts + " +
                  "round_summary + next_round_goal) to advance to the " +
                  "next round, OR finalize_ranking if evidence is " +
                  "complete.]");
        }
        else if (pct >= 65)
        {
            notes.Add(
                "[Budget at 65%+. Prepare save_and_advance: identify " +
                "which chunks are solid evidence, which concepts are " +
                "still unresolved. search_corpus will lock at 75%.]");
        }
        else if (pct >= 50)
        {
            notes.Add(
                "[Budget at 50%+. Start tracking coverage explicitly: " +
                "are you close to having evidence for every concept? If " +
                "yes, plan save_and_advance or finalize. If no, focus " +
                "searches on uncovered concepts.]");
        }

        if (state.ConsecutiveZeroNewThisRound >= config.DegenerateZeroNewThreshold)
        {
            notes.Add(
                $"[State warning: {state.ConsecutiveZeroNewThisRound.ToString(CultureInfo.InvariantCulture)} " +
                "consecutive searches returned no new chunks this round. " +
                "Angles may be exhausted. Consider save_and_advance with " +
                "a different angle, or finalize_ranking.]");
        }

        if (state.LockedSearchTurnsStreak >= 1)
        {
            notes.Add(
                "[You just called search_corpus while locked. Further " +
                "locked-search turns will force-terminate the session. " +
                "Use save_and_advance or finalize_ranking now.]");
        }

        return notes.Count > 0 ? line + "\n" + string.Join("\n", notes) : line;
    }
}
