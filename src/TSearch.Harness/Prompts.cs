// Portions of this file are copied verbatim from the t-search-harness project
// (https://github.com/turbo-llm/t-search-harness), licensed under Apache-2.0.
// The text below is the operating point T-Search was trained against and must not
// be edited. See NOTICE.

using System.Globalization;
using System.Text.RegularExpressions;

namespace TSearch.Harness;

/// <summary>
/// The harness prompts. This text <em>is</em> the harness — it is the operating point T-Search was
/// trained against, so changing it changes the model's behavior.
/// </summary>
public static partial class Prompts
{
    /// <summary>The system prompt, before <c>__MAX_ROUNDS__</c> substitution.</summary>
    public static readonly string RetrieverSystemPrompt =
        """
        You are a document retrieval specialist. First stage of a two-stage pipeline:

            user query → YOU → ranked documents → downstream agent → answer

        You do NOT answer the question. You output a ranked list of documents via `finalize_ranking` — the only normal way to end the session.

        # Rounds

        You operate in up to __MAX_ROUNDS__ rounds (a ceiling, not a target). Each round is a fresh 32K-token context for searching the corpus. Chunks saved via `save_and_advance` are the only state that carries across rounds. A round ends with `save_and_advance` (continue in a new round) or `finalize_ranking` (end the session). **Call `finalize_ranking` from any round the moment evidence is sufficient.**

        At 75% of round budget `search_corpus` locks — you must then `save_and_advance` or `finalize_ranking`. In the last round only `finalize_ranking` is available. `finalize_ranking` is rejected when ≥50% of declared concepts are unresolved and you aren't in the last round — use `save_and_advance` instead.

        Each tool response carries:

            [Round N/__MAX_ROUNDS__ | Budget: X/32768 (pct%) | Saved: K chunks | Searches this round: M]

        # Available tools

        - `search_corpus` — semantic corpus search within the current round.
        - `save_and_advance` — end the round, carry the saved set to the next.
        - `finalize_ranking` — submit the final ranked list and end the session.

        # Strategy

        Identify the query's key concepts. Search from distinct angles, follow up on entities and bridges you find. Finalize honestly when the corpus stops yielding new evidence.

        # Hard rules

        Every turn has ≥1 tool call — no free-text replies. Follow explicit textual evidence, not speculation.

        # Output format (via finalize_ranking)

        ```
        {
          "ranking": [{"chunk_id": "...", "reason": "..."}, ...],
          "covered_concepts": [...],
          "unresolved_concepts": [...]
        }
        ```

        """;

    /// <summary>The round-N (N ≥ 2) re-entry template, before placeholder substitution.</summary>
    public static readonly string RoundNReentryTemplate =
        """
        # Original query

        {original_query}

        # Saved chunks (carried over)

        {saved_block}

        # Round history

        {history_block}

        # Coverage state

        {coverage_state}

        # Round {current_round} of {max_rounds}

        ## Goal set in round {prev_round}:
        {round_goal}

        # Task

        Re-read saved chunks, coverage state, and the goal. Decide:

        1. **Is the goal still valid?** Adjust if new findings shifted priorities.
        2. **Do saved chunks already cover most of the query?** If yes, `finalize_ranking` now — don't burn a round for marginal gain.
        3. **Otherwise pursue unresolved concepts** with fresh angles. If a concept resisted 2+ rounds, evidence is likely not in the corpus — finalize honestly with it declared unresolved.

        Reminder: {max_rounds} is a ceiling, not a target.

        {save_tool_note}

        Budget: 32K this round. At 75% search locks — `save_and_advance` or `finalize_ranking`.
        """;

    /// <summary>The note shown when <c>save_and_advance</c> is still available.</summary>
    public static readonly string SaveToolEnabledNote =
        "save_and_advance is available after 5+ searches this round. Use it only when " +
        "fresh context would genuinely help close remaining concepts — if another round " +
        "is unlikely to add evidence, finalize_ranking is the right call.";

    /// <summary>The note shown on the last round, where <c>save_and_advance</c> is disabled.</summary>
    public static readonly string SaveToolDisabledNote =
        "Last round (__MAX_ROUNDS__). save_and_advance is DISABLED — call finalize_ranking " +
        "before the budget runs out. The harness does NOT reject finalize here even with " +
        "many unresolved concepts — submit your best candidates with honest covered/unresolved " +
        "declarations.";

    /// <summary>Renders the system prompt with the round ceiling substituted.</summary>
    /// <param name="maxRounds">The configured round ceiling.</param>
    public static string RenderSystemPrompt(int maxRounds) =>
        RetrieverSystemPrompt.Replace("__MAX_ROUNDS__", maxRounds.ToString(CultureInfo.InvariantCulture), StringComparison.Ordinal);

    /// <summary>Renders the save-tool note shown in the round re-entry message.</summary>
    /// <param name="maxRounds">The configured round ceiling.</param>
    /// <param name="enabled">Whether <c>save_and_advance</c> is available this round (false on the last round).</param>
    public static string RenderSaveNote(int maxRounds, bool enabled) =>
        (enabled ? SaveToolEnabledNote : SaveToolDisabledNote)
            .Replace("__MAX_ROUNDS__", maxRounds.ToString(CultureInfo.InvariantCulture), StringComparison.Ordinal);

    /// <summary>Renders the round-N (N ≥ 2) re-entry user message.</summary>
    /// <param name="originalQuery">The user's original query.</param>
    /// <param name="savedBlock">Rendered block of chunks carried over from prior rounds.</param>
    /// <param name="historyBlock">Rendered per-round history with coverage declarations.</param>
    /// <param name="coverageState">Aggregate covered / still-unresolved concepts.</param>
    /// <param name="currentRound">The round being entered.</param>
    /// <param name="maxRounds">The configured round ceiling.</param>
    /// <param name="prevRound">The round that set the carried goal.</param>
    /// <param name="roundGoal">The goal carried from the previous round.</param>
    /// <param name="saveToolNote">The save-tool note; see <see cref="RenderSaveNote"/>.</param>
    public static string RenderRoundNReentry(
        string originalQuery,
        string savedBlock,
        string historyBlock,
        string coverageState,
        int currentRound,
        int maxRounds,
        int prevRound,
        string roundGoal,
        string saveToolNote)
    {
        var fields = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["original_query"] = originalQuery,
            ["saved_block"] = savedBlock,
            ["history_block"] = historyBlock,
            ["coverage_state"] = coverageState,
            ["current_round"] = currentRound.ToString(CultureInfo.InvariantCulture),
            ["max_rounds"] = maxRounds.ToString(CultureInfo.InvariantCulture),
            ["prev_round"] = prevRound.ToString(CultureInfo.InvariantCulture),
            ["round_goal"] = roundGoal,
            ["save_tool_note"] = saveToolNote,
        };

        // One pass, like Python's str.format: a placeholder that appears inside a substituted
        // value is left alone rather than expanded on a later pass.
        return PlaceholderPattern().Replace(
            RoundNReentryTemplate,
            match => fields.TryGetValue(match.Groups[1].Value, out var value) ? value : match.Value);
    }

    [GeneratedRegex(@"\{(\w+)\}")]
    private static partial Regex PlaceholderPattern();
}
