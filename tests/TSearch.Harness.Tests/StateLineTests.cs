namespace TSearch.Harness.Tests;

/// <summary>
/// Pins <see cref="StateLine"/>, which is appended to every tool result and is therefore text the
/// model reads on every turn. Expected strings are lifted from the Python harness's
/// <c>state_line.py</c>.
/// </summary>
public class StateLineTests
{
    private static string Render(
        int currentTokens,
        int maxTokens = 32768,
        int savedChunks = 0,
        int searchesThisRound = 0,
        int currentRound = 1,
        int maxRounds = 5,
        bool hardLocked = false,
        bool isLastRound = false,
        int consecutiveZeroNew = 0,
        int lockedStreak = 0,
        AgentConfig? config = null)
    {
        config ??= new AgentConfig();
        var state = new SessionState
        {
            CurrentRound = currentRound,
            SearchesThisRound = searchesThisRound,
            ConsecutiveZeroNewThisRound = consecutiveZeroNew,
            LockedSearchTurnsStreak = lockedStreak,
        };

        for (var i = 0; i < savedChunks; i++)
        {
            state.PersistentSaved[$"c{i}"] = new SavedChunk($"c{i}", "snippet", "reason", 1, 0.0);
        }

        var budget = new ContextBudget(maxTokens, config.HardLockRatio) { CurrentTokens = currentTokens };
        return StateLine.Render(budget, state, config, hardLocked, isLastRound, maxRounds);
    }

    [Fact]
    public void BaseLine()
    {
        Assert.Equal(
            "[Round 1/5 | Budget: 100/32768 (0%) | Saved: 0 chunks | Searches this round: 0]",
            Render(100));
    }

    [Fact]
    public void BaseLineReportsRoundSavedAndSearches()
    {
        Assert.Equal(
            "[Round 3/5 | Budget: 8192/32768 (25%) | Saved: 4 chunks | Searches this round: 7]",
            Render(8192, savedChunks: 4, searchesThisRound: 7, currentRound: 3));
    }

    [Fact]
    public void FiftyPercentTier()
    {
        var rendered = Render(16384);

        Assert.EndsWith(
            "\n[Budget at 50%+. Start tracking coverage explicitly: " +
            "are you close to having evidence for every concept? If " +
            "yes, plan save_and_advance or finalize. If no, focus " +
            "searches on uncovered concepts.]",
            rendered,
            StringComparison.Ordinal);
    }

    [Fact]
    public void SixtyFivePercentTier()
    {
        var rendered = Render(21300);

        Assert.EndsWith(
            "\n[Budget at 65%+. Prepare save_and_advance: identify " +
            "which chunks are solid evidence, which concepts are " +
            "still unresolved. search_corpus will lock at 75%.]",
            rendered,
            StringComparison.Ordinal);
    }

    [Fact]
    public void LockedNotLastRound()
    {
        var rendered = Render(24576, hardLocked: true);

        Assert.EndsWith(
            "\n[Budget at 75%+: search_corpus is locked. Call " +
            "save_and_advance (saved_chunks + drop_from_saved + " +
            "covered_concepts + unresolved_concepts + " +
            "round_summary + next_round_goal) to advance to the " +
            "next round, OR finalize_ranking if evidence is " +
            "complete.]",
            rendered,
            StringComparison.Ordinal);
    }

    [Fact]
    public void LockedOnLastRound()
    {
        var rendered = Render(24576, hardLocked: true, isLastRound: true);

        Assert.EndsWith(
            "\n[Budget at 75%+ in LAST round: search_corpus is locked. " +
            "Call finalize_ranking (ranking + covered_concepts + " +
            "unresolved_concepts) with your best candidates.]",
            rendered,
            StringComparison.Ordinal);
    }

    [Fact]
    public void DegenerateStateWarning()
    {
        var rendered = Render(100, consecutiveZeroNew: 5);

        Assert.EndsWith(
            "\n[State warning: 5 consecutive searches returned no new chunks this round. " +
            "Angles may be exhausted. Consider save_and_advance with " +
            "a different angle, or finalize_ranking.]",
            rendered,
            StringComparison.Ordinal);
    }

    [Fact]
    public void DegenerateWarningRespectsTheConfiguredThreshold()
    {
        var config = new AgentConfig { DegenerateZeroNewThreshold = 2 };

        Assert.DoesNotContain("State warning", Render(100, consecutiveZeroNew: 1, config: config), StringComparison.Ordinal);
        Assert.Contains("State warning: 2 consecutive", Render(100, consecutiveZeroNew: 2, config: config), StringComparison.Ordinal);
    }

    [Fact]
    public void LockedSearchStreakNote()
    {
        var rendered = Render(100, lockedStreak: 1);

        Assert.EndsWith(
            "\n[You just called search_corpus while locked. Further " +
            "locked-search turns will force-terminate the session. " +
            "Use save_and_advance or finalize_ranking now.]",
            rendered,
            StringComparison.Ordinal);
    }

    [Fact]
    public void NotesStackInPythonsOrder()
    {
        var rendered = Render(24576, hardLocked: true, consecutiveZeroNew: 5, lockedStreak: 1);
        var lines = rendered.Split('\n');

        // Budget tier, then degenerate state, then locked-search streak.
        Assert.StartsWith("[Round 1/5 |", lines[0], StringComparison.Ordinal);
        Assert.Contains("search_corpus is locked", lines[1], StringComparison.Ordinal);
        Assert.Contains("State warning:", lines[2], StringComparison.Ordinal);
        Assert.Contains("You just called search_corpus while locked", lines[3], StringComparison.Ordinal);
        Assert.Equal(4, lines.Length);
    }

    [Fact]
    public void PercentageTruncatesRatherThanRounds()
    {
        // Python renders int(current / max * 100); 32767/32768 must not read as 100%.
        Assert.Contains("(99%)", Render(32767), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(24575, false)]
    [InlineData(24576, true)]
    [InlineData(24577, true)]
    public void HardLockBoundaryMatchesPython(int tokens, bool locked)
    {
        // int(32768 * 0.75) == 24576, and the comparison is >=.
        var budget = new ContextBudget(32768, 0.75) { CurrentTokens = tokens };

        Assert.Equal(locked, budget.HardLocked);
    }
}
