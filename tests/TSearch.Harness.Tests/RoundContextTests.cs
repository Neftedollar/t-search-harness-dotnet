namespace TSearch.Harness.Tests;

/// <summary>
/// Pins the round-N re-entry message — the largest piece of model-visible text after the system
/// prompt, and the only one with real logic behind it.
/// </summary>
/// <remarks>
/// The fixtures were produced by running the Python harness's own <c>build_round_n_messages</c>,
/// so these are true parity assertions rather than a snapshot of our own output.
/// </remarks>
public class RoundContextTests
{
    private static string FixturePath(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", name);

    [Fact]
    public void RoundNReentryMatchesPythonReference()
    {
        var state = new SessionState { CurrentRound = 2 };
        state.PersistentSaved["d1"] = new SavedChunk(
            "d1", "Первый сниппет\nвторая строка", "упоминает основателя компании", 1, 0.9);
        state.PersistentSaved["d2"] = new SavedChunk(
            "d2", "Second snippet", "bridges the founding date to the city", 1, 0.5);
        state.RoundSummaries.Add(new RoundSummary(
            Round: 1,
            Goal: "initial decomposition of the query",
            Summary: new string('s', 60),
            CoveredConcepts: ["основатель", "город"],
            UnresolvedConcepts: ["дата"],
            NextRoundGoal: new string('g', 40)));

        var messages = ContextBuilder.BuildRoundNMessages("кто основал компанию?", state, new string('g', 40), 5);

        Assert.Equal(2, messages.Count);
        Assert.Equal("system", messages[0].Role);
        Assert.Equal(Prompts.RenderSystemPrompt(5), messages[0].Content);
        Assert.Equal("user", messages[1].Role);
        Assert.Equal(File.ReadAllText(FixturePath("round_n_reference.txt")), messages[1].Content);
    }

    [Fact]
    public void LastRoundReentryMatchesPythonReferenceAndDisablesSave()
    {
        var state = new SessionState { CurrentRound = 3 };

        var messages = ContextBuilder.BuildRoundNMessages("q", state, string.Empty, 3);

        var expected = File.ReadAllText(FixturePath("round_n_last_reference.txt"));
        Assert.Equal(expected, messages[1].Content);

        // The DISABLED note and the empty-state placeholders only render on this path.
        Assert.Contains("save_and_advance is DISABLED", messages[1].Content, StringComparison.Ordinal);
        Assert.Contains("_(no saved chunks yet)_", messages[1].Content, StringComparison.Ordinal);
        Assert.Contains("_(empty)_", messages[1].Content, StringComparison.Ordinal);
        Assert.Contains("_(no explicit goal carried)_", messages[1].Content, StringComparison.Ordinal);
    }

    [Fact]
    public void CoverageStateAggregatesAcrossRoundsInFirstSeenOrder()
    {
        var state = new SessionState { CurrentRound = 3 };
        state.RoundSummaries.Add(new RoundSummary(1, "g0", "s1", ["a"], ["b", "c"], "g1"));
        state.RoundSummaries.Add(new RoundSummary(2, "g1", "s2", ["b"], ["c"], "g2"));

        var content = ContextBuilder.BuildRoundNMessages("q", state, "g2", 5)[1].Content;

        // Covered accumulates in first-seen order; "still unresolved" is everything seen minus
        // everything ever covered.
        Assert.Contains("Covered overall: ['a', 'b']\nStill unresolved: ['c']", content, StringComparison.Ordinal);
    }

    [Fact]
    public void SaveNoteIsEnabledBeforeTheLastRound()
    {
        var state = new SessionState { CurrentRound = 2 };

        var content = ContextBuilder.BuildRoundNMessages("q", state, "goal", 5)[1].Content;

        Assert.Contains("save_and_advance is available after 5+ searches", content, StringComparison.Ordinal);
        Assert.DoesNotContain("DISABLED", content, StringComparison.Ordinal);
    }

    [Fact]
    public void SystemPromptCarriesNoUnsubstitutedTokens()
    {
        Assert.DoesNotContain("__MAX_ROUNDS__", Prompts.RenderSystemPrompt(7), StringComparison.Ordinal);
        Assert.DoesNotContain("__MAX_ROUNDS__", Prompts.RenderSaveNote(7, enabled: false), StringComparison.Ordinal);
    }

    [Fact]
    public void InitialMessagesAreSystemPlusQuery()
    {
        var messages = ContextBuilder.BuildInitialMessages("кто основал?", 5);

        Assert.Equal(2, messages.Count);
        Assert.Equal(Prompts.RenderSystemPrompt(5), messages[0].Content);
        Assert.Equal("Query: кто основал?", messages[1].Content);
    }
}
