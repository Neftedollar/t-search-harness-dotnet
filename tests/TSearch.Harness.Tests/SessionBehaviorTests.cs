using System.Text.Json.Nodes;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Time.Testing;
using TSearch.Harness.Clients;
using TSearch.Harness.Tools;

namespace TSearch.Harness.Tests;

/// <summary>
/// Drives whole sessions to pin the control-flow decisions the harness makes: when search locks,
/// how the session terminates, and what the model is told in each case.
/// </summary>
public class SessionBehaviorTests
{
    private const string Reason = "names the specific bridging entity";

    private static JsonObject Finalize(string chunkId, string[] covered, string[] unresolved) => new()
    {
        ["ranking"] = new JsonArray { new JsonObject { ["chunk_id"] = chunkId, ["reason"] = Reason } },
        ["covered_concepts"] = new JsonArray([.. covered.Select(c => (JsonNode)JsonValue.Create(c))]),
        ["unresolved_concepts"] = new JsonArray([.. unresolved.Select(c => (JsonNode)JsonValue.Create(c))]),
    };

    private static JsonObject Save(string chunkId) => new()
    {
        ["saved_chunks"] = new JsonArray { new JsonObject { ["chunk_id"] = chunkId, ["reason"] = Reason } },
        ["drop_from_saved"] = new JsonArray(),
        ["covered_concepts"] = new JsonArray { "a" },
        ["unresolved_concepts"] = new JsonArray { "b" },
        ["round_summary"] = new string('s', 60),
        ["next_round_goal"] = new string('g', 40),
    };

    // ── hard lock ────────────────────────────────────────────────────────

    [Fact]
    public async Task SearchLocksOnceTheRoundBudgetIsSpent()
    {
        // A tiny budget puts the very first turn past 75%.
        var chat = new ScriptedChatClient(
        [
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c1", "search_corpus", new JsonObject { ["query"] = "q1" })),
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c2", "finalize_ranking", Finalize("doc-q1", ["a"], []))),
        ]);

        var agent = new RetrieverAgent(
            new AgentConfig { Model = "x", MaxRounds = 1, BudgetTokens = 100 },
            chat,
            new StubSearchClient());

        var result = await agent.RetrieveAsync("q");

        var toolMessage = result.Messages.First(m => m.Role == "tool").Content;
        Assert.Contains("search_corpus is locked for this round", toolMessage, StringComparison.Ordinal);
        Assert.Contains("[Budget at 75%+ in LAST round", toolMessage, StringComparison.Ordinal);
        Assert.Equal(0, result.ToolCallCounts.Search);
    }

    [Fact]
    public async Task ReportedUsageReplacesTheCharacterEstimateInTheStateLine()
    {
        var chat = new ScriptedChatClient(
        [
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c1", "search_corpus", new JsonObject { ["query"] = "q1" })),
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c2", "finalize_ranking", Finalize("doc-q1", ["a"], []))),
        ])
        {
            Usage = new UsageDetails { InputTokenCount = 26000, OutputTokenCount = 1000 },
        };

        var agent = new RetrieverAgent(new AgentConfig { Model = "x", MaxRounds = 1 }, chat, new StubSearchClient());

        var result = await agent.RetrieveAsync("q");

        // The character estimate opens the turn, but the endpoint's own count supersedes it before
        // the state line is rendered: 26000 + 1000 of 32768 is 82%.
        var stateLine = result.Messages.First(m => m.Role == "tool").Content.Split("\n\n")[1];
        Assert.StartsWith("[Round 1/1 | Budget: 27000/32768 (82%)", stateLine, StringComparison.Ordinal);

        // The lock flag, though, was decided from the estimate at the top of the turn, so the
        // advisory is the 65% one rather than the lock — the same one-turn lag Python has.
        Assert.Contains("[Budget at 65%+.", stateLine, StringComparison.Ordinal);
        Assert.DoesNotContain("search_corpus is locked", stateLine, StringComparison.Ordinal);
    }

    [Fact]
    public async Task RepeatedLockedSearchesForceTermination()
    {
        var chat = new ScriptedChatClient(
        [
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c1", "search_corpus", new JsonObject { ["query"] = "q1" })),
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c2", "search_corpus", new JsonObject { ["query"] = "q2" })),
        ]);

        var agent = new RetrieverAgent(
            new AgentConfig { Model = "x", MaxRounds = 1, BudgetTokens = 100 },
            chat,
            new StubSearchClient());

        var result = await agent.RetrieveAsync("q");

        Assert.Equal(TerminationReason.SearchLockLoop, result.TerminationReason);
        Assert.Equal("search_lock_loop", result.TerminationReason.ToWireString());
        Assert.Equal(1, result.RoundsCompleted);
        Assert.Contains(
            "You just called search_corpus while locked",
            result.Messages.Last(m => m.Role == "tool").Content,
            StringComparison.Ordinal);
    }

    // ── termination paths ────────────────────────────────────────────────

    [Fact]
    public async Task SaveIsRejectedOnTheLastRound()
    {
        var chat = new ScriptedChatClient(
        [
            ScriptedChatClient.Turn([.. Enumerable.Range(1, 5).Select(i =>
                ScriptedChatClient.Call($"s{i}", "search_corpus", new JsonObject { ["query"] = $"q{i}" }))]),
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c6", "save_and_advance", Save("doc-q1"))),
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c7", "finalize_ranking", Finalize("doc-q1", ["a"], []))),
        ]);

        var agent = new RetrieverAgent(new AgentConfig { Model = "x", MaxRounds = 1 }, chat, new StubSearchClient());
        var result = await agent.RetrieveAsync("q");

        // With MaxRounds = 1 every round is the last one, so save_and_advance is never offered.
        Assert.Equal(TerminationReason.Finalized, result.TerminationReason);
        Assert.Equal(1, result.RoundsCompleted);
        Assert.Equal(5, result.ToolCallCounts.Search);
        Assert.Contains(
            "Tool 'save_and_advance' is not available in this turn.",
            result.Messages[^3].Content,
            StringComparison.Ordinal);
    }

    [Fact]
    public async Task TurnCapTerminatesTheSession()
    {
        var chat = new ScriptedChatClient(
        [
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c1", "search_corpus", new JsonObject { ["query"] = "q1" })),
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c2", "search_corpus", new JsonObject { ["query"] = "q2" })),
        ]);

        var agent = new RetrieverAgent(
            new AgentConfig { Model = "x", MaxRounds = 3, MaxTurnsPerRound = 2 },
            chat,
            new StubSearchClient());

        var result = await agent.RetrieveAsync("q");

        Assert.Equal(TerminationReason.MaxRoundsReached, result.TerminationReason);
        Assert.Equal(2, chat.Calls);
    }

    [Fact]
    public async Task ApiStatusErrorsAreRetriedThenReportedAsLlmError()
    {
        var chat = new FailingChatClient(() => new ChatEndpointException(503, "upstream busy"));
        var time = new FakeTimeProvider();

        var agent = new RetrieverAgent(
            new AgentConfig { Model = "x", MaxRounds = 1, LlmMaxTries = 3 },
            chat,
            new EmptySearchClient(),
            NullLogger<RetrieverAgent>.Instance,
            time);

        var result = await DrainAsync(agent.RetrieveAsync("q"), time);

        Assert.Equal(TerminationReason.LlmError, result.TerminationReason);
        Assert.Equal(3, chat.Calls);
    }

    [Fact]
    public async Task UnexpectedErrorsEndTheSessionWithoutRetrying()
    {
        var chat = new FailingChatClient(() => new InvalidOperationException("boom"));

        var agent = new RetrieverAgent(new AgentConfig { Model = "x", MaxRounds = 2, LlmMaxTries = 5 }, chat, new EmptySearchClient());
        var result = await agent.RetrieveAsync("q");

        Assert.Equal(TerminationReason.LlmError, result.TerminationReason);
        Assert.Equal(1, chat.Calls);
    }

    [Fact]
    public async Task CallerCancellationPropagates()
    {
        using var cts = new CancellationTokenSource();
        await cts.CancelAsync();

        var agent = new RetrieverAgent(
            new AgentConfig { Model = "x", MaxRounds = 1 },
            new ScriptedChatClient([]),
            new EmptySearchClient());

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => agent.RetrieveAsync("q", cancellationToken: cts.Token));
    }

    // ── parallel calls in one turn ───────────────────────────────────────

    [Fact]
    public async Task FinalizeShortCircuitsLaterCallsInTheSameTurn()
    {
        var chat = new ScriptedChatClient(
        [
            ScriptedChatClient.Turn(ScriptedChatClient.Call("s1", "search_corpus", new JsonObject { ["query"] = "seed" })),
            ScriptedChatClient.Turn(
                ScriptedChatClient.Call("c1", "finalize_ranking", Finalize("doc-seed", ["a"], [])),
                ScriptedChatClient.Call("c2", "search_corpus", new JsonObject { ["query"] = "late" })),
        ]);

        var search = new StubSearchClient();
        var agent = new RetrieverAgent(new AgentConfig { Model = "x", MaxRounds = 1 }, chat, search);
        var result = await agent.RetrieveAsync("q");

        Assert.Equal(TerminationReason.Finalized, result.TerminationReason);
        Assert.StartsWith(
            """{"error": "session already ended by finalize_ranking earlier in this turn; this call is ignored."}""",
            result.Messages.Last(m => m.Role == "tool").Content,
            StringComparison.Ordinal);

        // The ignored call must not have reached the backend.
        Assert.Equal(["seed"], search.Queries);
    }

    [Fact]
    public async Task SaveShortCircuitsLaterCallsInTheSameTurn()
    {
        var searches = Enumerable.Range(1, 5)
            .Select(i => ScriptedChatClient.Call($"s{i}", "search_corpus", new JsonObject { ["query"] = $"q{i}" }))
            .ToArray();

        var chat = new ScriptedChatClient(
        [
            ScriptedChatClient.Turn(searches),
            ScriptedChatClient.Turn(
                ScriptedChatClient.Call("c6", "save_and_advance", Save("doc-q1")),
                ScriptedChatClient.Call("c7", "search_corpus", new JsonObject { ["query"] = "late" })),
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c8", "finalize_ranking", Finalize("doc-q1", ["a"], []))),
        ]);

        var agent = new RetrieverAgent(new AgentConfig { Model = "x", MaxRounds = 2 }, chat, new StubSearchClient());
        var result = await agent.RetrieveAsync("q");

        var round1 = result.AllRoundMessages[0];
        Assert.StartsWith(
            """{"error": "round already advanced by an earlier tool call in this turn; this call is ignored."}""",
            round1.Last(m => m.Role == "tool").Content,
            StringComparison.Ordinal);
    }

    [Fact]
    public async Task ToolNotOfferedThisTurnIsRejectedWithTheSortedAllowList()
    {
        var chat = new ScriptedChatClient(
        [
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c1", "save_and_advance", Save("x"))),
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c2", "finalize_ranking", Finalize("y", ["a"], []))),
        ]);

        var agent = new RetrieverAgent(new AgentConfig { Model = "x", MaxRounds = 1 }, chat, new EmptySearchClient());
        var result = await agent.RetrieveAsync("q");

        // On the last round save_and_advance is not offered at all, so it never reaches its gate.
        Assert.StartsWith(
            """{"error": "Tool 'save_and_advance' is not available in this turn. Allowed tools: ['finalize_ranking', 'search_corpus'].""",
            result.Messages.First(m => m.Role == "tool").Content,
            StringComparison.Ordinal);
    }

    [Fact]
    public async Task UnknownToolNameIsReportedToTheModel()
    {
        var chat = new ScriptedChatClient(
        [
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c1", "grep_corpus", new JsonObject())),
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c2", "finalize_ranking", Finalize("y", ["a"], []))),
        ]);

        var agent = new RetrieverAgent(new AgentConfig { Model = "x", MaxRounds = 1 }, chat, new EmptySearchClient());
        var result = await agent.RetrieveAsync("q");

        Assert.StartsWith(
            """{"error": "Tool 'grep_corpus' is not available in this turn.""",
            result.Messages.First(m => m.Role == "tool").Content,
            StringComparison.Ordinal);
    }

    // ── chat options ─────────────────────────────────────────────────────

    [Fact]
    public async Task ConfigFlowsIntoChatOptions()
    {
        var chat = new ScriptedChatClient([new ChatMessage(ChatRole.Assistant, "no tools")]);
        var config = new AgentConfig
        {
            Model = "my-model",
            MaxRounds = 1,
            Temperature = 0.35,
            TopP = 0.8,
            MaxTokensPerTurn = 999,
            FreeTextGuardLimit = 1,
            SamplingExtra = new Dictionary<string, object?> { ["top_k"] = 20, ["min_p"] = 0.05, ["nonsense"] = 1 },
        };

        await new RetrieverAgent(config, chat, new EmptySearchClient()).RetrieveAsync("q");

        var options = chat.ObservedOptions.Single();
        Assert.Equal("my-model", options.ModelId);
        Assert.Equal(0.35f, options.Temperature);
        Assert.Equal(0.8f, options.TopP);
        Assert.Equal(999, options.MaxOutputTokens);
        Assert.True(options.AllowMultipleToolCalls);
        Assert.Equal(20, options.TopK);
        Assert.Equal(20, options.AdditionalProperties!["top_k"]);
        Assert.Equal(0.05, options.AdditionalProperties["min_p"]);
        Assert.False(options.AdditionalProperties.ContainsKey("nonsense"));
    }

    // ── search tool ──────────────────────────────────────────────────────

    [Theory]
    [InlineData(null, 5)]
    [InlineData("3", 3)]
    [InlineData("0", 5)]
    [InlineData("-2", 5)]
    [InlineData("4.9", 5)]
    [InlineData("3.0", 5)]
    [InlineData("\"7\"", 5)]
    [InlineData("true", 5)]
    public async Task TopKFollowsPythonCoercion(string? raw, int expected)
    {
        var search = new StubSearchClient();
        var arguments = new JsonObject { ["query"] = "q" };
        if (raw is not null)
        {
            arguments["top_k"] = JsonNode.Parse(raw);
        }

        var schemas = ToolSchemaLoader.Load(new AgentConfig());
        var tool = new SearchTool(new AgentConfig(), schemas["search_corpus"], NullLogger.Instance);

        await tool.ExecuteAsync(arguments, new SessionState(), new ToolContext(false, false, search));

        Assert.Equal(expected, search.LastTopK);
    }

    [Fact]
    public async Task TopKSurvivesAChatClientThatBoxesNumbers()
    {
        // FunctionCallContent.Arguments may hold CLR integers rather than JsonElement-backed nodes.
        var search = new StubSearchClient();
        var chat = new ScriptedChatClient(
        [
            new ChatMessage(ChatRole.Assistant,
                [new FunctionCallContent("c1", "search_corpus", new Dictionary<string, object?> { ["query"] = "q1", ["top_k"] = 3 })]),
            new ChatMessage(ChatRole.Assistant, "stop"),
        ]);

        await new RetrieverAgent(
            new AgentConfig { Model = "x", MaxRounds = 1, FreeTextGuardLimit = 1 },
            chat,
            search).RetrieveAsync("q");

        Assert.Equal(3, search.LastTopK);
    }

    [Fact]
    public async Task SearchFiltersSavedAndAlreadySeenChunks()
    {
        var payload = """
            [{"docid":"saved","snippet":"a","score":0.5},
             {"docid":"seen","snippet":"b","score":0.5},
             {"docid":"fresh","snippet":"c","score":0.5},
             {"docid":"fresh","snippet":"c","score":0.5}]
            """;

        var state = new SessionState();
        state.PersistentSaved["saved"] = new SavedChunk("saved", "a", "reason", 1, 0.5);
        state.SeenThisRound.Add("seen");

        var schemas = ToolSchemaLoader.Load(new AgentConfig());
        var tool = new SearchTool(new AgentConfig(), schemas["search_corpus"], NullLogger.Instance);

        var result = await tool.ExecuteAsync(
            new JsonObject { ["query"] = "q" },
            state,
            new ToolContext(false, false, new ScriptedSearchClient(payload)));

        Assert.Equal(
            """{"results": [{"chunk_id": "fresh", "snippet": "c", "score": 0.5}], "count": 1, "new_this_turn": 1, "filtered": {"already_in_saved": 1, "already_seen_this_round": 2}}""",
            result.Payload);
    }

    [Fact]
    public async Task SearchOmitsTheFilteredBlockWhenNothingWasFiltered()
    {
        var schemas = ToolSchemaLoader.Load(new AgentConfig());
        var tool = new SearchTool(new AgentConfig(), schemas["search_corpus"], NullLogger.Instance);

        var result = await tool.ExecuteAsync(
            new JsonObject { ["query"] = "q" },
            new SessionState(),
            new ToolContext(false, false, new ScriptedSearchClient("""[{"docid":"a","snippet":"s","score":0.25}]""")));

        Assert.Equal(
            """{"results": [{"chunk_id": "a", "snippet": "s", "score": 0.25}], "count": 1, "new_this_turn": 1}""",
            result.Payload);
    }

    [Fact]
    public async Task SearchBackendFailureIsSurfacedToTheModelAfterRetries()
    {
        var time = new FakeTimeProvider();
        var search = new FailingSearchClient(() => new TaskCanceledException("timed out"));
        var schemas = ToolSchemaLoader.Load(new AgentConfig());
        var tool = new SearchTool(new AgentConfig(), schemas["search_corpus"], NullLogger.Instance, time);

        var result = await DrainAsync(
            tool.ExecuteAsync(new JsonObject { ["query"] = "q" }, new SessionState(), new ToolContext(false, false, search)).AsTask(),
            time);

        // An HttpClient timeout arrives as TaskCanceledException; it must not escape the session.
        Assert.Equal(3, search.Calls);
        Assert.Contains("Search backend unavailable after retries", result.Payload, StringComparison.Ordinal);
        Assert.Contains("TaskCanceledException", result.Payload, StringComparison.Ordinal);
    }

    [Fact]
    public async Task MalformedBackendJsonIsSurfacedToTheModel()
    {
        var schemas = ToolSchemaLoader.Load(new AgentConfig());
        var tool = new SearchTool(new AgentConfig(), schemas["search_corpus"], NullLogger.Instance);

        var result = await tool.ExecuteAsync(
            new JsonObject { ["query"] = "q" },
            new SessionState(),
            new ToolContext(false, false, new ScriptedSearchClient("not json at all")));

        Assert.Equal("""{"error": "Backend search returned invalid JSON."}""", result.Payload);
    }

    // ── final ranking ────────────────────────────────────────────────────

    [Fact]
    public void FallbackPutsSavedChunksFirstThenScoreOrderedExtras()
    {
        var state = new SessionState();
        state.ChunkSnippetCache["saved-low"] = "s1";
        state.ChunkScoreCache["saved-low"] = 0.1;
        state.PersistentSaved["saved-low"] = new SavedChunk("saved-low", "saved snippet", "r", 1, 0.1);

        foreach (var (id, score) in new[] { ("hi-a", 0.9), ("mid", 0.5), ("hi-b", 0.9) })
        {
            state.GlobalSeenChunkIds.Add(id);
            state.ChunkScoreCache[id] = score;
            state.ChunkSnippetCache[id] = $"snippet {id}";
            state.ChunkFirstQuery[id] = $"query {id}";
        }

        var documents = FinalRanking.Build([], state, 3);

        // Saved set wins regardless of score; extras follow by descending score, stable on ties.
        Assert.Equal(["saved-low", "hi-a", "hi-b"], documents.Select(d => d.ChunkId));
        Assert.Equal([1, 2, 3], documents.Select(d => d.Rank));
        Assert.Equal("saved snippet", documents[0].Text);
        Assert.Equal("snippet hi-a", documents[1].Text);
        Assert.Equal("query hi-a", documents[1].RetrievalQuery);
    }

    /// <summary>Advances a fake clock until the operation under test completes.</summary>
    private static async Task<T> DrainAsync<T>(Task<T> task, FakeTimeProvider time)
    {
        while (!task.IsCompleted)
        {
            await Task.Delay(1);
            time.Advance(TimeSpan.FromSeconds(60));
        }

        return await task;
    }

    [Fact]
    public void FinalizedRankingIsDeduplicatedAndTruncated()
    {
        var state = new SessionState();
        foreach (var id in new[] { "a", "b", "c" })
        {
            state.ChunkScoreCache[id] = 0.5;
            state.ChunkSnippetCache[id] = id;
        }

        var documents = FinalRanking.Build(
            [new RankedEntry("a", "r"), new RankedEntry("a", "r"), new RankedEntry("b", "r"), new RankedEntry("c", "r")],
            state,
            2);

        Assert.Equal(["a", "b"], documents.Select(d => d.ChunkId));
    }
}
