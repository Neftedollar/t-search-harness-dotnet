using System.Text.Json.Nodes;
using Microsoft.Extensions.AI;

namespace TSearch.Harness.Tests;

/// <summary>Ports <c>tests/test_round_loop.py</c> and <c>tests/test_agent.py</c>.</summary>
public class RoundLoopTests
{
    private const string Reason = "names the specific bridging entity";

    private static JsonObject SaveArgs(string chunkId) => new()
    {
        ["saved_chunks"] = new JsonArray { new JsonObject { ["chunk_id"] = chunkId, ["reason"] = Reason } },
        ["drop_from_saved"] = new JsonArray(),
        ["covered_concepts"] = new JsonArray { "a" },
        ["unresolved_concepts"] = new JsonArray { "b" },
        ["round_summary"] = new string('s', 60),
        ["next_round_goal"] = new string('g', 40),
    };

    [Fact]
    public async Task FullSessionSaveThenFinalize()
    {
        var turns = new List<ChatMessage>
        {
            // round 1, turn 1: premature save -> rejected (needs 5 searches first)
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c0", "save_and_advance", SaveArgs("doc-q1"))),

            // round 1, turn 2: five parallel searches
            ScriptedChatClient.Turn([.. Enumerable.Range(1, 5).Select(i =>
                ScriptedChatClient.Call($"c{i}", "search_corpus", new JsonObject { ["query"] = $"q{i}" }))]),

            // round 1, turn 3: save doc-q1 -> round 2
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c6", "save_and_advance", SaveArgs("doc-q1"))),

            // round 2 (last): finalize with the saved chunk
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c7", "finalize_ranking", new JsonObject
            {
                ["ranking"] = new JsonArray { new JsonObject { ["chunk_id"] = "doc-q1", ["reason"] = Reason } },
                ["covered_concepts"] = new JsonArray { "a", "b" },
                ["unresolved_concepts"] = new JsonArray(),
            })),
        };

        var agent = new RetrieverAgent(
            new AgentConfig { Model = "x", MaxRounds = 2 },
            new ScriptedChatClient(turns),
            new StubSearchClient());

        var result = await agent.RetrieveAsync("test query");

        Assert.Equal(TerminationReason.Finalized, result.TerminationReason);
        Assert.Equal(2, result.RoundsCompleted);
        Assert.Equal(1, result.ToolCallCounts.SaveRejected);
        Assert.Equal(1, result.ToolCallCounts.SaveAndAdvance);
        Assert.Equal(5, result.ToolCallCounts.Search);
        Assert.Equal(1, result.ToolCallCounts.FinalizeRanking);
        Assert.Equal(["doc-q1"], result.Documents.Select(d => d.ChunkId));
        Assert.Equal(1, result.Documents[0].Rank);
        Assert.Equal("text for q1", result.Documents[0].Text);
        Assert.Equal("q1", result.Documents[0].RetrievalQuery);

        // a round with no searches is padded with the previous round's count
        Assert.Equal([5, 5], result.SearchesPerRound);
        Assert.Equal(["a", "b"], result.FinalCoverageDeclaration.CoveredConcepts);
        Assert.Empty(result.FinalCoverageDeclaration.UnresolvedConcepts);
    }

    [Fact]
    public async Task SaveIsNotOfferedOnTheLastRound()
    {
        var chat = new ScriptedChatClient(
        [
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c1", "finalize_ranking", new JsonObject
            {
                ["ranking"] = new JsonArray(),
                ["covered_concepts"] = new JsonArray { "a" },
                ["unresolved_concepts"] = new JsonArray(),
            })),
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c2", "finalize_ranking", new JsonObject
            {
                ["ranking"] = new JsonArray(),
                ["covered_concepts"] = new JsonArray { "a" },
                ["unresolved_concepts"] = new JsonArray(),
            })),
        ]);

        var agent = new RetrieverAgent(
            new AgentConfig { Model = "x", MaxRounds = 1, MaxTurnsPerRound = 2 },
            chat,
            new EmptySearchClient());

        await agent.RetrieveAsync("q");

        // MaxRounds = 1 makes every round the last one, so only search + finalize are offered.
        Assert.All(chat.ObservedOptions, options =>
            Assert.Equal(["search_corpus", "finalize_ranking"], options.Tools!.Select(tool => tool.Name)));
    }

    [Fact]
    public async Task FreeTextTurnsForceTermination()
    {
        var chat = new ScriptedChatClient(
        [
            new ChatMessage(ChatRole.Assistant, "I think the answer is 42."),
            new ChatMessage(ChatRole.Assistant, "Still thinking out loud."),
        ]);

        var agent = new RetrieverAgent(
            new AgentConfig { Model = "x", MaxRounds = 3 },
            chat,
            new EmptySearchClient());

        var result = await agent.RetrieveAsync("q");

        Assert.Equal(TerminationReason.FreeTextLoop, result.TerminationReason);
        Assert.Empty(result.Documents);
    }

    [Fact]
    public async Task RetrieveReturnsResultOnChatClientError()
    {
        var agent = new RetrieverAgent(
            new AgentConfig { Model = "x", MaxRounds = 2 },
            new FailingChatClient(),
            new EmptySearchClient());

        var result = await agent.RetrieveAsync("q");

        Assert.Equal(TerminationReason.LlmError, result.TerminationReason);
        Assert.Empty(result.Documents);
        Assert.Equal(1, result.RoundsCompleted);
    }

    [Fact]
    public async Task FallbackRankingUsesSeenChunksWhenFinalizeNeverLands()
    {
        var chat = new ScriptedChatClient(
        [
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c1", "search_corpus", new JsonObject { ["query"] = "q1" })),
            new ChatMessage(ChatRole.Assistant, "no tool call"),
            new ChatMessage(ChatRole.Assistant, "still no tool call"),
        ]);

        var agent = new RetrieverAgent(
            new AgentConfig { Model = "x", MaxRounds = 1 },
            chat,
            new StubSearchClient());

        var result = await agent.RetrieveAsync("q");

        Assert.Equal(TerminationReason.FreeTextLoop, result.TerminationReason);
        Assert.Equal(["doc-q1"], result.Documents.Select(d => d.ChunkId));
        Assert.Equal(["doc-q1"], result.RetrievedDocIds);
    }

    [Fact]
    public async Task AgentSurfaceReturnsRankingAndResult()
    {
        var chat = new ScriptedChatClient(
        [
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c1", "search_corpus", new JsonObject { ["query"] = "q1" })),
            ScriptedChatClient.Turn(ScriptedChatClient.Call("c2", "finalize_ranking", new JsonObject
            {
                ["ranking"] = new JsonArray { new JsonObject { ["chunk_id"] = "doc-q1", ["reason"] = Reason } },
                ["covered_concepts"] = new JsonArray { "a" },
                ["unresolved_concepts"] = new JsonArray(),
            })),
        ]);

        var agent = new RetrieverAgent(new AgentConfig { Model = "x", MaxRounds = 1 }, chat, new StubSearchClient());

        var response = await agent.RunAsync("test query");

        var ranking = JsonNode.Parse(response.Text)!.AsArray();
        Assert.Single(ranking);
        Assert.Equal("doc-q1", (string?)ranking[0]!["chunk_id"]);
        Assert.Equal(1, (int)ranking[0]!["rank"]!);

        var result = Assert.IsType<RetrievalResult>(response.AdditionalProperties!["retrieval_result"]);
        Assert.Equal(TerminationReason.Finalized, result.TerminationReason);
    }
}
