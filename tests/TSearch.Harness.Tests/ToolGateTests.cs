using System.Text.Json.Nodes;
using Microsoft.Extensions.Logging.Abstractions;
using TSearch.Harness.Clients;
using TSearch.Harness.Tools;

namespace TSearch.Harness.Tests;

/// <summary>
/// Ports <c>tests/test_tool_gates.py</c>. Every asserted message is the exact text the Python
/// harness returns — the model was trained against these strings.
/// </summary>
public class ToolGateTests
{
    private const string Reason = "names the specific bridging entity";

    private static readonly Dictionary<string, ToolSchema> s_schemas = ToolSchemaLoader.Load(new AgentConfig());

    private static HarnessTool Tool(string name)
    {
        var config = new AgentConfig();
        return name switch
        {
            "search_corpus" => new SearchTool(config, s_schemas[name], NullLogger.Instance),
            "save_and_advance" => new SaveAndAdvanceTool(config, s_schemas[name]),
            "finalize_ranking" => new FinalizeTool(config, s_schemas[name]),
            _ => throw new ArgumentOutOfRangeException(nameof(name)),
        };
    }

    private static ToolContext Ctx(bool hardLocked = false, bool isLastRound = false, ISearchClient? search = null) =>
        new(hardLocked, isLastRound, search);

    private static JsonObject Payload(ToolResult result) => JsonNode.Parse(result.Payload)!.AsObject();

    private static JsonObject SaveArgs() => new()
    {
        ["saved_chunks"] = new JsonArray { new JsonObject { ["chunk_id"] = "c1", ["reason"] = Reason } },
        ["drop_from_saved"] = new JsonArray(),
        ["covered_concepts"] = new JsonArray { "a" },
        ["unresolved_concepts"] = new JsonArray { "b" },
        ["round_summary"] = new string('s', 60),
        ["next_round_goal"] = new string('g', 40),
    };

    // ── search_corpus ────────────────────────────────────────────────────

    [Fact]
    public void SearchHardLockMessage()
    {
        var result = Tool("search_corpus").Gate(new JsonObject { ["query"] = "x" }, new SessionState(), Ctx(hardLocked: true));

        Assert.NotNull(result);
        Assert.True(result.LockedSearch);

        var payload = Payload(result);
        Assert.Equal(
            "Round budget at 75%+. search_corpus is locked for this round. " +
            "Required: call save_and_advance (saved_chunks, drop_from_saved, " +
            "covered_concepts, unresolved_concepts, round_summary, next_round_goal) " +
            "to advance to the next round with fresh context, OR call finalize_ranking " +
            "(ranking, covered_concepts, unresolved_concepts) if current evidence is sufficient.",
            (string?)payload["error"]);
        Assert.False((bool)payload["is_last_round"]!);
        Assert.Equal(0, (int)payload["saved_set_size"]!);
    }

    [Fact]
    public void SearchDuplicateQueryMessage()
    {
        var state = new SessionState();
        state.SearchHistory.Add("hello world");
        state.SearchHistoryRound["hello world"] = 1;

        var result = Tool("search_corpus").Gate(new JsonObject { ["query"] = "Hello   World" }, state, Ctx());

        Assert.NotNull(result);
        var payload = Payload(result);
        Assert.Equal("duplicate_query", (string?)payload["error"]);
        Assert.Equal(
            "Query 'Hello   World' was already issued in round 1. Vary terms, paraphrase, or pivot to a different angle.",
            (string?)payload["note"]);
        Assert.Equal(1, state.SearchDuplicateCount);
        Assert.Equal(1, state.ConsecutiveZeroNewThisRound);
    }

    [Fact]
    public async Task SearchEmptyQuery()
    {
        var result = await Tool("search_corpus").ExecuteAsync(new JsonObject { ["query"] = "  " }, new SessionState(), Ctx());

        Assert.Equal("""{"error": "Empty query."}""", result.Payload);
    }

    [Fact]
    public async Task SearchNonListBackendResponse()
    {
        var result = await Tool("search_corpus").ExecuteAsync(
            new JsonObject { ["query"] = "x" },
            new SessionState(),
            Ctx(search: new ObjectReturningSearchClient()));

        Assert.Equal("""{"error": "Backend search returned invalid JSON."}""", result.Payload);
    }

    // ── save_and_advance ─────────────────────────────────────────────────

    [Fact]
    public void SaveDisabledOnLastRound()
    {
        var result = Tool("save_and_advance").Gate([], new SessionState(), Ctx(isLastRound: true));

        Assert.NotNull(result);
        Assert.Equal(
            "this is the last round; save_and_advance is disabled. Call finalize_ranking.",
            (string?)Payload(result)["error"]);
    }

    [Fact]
    public async Task SaveRequiresMinSearches()
    {
        var result = await Tool("save_and_advance").ExecuteAsync(SaveArgs(), new SessionState(), Ctx());

        Assert.Equal(
            "save_and_advance requires at least 5 searches this round (you made 0).",
            (string?)Payload(result)["error"]);
    }

    [Fact]
    public async Task SaveRequiresMinSavedChunks()
    {
        var state = new SessionState { SearchesThisRound = 5 };
        var args = SaveArgs();
        args["saved_chunks"] = new JsonArray();

        var result = await Tool("save_and_advance").ExecuteAsync(args, state, Ctx());

        Assert.Equal(
            "save_and_advance requires saving at least 1 chunk. If no chunk is worth " +
            "saving after 5+ searches, call finalize_ranking with prior saved chunks, " +
            "or keep searching.",
            (string?)Payload(result)["error"]);
    }

    [Fact]
    public async Task SaveShortRoundSummary()
    {
        var state = new SessionState { SearchesThisRound = 5 };
        state.SeenThisRound.Add("c1");
        var args = SaveArgs();
        args["round_summary"] = "sss";

        var result = await Tool("save_and_advance").ExecuteAsync(args, state, Ctx());

        Assert.Equal(
            "round_summary too short (len=3, min=50). Describe what you covered, " +
            "what's remaining, new leads, and what didn't work.",
            (string?)Payload(result)["error"]);
    }

    [Fact]
    public async Task SaveShortNextRoundGoal()
    {
        var state = new SessionState { SearchesThisRound = 5 };
        state.SeenThisRound.Add("c1");
        var args = SaveArgs();
        args["next_round_goal"] = "ggg";

        var result = await Tool("save_and_advance").ExecuteAsync(args, state, Ctx());

        Assert.Equal(
            "next_round_goal too short (len=3, min=30). State the concept to pursue and specific angles to try.",
            (string?)Payload(result)["error"]);
    }

    [Fact]
    public async Task SaveShortReason()
    {
        var state = new SessionState { SearchesThisRound = 5 };
        state.SeenThisRound.Add("c1");
        var args = SaveArgs();
        args["saved_chunks"] = new JsonArray { new JsonObject { ["chunk_id"] = "c1", ["reason"] = "ab" } };

        var result = await Tool("save_and_advance").ExecuteAsync(args, state, Ctx());

        Assert.Equal(
            "reason for chunk_id 'c1' too short (len=2, min=20). Name the specific fact or entity this chunk contributes.",
            (string?)Payload(result)["error"]);
    }

    [Fact]
    public async Task SaveUnknownChunkSource()
    {
        var state = new SessionState { SearchesThisRound = 5 };

        var result = await Tool("save_and_advance").ExecuteAsync(SaveArgs(), state, Ctx());

        Assert.Equal(
            "chunk_id 'c1' is not in this round's search results or in your saved set. " +
            "You can only save chunks you actually received via search this round, or " +
            "update reasons for chunks already in your saved set.",
            (string?)Payload(result)["error"]);
    }

    [Fact]
    public async Task SaveConceptOverlap()
    {
        var state = new SessionState { SearchesThisRound = 5 };
        state.SeenThisRound.Add("c1");
        var args = SaveArgs();
        args["covered_concepts"] = new JsonArray { "a" };
        args["unresolved_concepts"] = new JsonArray { "a" };

        var result = await Tool("save_and_advance").ExecuteAsync(args, state, Ctx());

        Assert.Equal(
            "covered_concepts and unresolved_concepts overlap: ['a']. " +
            "A concept is either supported by evidence or still open — pick one.",
            (string?)Payload(result)["error"]);
    }

    [Fact]
    public async Task SaveAcceptedPayload()
    {
        var state = new SessionState { SearchesThisRound = 5 };
        state.SeenThisRound.Add("c1");

        var result = await Tool("save_and_advance").ExecuteAsync(SaveArgs(), state, Ctx());
        var payload = Payload(result);

        Assert.True(result.Accepted);
        Assert.True((bool)payload["accepted"]!);
        Assert.Equal(1, (int)payload["round_closed"]!);
        Assert.Equal(2, (int)payload["next_round"]!);
        Assert.Equal(1, (int)payload["saved_set_size_after"]!);
        Assert.Equal(1, (int)payload["newly_added"]!);
        Assert.True(state.PersistentSaved.ContainsKey("c1"));
    }

    // ── finalize_ranking ─────────────────────────────────────────────────

    private static async Task<ToolResult> FinalizeAsync(JsonObject args, SessionState? state = null, bool isLastRound = false) =>
        await Tool("finalize_ranking").ExecuteAsync(args, state ?? new SessionState(), Ctx(isLastRound: isLastRound));

    [Fact]
    public async Task FinalizeEmptyRanking()
    {
        var result = await FinalizeAsync(new JsonObject
        {
            ["ranking"] = new JsonArray(),
            ["covered_concepts"] = new JsonArray { "a" },
            ["unresolved_concepts"] = new JsonArray(),
        });

        Assert.Equal(
            "Empty ranking rejected. Submit your best candidates from your current " +
            "context (saved chunks + this round's seen).",
            (string?)Payload(result)["error"]);
    }

    [Fact]
    public async Task FinalizeMissingConceptArrays()
    {
        var state = new SessionState();
        state.SeenThisRound.Add("c1");

        var result = await FinalizeAsync(
            new JsonObject
            {
                ["ranking"] = new JsonArray { new JsonObject { ["chunk_id"] = "c1", ["reason"] = Reason } },
            },
            state);

        Assert.Equal(
            "covered_concepts and unresolved_concepts are required (arrays of strings). " +
            "Declare which atoms of your query decomposition are supported by the final " +
            "ranking and which are still open.",
            (string?)Payload(result)["error"]);
    }

    [Fact]
    public async Task FinalizeConceptOverlap()
    {
        var state = new SessionState();
        state.SeenThisRound.Add("c1");

        var result = await FinalizeAsync(
            new JsonObject
            {
                ["ranking"] = new JsonArray { new JsonObject { ["chunk_id"] = "c1", ["reason"] = Reason } },
                ["covered_concepts"] = new JsonArray { "a" },
                ["unresolved_concepts"] = new JsonArray { "a" },
            },
            state);

        Assert.Equal(
            "covered_concepts and unresolved_concepts overlap: ['a']. Pick one bucket per concept.",
            (string?)Payload(result)["error"]);
    }

    [Fact]
    public async Task FinalizeUnresolvedMajorityRejected()
    {
        var state = new SessionState();
        state.SeenThisRound.Add("c1");

        var result = await FinalizeAsync(
            new JsonObject
            {
                ["ranking"] = new JsonArray { new JsonObject { ["chunk_id"] = "c1", ["reason"] = Reason } },
                ["covered_concepts"] = new JsonArray { "a" },
                ["unresolved_concepts"] = new JsonArray { "b" },
            },
            state);

        Assert.Equal(
            "finalize_ranking rejected: 1/2 concepts still unresolved (50%). " +
            "Finalize is for when the query is actually covered. Call save_and_advance " +
            "instead to continue in a fresh round targeting the unresolved concepts.",
            (string?)Payload(result)["error"]);
    }

    [Fact]
    public async Task FinalizeUnresolvedMajorityAllowedOnLastRound()
    {
        var state = new SessionState();
        state.SeenThisRound.Add("c1");

        var result = await FinalizeAsync(
            new JsonObject
            {
                ["ranking"] = new JsonArray { new JsonObject { ["chunk_id"] = "c1", ["reason"] = Reason } },
                ["covered_concepts"] = new JsonArray { "a" },
                ["unresolved_concepts"] = new JsonArray { "b" },
            },
            state,
            isLastRound: true);

        var payload = Payload(result);
        Assert.True(result.Accepted);
        Assert.True((bool)payload["accepted"]!);
        Assert.Equal(
            "Very short ranking accepted, but multi-hop queries usually need 4-8 " +
            "evidence documents — confirm this is intentional.",
            (string?)payload["warning"]);
    }

    [Fact]
    public async Task FinalizeZeroValidEntries()
    {
        var state = new SessionState();
        state.SeenThisRound.Add("c1");

        var result = await FinalizeAsync(
            new JsonObject
            {
                ["ranking"] = new JsonArray { new JsonObject { ["chunk_id"] = "c1", ["reason"] = "ab" } },
                ["covered_concepts"] = new JsonArray { "a", "b" },
                ["unresolved_concepts"] = new JsonArray(),
            },
            state);

        Assert.Equal(
            "Your ranking contains 0 valid entries after validation. chunk_ids must " +
            "come from your saved set or from this round's search results. Reasons " +
            "must be ≥20 chars.",
            (string?)Payload(result)["error"]);
    }
}
