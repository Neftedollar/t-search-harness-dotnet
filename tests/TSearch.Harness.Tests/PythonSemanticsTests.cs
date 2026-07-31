using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Extensions.Logging.Abstractions;
using TSearch.Harness.Internal;
using TSearch.Harness.Tools;

namespace TSearch.Harness.Tests;

/// <summary>
/// Pins the places where the harness has to reproduce Python's duck typing rather than .NET's.
/// </summary>
/// <remarks>
/// These look like edge cases, but a model that emits a null or an empty string where the schema
/// asks for a list gets a different answer in each language, and one of those answers is the one
/// T-Search was trained against.
/// </remarks>
public class PythonSemanticsTests
{
    private static readonly Dictionary<string, ToolSchema> s_schemas = ToolSchemaLoader.Load(new AgentConfig());

    private static SaveAndAdvanceTool Save() => new(new AgentConfig(), s_schemas["save_and_advance"]);

    private static SearchTool Search() => new(new AgentConfig(), s_schemas["search_corpus"], NullLogger.Instance);

    private static JsonObject SaveArgs() => new()
    {
        ["saved_chunks"] = new JsonArray { new JsonObject { ["chunk_id"] = "c1", ["reason"] = new string('r', 30) } },
        ["drop_from_saved"] = new JsonArray(),
        ["covered_concepts"] = new JsonArray { "a" },
        ["unresolved_concepts"] = new JsonArray { "b" },
        ["round_summary"] = new string('s', 60),
        ["next_round_goal"] = new string('g', 40),
    };

    private static SessionState ReadyState()
    {
        var state = new SessionState { SearchesThisRound = 5 };
        state.SeenThisRound.Add("c1");
        return state;
    }

    // ── `args.get(key) or []` ────────────────────────────────────────────

    [Theory]
    [InlineData("\"\"")]
    [InlineData("0")]
    [InlineData("false")]
    [InlineData("{}")]
    [InlineData("null")]
    public async Task FalsyValuesWhereAListIsExpectedAreTreatedAsEmpty(string raw)
    {
        var args = SaveArgs();
        args["drop_from_saved"] = JsonNode.Parse(raw);

        var result = await Save().ExecuteAsync(args, ReadyState(), new ToolContext(false, false, null));

        // Python's `args.get("drop_from_saved") or []` accepts every one of these and advances.
        Assert.True(result.Accepted);
    }

    [Theory]
    [InlineData("\"abc\"")]
    [InlineData("5")]
    [InlineData("""{"a": 1}""")]
    public async Task TruthyNonListsWhereAListIsExpectedAreRejected(string raw)
    {
        var args = SaveArgs();
        args["drop_from_saved"] = JsonNode.Parse(raw);

        var result = await Save().ExecuteAsync(args, ReadyState(), new ToolContext(false, false, null));

        Assert.False(result.Accepted);
        Assert.Contains(
            "drop_from_saved must be an array of chunk_ids.",
            result.Payload,
            StringComparison.Ordinal);
    }

    // ── `str(None)` is "None" ────────────────────────────────────────────

    [Fact]
    public async Task ExplicitNullQueryBecomesTheStringNone()
    {
        var state = new SessionState();
        var search = new StubSearchClient();

        await Search().ExecuteAsync(
            new JsonObject { ["query"] = null },
            state,
            new ToolContext(false, false, search));

        // Python's str(args.get("query", "")) renders None as "None" and searches for it.
        Assert.Equal(["None"], search.Queries);
        Assert.Equal(1, state.SearchesThisRound);
    }

    [Fact]
    public async Task MissingQueryIsEmptyAndNeverReachesTheBackend()
    {
        var state = new SessionState();
        var search = new StubSearchClient();

        var result = await Search().ExecuteAsync(new JsonObject(), state, new ToolContext(false, false, search));

        Assert.Equal("""{"error": "Empty query."}""", result.Payload);
        Assert.Empty(search.Queries);
        Assert.Equal(0, state.SearchesThisRound);
    }

    [Fact]
    public async Task ExplicitNullReasonIsMeasuredAsFourCharacters()
    {
        var args = SaveArgs();
        args["saved_chunks"] = new JsonArray { new JsonObject { ["chunk_id"] = "c1", ["reason"] = null } };

        var result = await Save().ExecuteAsync(args, ReadyState(), new ToolContext(false, false, null));

        // str(None) is "None", so Python reports len=4 rather than len=0.
        Assert.Contains("(len=4, min=20)", result.Payload, StringComparison.Ordinal);
    }

    [Fact]
    public void PyStrRendersPythonSpellings()
    {
        Assert.Equal("None", JsonHelpers.PyStr(null));
        Assert.Equal("True", JsonHelpers.PyStr(JsonValue.Create(true)));
        Assert.Equal("False", JsonHelpers.PyStr(JsonValue.Create(false)));
        Assert.Equal("5", JsonHelpers.PyStr(JsonNode.Parse("5")));
        Assert.Equal("0.9", JsonHelpers.PyStr(JsonNode.Parse("0.9")));
        Assert.Equal("text", JsonHelpers.PyStr(JsonValue.Create("text")));
    }

    // ── json.dumps parity ────────────────────────────────────────────────

    [Fact]
    public void SerializerMatchesCpythonAcrossAReferenceCorpus()
    {
        var path = Path.Combine(AppContext.BaseDirectory, "Fixtures", "_json_dumps_reference.json");
        var cases = JsonNode.Parse(File.ReadAllText(path))!.AsArray();

        Assert.NotEmpty(cases);
        foreach (var testCase in cases.OfType<JsonObject>())
        {
            var expected = testCase["expected"]!.GetValue<string>();

            // Round-trip through a parse so numbers arrive the way a backend response would.
            var input = JsonNode.Parse(testCase["input"]!.ToJsonString());

            Assert.Equal(expected, PythonJson.Dumps(input));
        }
    }

    [Fact]
    public void BudgetLengthCountsCodePointsNotUtf16Units()
    {
        // Python's len("😀ok") is 3; .NET's string.Length is 4.
        Assert.Equal(3, Transcript.CodePointCount("\U0001F600ok"));
        Assert.Equal(2, Transcript.CodePointCount("漢字"));
    }

    [Fact]
    public void NonFiniteScoresDoNotCrashTheRanking()
    {
        // A backend can send "Infinity" as a string; float() accepts it in Python, and the payload
        // then carries the bare literal rather than throwing.
        Assert.Equal("Infinity", PythonJson.Dumps(JsonHelpers.PyFloat(double.PositiveInfinity)));
        Assert.Equal("NaN", PythonJson.Dumps(JsonHelpers.PyFloat(double.NaN)));
    }

    [Fact]
    public void SchemaDefaultsSurviveYamlTyping()
    {
        // `default: 5` must stay a JSON number; a string would silently change top_k handling.
        var topK = s_schemas["search_corpus"].Parameters["properties"]!["top_k"]!["default"]!;

        Assert.Equal(JsonValueKind.Number, topK.GetValueKind());
        Assert.Equal("5", topK.ToJsonString());
    }
}
