using System.Text.Json.Nodes;
using TSearch.Harness.Internal;
using TSearch.Harness.Tools;

namespace TSearch.Harness.Tests;

/// <summary>
/// Ports <c>tests/test_prompts.py</c> and <c>tests/test_schemas.py</c>, asserting against the
/// reference fixtures copied verbatim from the Python harness. These are the parity anchors: the
/// prompt text and tool schemas are what T-Search was trained against.
/// </summary>
public class ParityTests
{
    private static string FixturePath(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", name);

    [Fact]
    public void SystemPromptMatchesPythonReference()
    {
        var expected = File.ReadAllText(FixturePath("_system_prompt_reference.txt"));

        Assert.Equal(expected, Prompts.RenderSystemPrompt(5));
    }

    [Fact]
    public void MaxRoundsSubstituted()
    {
        Assert.Contains("up to 7 rounds", Prompts.RenderSystemPrompt(7), StringComparison.Ordinal);
    }

    [Fact]
    public void ToolSchemasMatchPythonReference()
    {
        var reference = JsonNode.Parse(File.ReadAllText(FixturePath("_schemas_reference.json")))!.AsObject();
        var loaded = ToolSchemaLoader.Load(new AgentConfig());

        Assert.Equal(
            reference.Select(pair => pair.Key).Order(StringComparer.Ordinal),
            loaded.Keys.Order(StringComparer.Ordinal));

        foreach (var (name, expected) in reference)
        {
            Assert.True(
                JsonNode.DeepEquals(expected, loaded[name].Full),
                $"schema '{name}' diverges from the Python harness:\n" +
                $"expected: {expected!.ToJsonString()}\nactual:   {loaded[name].Full.ToJsonString()}");
        }
    }

    [Fact]
    public void ToolSchemasSubstituteConfigThresholds()
    {
        var loaded = ToolSchemaLoader.Load(new AgentConfig { MinSearchesBeforeSave = 9, MinReasonLen = 33 });
        var description = loaded["save_and_advance"].Description;

        Assert.Contains("≥9 searches in the current round", description, StringComparison.Ordinal);
        Assert.DoesNotContain("__MIN_SEARCHES_BEFORE_SAVE__", description, StringComparison.Ordinal);
        Assert.Contains(
            "≥33 chars",
            loaded["save_and_advance"].Parameters["properties"]!["saved_chunks"]!["items"]!["properties"]!["reason"]!["description"]!
                .GetValue<string>(),
            StringComparison.Ordinal);
    }

    [Fact]
    public void SchemaDeclarationCarriesParametersOnly()
    {
        var loaded = ToolSchemaLoader.Load(new AgentConfig());
        var declaration = loaded["search_corpus"].Declaration;

        Assert.Equal("search_corpus", declaration.Name);
        Assert.Equal("object", declaration.JsonSchema.GetProperty("type").GetString());
        Assert.True(declaration.JsonSchema.GetProperty("properties").TryGetProperty("query", out _));
    }

    /// <summary>
    /// The Python harness measures its context budget with <c>len(json.dumps(messages)) // 4</c>,
    /// so the serializer has to reproduce Python's spacing and escaping exactly — otherwise the
    /// point at which <c>search_corpus</c> hard-locks drifts.
    /// </summary>
    [Theory]
    [InlineData("""{"a": 1, "b": 2}""")]
    [InlineData("""{"nested": {"x": [1, 2, 3]}}""")]
    [InlineData("""{"text": "кириллица без экранирования"}""")]
    [InlineData("""{"escapes": "quote \" backslash \\ newline \n tab \t"}""")]
    [InlineData("""{"floats": [0.9, 1.0, 0.0]}""")]
    [InlineData("""{"empty": [], "null": null, "bool": true}""")]
    public void PythonJsonMatchesJsonDumps(string expected)
    {
        Assert.Equal(expected, PythonJson.Dumps(JsonNode.Parse(expected)));
    }

    /// <summary>
    /// End-to-end check of the budget estimator against a transcript serialized by CPython:
    /// <c>len(json.dumps(messages, ensure_ascii=False)) == 607</c>, so the estimate is 151.
    /// </summary>
    [Fact]
    public void BudgetEstimateMatchesPythonForARealisticTranscript()
    {
        List<TranscriptMessage> messages =
        [
            new("system", "You are a document retrieval specialist.\nБюджет: 32K"),
            new("user", "Query: кто основал компанию?"),
            new(
                "assistant",
                "<think>\nplan\n</think>",
                [new TranscriptToolCall("c1", "function", "search_corpus", """{"query": "founder", "top_k": 5}""")]),
            new(
                "tool",
                """{"results": [{"chunk_id": "d1", "snippet": "текст", "score": 0.9}], "count": 1, "new_this_turn": 1}""" +
                "\n\n[Round 1/5 | Budget: 100/32768 (0%) | Saved: 0 chunks | Searches this round: 1]",
                ToolCallId: "c1"),
        ];

        var wire = new JsonArray();
        foreach (var message in messages)
        {
            wire.Add(Transcript.ToWireJson(message));
        }

        Assert.Equal(607, PythonJson.Dumps(wire).Length);
        Assert.Equal(151, Transcript.EstimateTokens(messages));
    }

    [Fact]
    public void PythonReprRendersListsLikePython()
    {
        Assert.Equal("[]", PythonRepr.List([]));
        Assert.Equal("['a', 'b']", PythonRepr.List(["a", "b"]));
        Assert.Equal("[\"it's\"]", PythonRepr.List(["it's"]));
    }
}
