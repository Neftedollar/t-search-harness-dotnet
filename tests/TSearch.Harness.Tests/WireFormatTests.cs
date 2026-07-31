using System.Text.Json.Nodes;
using Microsoft.Extensions.AI;
using TSearch.Harness.Clients;
using TSearch.Harness.Internal;
using TSearch.Harness.Tools;

namespace TSearch.Harness.Tests;

/// <summary>
/// Pins the JSON body that actually reaches the server.
/// </summary>
/// <remarks>
/// Everything else in this suite checks objects the harness builds in memory. The model, however,
/// only ever sees what goes out over HTTP — and a chat client sits in between. The generic OpenAI
/// adapter rewrote the request in six separate ways while every other test stayed green, so these
/// assertions exist to make that class of regression impossible to miss.
/// </remarks>
public class WireFormatTests
{
    private static readonly Dictionary<string, ToolSchema> s_schemas = ToolSchemaLoader.Load(new AgentConfig());

    private static JsonObject Body(ChatOptions options, params ChatMessage[] messages)
    {
        using var client = new TSearchChatClient(new HttpClient { BaseAddress = new Uri("http://localhost/v1/") }, "m");
        return client.BuildRequestBody(messages, options);
    }

    private static ChatOptions HarnessOptions() => new()
    {
        ModelId = "t-tech/T-Search",
        Temperature = 0.7f,
        TopP = 1.0f,
        MaxOutputTokens = 16384,
        ToolMode = ChatToolMode.Auto,
        AllowMultipleToolCalls = true,
        Tools = [s_schemas["search_corpus"].Declaration],
    };

    [Fact]
    public void ToolSchemaGoesOutExactlyAsThePythonHarnessEmitsIt()
    {
        var body = Body(HarnessOptions(), new ChatMessage(ChatRole.User, "q"));

        var sent = body["tools"]!.AsArray()[0]!;
        var expected = s_schemas["search_corpus"].Full;

        // Byte-for-byte, not just structurally: key order is what a chat template renders with
        // `tojson`, and an injected `additionalProperties` is text the model was never trained on.
        Assert.Equal(PythonJson.Dumps(expected), PythonJson.Dumps(sent));
    }

    [Fact]
    public void ToolSchemaMatchesTheUpstreamFixtureOnTheWire()
    {
        var reference = JsonNode.Parse(
            File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "_schemas_reference.json")))!.AsObject();

        var body = Body(HarnessOptions(), new ChatMessage(ChatRole.User, "q"));
        var sent = body["tools"]!.AsArray()[0]!;

        // Anchored directly on the Python harness's own fixture, so this cannot pass by comparing
        // our output against our own loader.
        Assert.True(
            JsonNode.DeepEquals(reference["search_corpus"], sent),
            $"wire schema diverges from the Python reference:\nexpected: {reference["search_corpus"]!.ToJsonString()}\nactual:   {sent.ToJsonString()}");
    }

    [Fact]
    public void SamplingValuesGoOutAsNumbersWithPythonPrecision()
    {
        var options = HarnessOptions();
        options.AdditionalProperties = new AdditionalPropertiesDictionary
        {
            ["temperature"] = 0.7,
            ["top_p"] = 1.0,
        };

        var body = Body(options, new ChatMessage(ChatRole.User, "q"));

        // Not just "a temperature key exists": narrowing the config double to ChatOptions' float
        // and back would emit 0.699999988079071 here.
        Assert.Equal("0.7", body["temperature"]!.ToJsonString());
        Assert.Equal("1.0", PythonJson.Dumps(body["top_p"]));
    }

    [Fact]
    public async Task SamplingExtraFromYamlReachesTheWireAsNumbers()
    {
        var config = AgentConfig.FromYamlText(
            """
            model: t-tech/T-Search
            temperature: 0.35
            sampling_extra:
              top_k: 20
              min_p: 0.05
              repetition_penalty: 1.05
            """);

        var chat = new ScriptedChatClient([new ChatMessage(ChatRole.Assistant, "no tools")]);
        var agent = new RetrieverAgent(
            config with { MaxRounds = 1, FreeTextGuardLimit = 1 },
            chat,
            new EmptySearchClient());

        await agent.RetrieveAsync("q");

        var body = Body(chat.ObservedOptions.Single(), new ChatMessage(ChatRole.User, "q"));

        // YAML scalars are untyped; left as strings they would go out quoted and a strict server
        // would reject the request.
        Assert.Equal("20", body["top_k"]!.ToJsonString());
        Assert.Equal("0.05", body["min_p"]!.ToJsonString());
        Assert.Equal("1.05", body["repetition_penalty"]!.ToJsonString());
        Assert.Equal("0.35", body["temperature"]!.ToJsonString());
    }

    [Fact]
    public void ToolSchemaCarriesNoAdditionalPropertiesKey()
    {
        var body = Body(HarnessOptions(), new ChatMessage(ChatRole.User, "q"));

        var parameters = body["tools"]![0]!["function"]!["parameters"]!.AsObject();

        Assert.False(parameters.ContainsKey("additionalProperties"));
        Assert.Equal(["type", "properties", "required"], parameters.Select(pair => pair.Key));
    }

    [Fact]
    public void SendsMaxTokensNotMaxCompletionTokens()
    {
        var body = Body(HarnessOptions(), new ChatMessage(ChatRole.User, "q"));

        Assert.Equal(16384, (int)body["max_tokens"]!);
        Assert.False(body.ContainsKey("max_completion_tokens"));
    }

    [Fact]
    public void DoesNotSendFieldsPythonNeverSends()
    {
        var body = Body(HarnessOptions(), new ChatMessage(ChatRole.User, "q"));

        Assert.False(body.ContainsKey("parallel_tool_calls"));
        Assert.Equal(
            ["model", "messages", "tools", "tool_choice", "temperature", "top_p", "max_tokens"],
            body.Select(pair => pair.Key));
    }

    [Fact]
    public void NonStandardSamplingParametersReachTheServer()
    {
        var options = HarnessOptions();
        options.AdditionalProperties = new AdditionalPropertiesDictionary
        {
            ["top_k"] = 20,
            ["min_p"] = 0.05,
            ["repetition_penalty"] = 1.05,
        };

        var body = Body(options, new ChatMessage(ChatRole.User, "q"));

        // vLLM and SGLang read these; no ChatOptions property maps to them, which is exactly how
        // the generic adapter silently dropped them.
        Assert.Equal(20, (int)body["top_k"]!);
        Assert.Equal(0.05, (double)body["min_p"]!);
        Assert.Equal(1.05, (double)body["repetition_penalty"]!);
    }

    [Fact]
    public void AssistantTurnWithToolCallsStillCarriesContent()
    {
        var call = new FunctionCallContent("c1", "search_corpus", new Dictionary<string, object?>())
        {
            AdditionalProperties = new AdditionalPropertiesDictionary
            {
                [TSearchChatClient.RawArgumentsKey] = """{"query":"x"}""",
            },
        };

        var body = Body(HarnessOptions(), new ChatMessage(ChatRole.Assistant, [call]));

        var message = body["messages"]![0]!.AsObject();

        // Python always sends a content key; templates that read message['content'] unconditionally
        // render differently without it.
        Assert.True(message.ContainsKey("content"));
        Assert.Equal(string.Empty, (string?)message["content"]);
    }

    [Fact]
    public void ToolCallArgumentsAreEchoedBackVerbatim()
    {
        const string raw = """{"query":"кто основал","top_k":5}""";
        var call = new FunctionCallContent("c1", "search_corpus", new Dictionary<string, object?>())
        {
            AdditionalProperties = new AdditionalPropertiesDictionary { [TSearchChatClient.RawArgumentsKey] = raw },
        };

        var body = Body(HarnessOptions(), new ChatMessage(ChatRole.Assistant, [call]));

        // The model re-reads its own calls every turn after the first; reformatting them changes
        // the text it sees.
        Assert.Equal(raw, (string?)body["messages"]![0]!["tool_calls"]![0]!["function"]!["arguments"]);
    }

    [Fact]
    public void ToolMessagesUseThePythonShape()
    {
        var message = new ChatMessage(ChatRole.Tool, [new FunctionResultContent("c1", "payload\n\n[Round 1/5]")]);

        var body = Body(HarnessOptions(), message);
        var wire = body["messages"]![0]!.AsObject();

        Assert.Equal(["role", "tool_call_id", "content"], wire.Select(pair => pair.Key));
        Assert.Equal("tool", (string?)wire["role"]);
        Assert.Equal("c1", (string?)wire["tool_call_id"]);
        Assert.Equal("payload\n\n[Round 1/5]", (string?)wire["content"]);
    }

    [Fact]
    public void ResponsesCaptureReasoningAndRawArguments()
    {
        const string body = """
            {"id":"1","model":"m","choices":[{"message":{"role":"assistant","content":"text",
             "reasoning_content":"thinking",
             "tool_calls":[{"id":"c1","type":"function","function":{"name":"search_corpus","arguments":"{\"query\":\"x\"}"}}]}}],
             "usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}}
            """;

        var response = InvokeParse(body);
        var message = response.Messages[0];

        Assert.Equal("thinking", message.Contents.OfType<TextReasoningContent>().Single().Text);
        Assert.Equal("text", message.Contents.OfType<TextContent>().Single().Text);

        var call = message.Contents.OfType<FunctionCallContent>().Single();
        Assert.Equal("c1", call.CallId);
        Assert.Equal("""{"query":"x"}""", call.AdditionalProperties![TSearchChatClient.RawArgumentsKey]);
        Assert.Equal(11, response.Usage!.InputTokenCount);
        Assert.Equal(7, response.Usage.OutputTokenCount);
    }

    private static ChatResponse InvokeParse(string body)
    {
        var method = typeof(TSearchChatClient).GetMethod(
            "ParseResponse",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!;
        return (ChatResponse)method.Invoke(null, [body])!;
    }
}
