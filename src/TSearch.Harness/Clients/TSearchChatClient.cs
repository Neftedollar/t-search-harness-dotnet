using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Extensions.AI;
using TSearch.Harness.Internal;
using TSearch.Harness.Tools;

namespace TSearch.Harness.Clients;

/// <summary>
/// Thrown when the chat endpoint answers with a non-success status.
/// </summary>
/// <remarks>
/// The harness treats every one of these as retryable, matching the Python harness, which retries
/// on <c>openai.APIError</c> — the base of every status error.
/// </remarks>
public sealed class ChatEndpointException : Exception
{
    internal ChatEndpointException(int statusCode, string body)
        : base($"chat endpoint returned HTTP {statusCode}: {Truncate(body)}")
    {
        StatusCode = statusCode;
        Body = body;
    }

    /// <summary>The HTTP status code the endpoint returned.</summary>
    public int StatusCode { get; }

    /// <summary>The response body, for diagnostics.</summary>
    public string Body { get; }

    private static string Truncate(string body) => body.Length <= 500 ? body : body[..500] + "…";
}

/// <summary>
/// An OpenAI-compatible chat client that puts the request on the wire exactly as the Python
/// harness does.
/// </summary>
/// <remarks>
/// <para>
/// This exists because the generic OpenAI adapter reshapes the request on its way out: it rewrites
/// tool schemas (injecting <c>additionalProperties</c> and reordering keys), sends
/// <c>max_completion_tokens</c> instead of <c>max_tokens</c>, drops non-standard sampling
/// parameters that have no <see cref="ChatOptions"/> equivalent, adds <c>parallel_tool_calls</c>,
/// re-indents the model's own tool-call arguments when echoing them back, and omits
/// <c>content</c> on assistant turns that carry tool calls. Each of those changes what the model
/// reads, and T-Search was trained against the Python spelling.
/// </para>
/// <para>
/// Any <see cref="IChatClient"/> works with <see cref="RetrieverAgent"/>, but only this one is
/// byte-faithful to the trained operating point.
/// </para>
/// </remarks>
public sealed class TSearchChatClient : IChatClient
{
    private static readonly string[] s_topLevelSamplingKeys =
        ["temperature", "top_p", "presence_penalty", "frequency_penalty"];

    private static readonly string[] s_extraBodySamplingKeys =
        ["top_k", "min_p", "repetition_penalty"];

    /// <summary>Key under which a tool call's verbatim argument text is carried.</summary>
    internal const string RawArgumentsKey = "__tsearch_raw_arguments";

    private readonly HttpClient _http;
    private readonly bool _ownsClient;
    private readonly string _model;

    /// <summary>Creates a client over its own <see cref="HttpClient"/>.</summary>
    /// <param name="endpoint">The base URL, e.g. <c>http://localhost:8000/v1</c>.</param>
    /// <param name="model">The served model name; must match the server's <c>--served-model-name</c>.</param>
    /// <param name="apiKey">Ignored by self-hosted servers; pass a real key for secured endpoints.</param>
    /// <param name="timeout">Request timeout; defaults to 600 seconds.</param>
    public TSearchChatClient(string endpoint, string model, string apiKey = "EMPTY", TimeSpan? timeout = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(endpoint);
        ArgumentException.ThrowIfNullOrWhiteSpace(model);

        _model = model;
        _http = new HttpClient
        {
            BaseAddress = new Uri(endpoint.TrimEnd('/') + "/"),
            Timeout = timeout ?? TimeSpan.FromSeconds(600),
        };
        _http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
        _ownsClient = true;
    }

    /// <summary>Creates a client over a caller-owned <see cref="HttpClient"/>, e.g. from IHttpClientFactory.</summary>
    /// <param name="http">The HTTP client; its <see cref="HttpClient.BaseAddress"/> must point at the API root.</param>
    /// <param name="model">The served model name.</param>
    public TSearchChatClient(HttpClient http, string model)
    {
        ArgumentNullException.ThrowIfNull(http);
        ArgumentException.ThrowIfNullOrWhiteSpace(model);

        _http = http;
        _model = model;
        _ownsClient = false;
    }

    /// <inheritdoc />
    public async Task<ChatResponse> GetResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(messages);

        var body = BuildRequestBody(messages, options);

        using var content = new StringContent(PythonJson.Dumps(body), Encoding.UTF8, "application/json");
        using var response = await _http.PostAsync("chat/completions", content, cancellationToken)
            .ConfigureAwait(false);

        var text = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        if (!response.IsSuccessStatusCode)
        {
            throw new ChatEndpointException((int)response.StatusCode, text);
        }

        return ParseResponse(text);
    }

    /// <inheritdoc />
    public IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default) =>
        throw new NotSupportedException(
            "The harness never streams: a round's decision is only meaningful once the turn completes.");

    /// <inheritdoc />
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        return serviceKey is null && serviceType.IsInstanceOfType(this) ? this : null;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_ownsClient)
        {
            _http.Dispose();
        }
    }

    /// <summary>
    /// Builds the request body with the same keys, in the same order, as the Python harness's
    /// chat-completions call.
    /// </summary>
    internal JsonObject BuildRequestBody(IEnumerable<ChatMessage> messages, ChatOptions? options)
    {
        var body = new JsonObject
        {
            ["model"] = options?.ModelId ?? _model,
            ["messages"] = BuildMessages(messages),
        };

        if (options?.Tools is { Count: > 0 } tools)
        {
            var toolArray = new JsonArray();
            foreach (var tool in tools)
            {
                toolArray.Add(BuildToolSchema(tool));
            }

            body["tools"] = toolArray;
            body["tool_choice"] = "auto";
        }

        if (options?.Temperature is { } temperature)
        {
            body["temperature"] = JsonHelpers.PyFloat(temperature);
        }

        if (options?.TopP is { } topP)
        {
            body["top_p"] = JsonHelpers.PyFloat(topP);
        }

        if (options?.MaxOutputTokens is { } maxTokens)
        {
            // Python sends max_tokens; the newer max_completion_tokens spelling is not what
            // T-Search's serving stack was exercised with.
            body["max_tokens"] = maxTokens;
        }

        if (options?.PresencePenalty is { } presencePenalty)
        {
            body["presence_penalty"] = JsonHelpers.PyFloat(presencePenalty);
        }

        if (options?.FrequencyPenalty is { } frequencyPenalty)
        {
            body["frequency_penalty"] = JsonHelpers.PyFloat(frequencyPenalty);
        }

        if (options?.TopK is { } topK)
        {
            body["top_k"] = topK;
        }

        // Python merges sampling_extra last: recognized top-level keys overwrite what is already
        // there, and the rest ride in extra_body, which the OpenAI client splices into this same
        // JSON object. Parameters like top_k and min_p exist only on this path — no ChatOptions
        // property maps to them, which is how the generic adapter loses them.
        if (options?.AdditionalProperties is { } extra)
        {
            foreach (var (key, value) in extra)
            {
                if (value is not null &&
                    (s_topLevelSamplingKeys.Contains(key, StringComparer.Ordinal) ||
                     s_extraBodySamplingKeys.Contains(key, StringComparer.Ordinal)))
                {
                    body[key] = ToJsonValue(value);
                }
            }
        }

        return body;
    }

    private static JsonArray BuildMessages(IEnumerable<ChatMessage> messages)
    {
        var array = new JsonArray();
        foreach (var message in messages)
        {
            array.Add((JsonNode)BuildMessage(message));
        }

        return array;
    }

    private static JsonObject BuildMessage(ChatMessage message)
    {
        if (message.Role == ChatRole.Tool)
        {
            var result = message.Contents.OfType<FunctionResultContent>().FirstOrDefault();
            return new JsonObject
            {
                ["role"] = "tool",
                ["tool_call_id"] = result?.CallId ?? string.Empty,
                ["content"] = result?.Result as string ?? result?.Result?.ToString() ?? string.Empty,
            };
        }

        var role = message.Role == ChatRole.System ? "system"
            : message.Role == ChatRole.User ? "user"
            : "assistant";

        var text = new StringBuilder();
        foreach (var item in message.Contents.OfType<TextContent>())
        {
            text.Append(item.Text);
        }

        // Python always sends a content key, empty string included; chat templates that read
        // message['content'] unconditionally depend on it.
        var wire = new JsonObject
        {
            ["role"] = role,
            ["content"] = text.ToString(),
        };

        var calls = message.Contents.OfType<FunctionCallContent>().ToList();
        if (calls.Count > 0)
        {
            var toolCalls = new JsonArray();
            foreach (var call in calls)
            {
                toolCalls.Add((JsonNode)new JsonObject
                {
                    ["id"] = call.CallId,
                    ["type"] = "function",
                    ["function"] = new JsonObject
                    {
                        ["name"] = call.Name,
                        ["arguments"] = RawArguments(call),
                    },
                });
            }

            wire["tool_calls"] = toolCalls;
        }

        return wire;
    }

    /// <summary>
    /// Returns the model's own argument text when we still have it, so a tool call is echoed back
    /// byte-for-byte rather than reformatted.
    /// </summary>
    private static string RawArguments(FunctionCallContent call)
    {
        if (call.AdditionalProperties?.TryGetValue(RawArgumentsKey, out var raw) == true && raw is string text)
        {
            return text;
        }

        return PythonJson.Dumps(Transcript.ArgumentsToJson(call.Arguments));
    }

    private static JsonNode BuildToolSchema(AITool tool)
    {
        // Harness tools carry the schema exactly as the Python harness emits it; pass it through
        // untouched rather than letting anything re-derive it.
        if (tool is HarnessToolDeclaration harnessTool)
        {
            return harnessTool.FullSchema.DeepClone();
        }

        if (tool is AIFunctionDeclaration function)
        {
            return new JsonObject
            {
                ["type"] = "function",
                ["function"] = new JsonObject
                {
                    ["name"] = function.Name,
                    ["description"] = function.Description,
                    ["parameters"] = JsonNode.Parse(function.JsonSchema.GetRawText()),
                },
            };
        }

        throw new NotSupportedException($"tool '{tool.Name}' is not a function declaration");
    }

    private static JsonNode? ToJsonValue(object value) => value switch
    {
        JsonNode node => node.DeepClone(),
        string text => JsonValue.Create(text),
        bool flag => JsonValue.Create(flag),
        int i => JsonValue.Create(i),
        long l => JsonValue.Create(l),
        float f => JsonHelpers.PyFloat(f),
        double d => JsonHelpers.PyFloat(d),
        decimal m => JsonHelpers.PyFloat((double)m),
        _ => JsonValue.Create(value.ToString()),
    };

    private static ChatResponse ParseResponse(string body)
    {
        var root = JsonNode.Parse(body) as JsonObject
            ?? throw new ChatEndpointException(200, "chat endpoint returned a non-object response");

        var message = root["choices"]?[0]?["message"] as JsonObject;
        var contents = new List<AIContent>();

        var reasoning = (message?["reasoning_content"] ?? message?["reasoning"]) as JsonValue;
        if (reasoning is not null && reasoning.TryGetValue<string>(out var reasoningText) && reasoningText.Length > 0)
        {
            contents.Add(new TextReasoningContent(reasoningText));
        }

        if (message?["content"] is JsonValue content && content.TryGetValue<string>(out var contentText) &&
            contentText.Length > 0)
        {
            contents.Add(new TextContent(contentText));
        }

        if (message?["tool_calls"] is JsonArray toolCalls)
        {
            foreach (var call in toolCalls.OfType<JsonObject>())
            {
                var function = call["function"] as JsonObject;
                var arguments = function?["arguments"]?.GetValue<string>() ?? "{}";

                var parsed = new FunctionCallContent(
                    call["id"]?.GetValue<string>() ?? string.Empty,
                    function?["name"]?.GetValue<string>() ?? string.Empty,
                    ParseArguments(arguments))
                {
                    AdditionalProperties = new AdditionalPropertiesDictionary { [RawArgumentsKey] = arguments },
                };

                contents.Add(parsed);
            }
        }

        var response = new ChatResponse(new ChatMessage(ChatRole.Assistant, contents))
        {
            ResponseId = root["id"]?.GetValue<string>(),
            ModelId = root["model"]?.GetValue<string>(),
        };

        if (root["usage"] is JsonObject usage)
        {
            response.Usage = new UsageDetails
            {
                InputTokenCount = usage["prompt_tokens"]?.GetValue<long>(),
                OutputTokenCount = usage["completion_tokens"]?.GetValue<long>(),
                TotalTokenCount = usage["total_tokens"]?.GetValue<long>(),
            };
        }

        return response;
    }

    private static Dictionary<string, object?> ParseArguments(string arguments)
    {
        var result = new Dictionary<string, object?>(StringComparer.Ordinal);
        try
        {
            if (JsonNode.Parse(arguments) is JsonObject parsed)
            {
                foreach (var (key, value) in parsed)
                {
                    result[key] = value?.DeepClone();
                }
            }
        }
        catch (JsonException)
        {
            // The harness surfaces malformed arguments to the model as an empty argument set,
            // matching Python's json.loads fallback.
        }

        return result;
    }
}
