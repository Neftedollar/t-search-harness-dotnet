using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Extensions.AI;
using TSearch.Harness.Clients;

namespace TSearch.Harness.Internal;

/// <summary>Converts between the harness transcript and the chat-client message model.</summary>
internal static class Transcript
{
    /// <summary>
    /// Renders one transcript message as the OpenAI chat dict the Python harness keeps, with the
    /// same keys in the same order.
    /// </summary>
    public static JsonObject ToWireJson(TranscriptMessage message)
    {
        var result = new JsonObject { ["role"] = message.Role };

        if (message.Role == "tool")
        {
            result["tool_call_id"] = message.ToolCallId;
            result["content"] = message.Content;
            return result;
        }

        result["content"] = message.Content;

        if (message.ToolCalls is { Count: > 0 })
        {
            var calls = new JsonArray();
            foreach (var call in message.ToolCalls)
            {
                calls.Add((JsonNode)new JsonObject
                {
                    ["id"] = call.Id,
                    ["type"] = call.Type,
                    ["function"] = new JsonObject
                    {
                        ["name"] = call.FunctionName,
                        ["arguments"] = call.FunctionArguments,
                    },
                });
            }

            result["tool_calls"] = calls;
        }

        return result;
    }

    /// <summary>
    /// Approximates the token count of a transcript by characters / 4 — the pre-call budget
    /// estimate, replaced by the endpoint's reported usage once a turn completes.
    /// </summary>
    public static int EstimateTokens(IReadOnlyList<TranscriptMessage> messages)
    {
        var array = new JsonArray();
        foreach (var message in messages)
        {
            array.Add((JsonNode)ToWireJson(message));
        }

        return CodePointCount(PythonJson.Dumps(array)) / 4;
    }

    /// <summary>
    /// Counts Unicode code points, which is what Python's <c>len()</c> returns for a string.
    /// .NET's <see cref="string.Length"/> counts UTF-16 units, so a snippet containing emoji or
    /// any other non-BMP character would otherwise inflate the estimate and move the hard lock.
    /// </summary>
    internal static int CodePointCount(string text)
    {
        var count = 0;
        for (var i = 0; i < text.Length; i++)
        {
            if (char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]))
            {
                i++;
            }

            count++;
        }

        return count;
    }

    /// <summary>Converts the transcript into the chat-client message model.</summary>
    public static List<ChatMessage> ToChatMessages(IReadOnlyList<TranscriptMessage> messages)
    {
        var result = new List<ChatMessage>(messages.Count);
        foreach (var message in messages)
        {
            switch (message.Role)
            {
                case "system":
                    result.Add(new ChatMessage(ChatRole.System, message.Content));
                    break;

                case "user":
                    result.Add(new ChatMessage(ChatRole.User, message.Content));
                    break;

                case "tool":
                    result.Add(new ChatMessage(ChatRole.Tool, [new FunctionResultContent(message.ToolCallId!, message.Content)]));
                    break;

                case "assistant":
                    var contents = new List<AIContent>();
                    if (!string.IsNullOrEmpty(message.Content))
                    {
                        contents.Add(new TextContent(message.Content));
                    }

                    foreach (var call in message.ToolCalls ?? [])
                    {
                        contents.Add(new FunctionCallContent(call.Id, call.FunctionName, ParseArguments(call.FunctionArguments))
                        {
                            // Carry the model's own argument text so a parity-faithful client can
                            // echo it back verbatim instead of reformatting it.
                            AdditionalProperties = new AdditionalPropertiesDictionary
                            {
                                [TSearchChatClient.RawArgumentsKey] = call.FunctionArguments,
                            },
                        });
                    }

                    result.Add(new ChatMessage(ChatRole.Assistant, contents));
                    break;

                default:
                    throw new NotSupportedException($"unknown transcript role '{message.Role}'");
            }
        }

        return result;
    }

    /// <summary>Reads a tool call's arguments as a JSON object, falling back to empty like the harness does.</summary>
    public static JsonObject ArgumentsToJson(IDictionary<string, object?>? arguments)
    {
        if (arguments is null)
        {
            return [];
        }

        var result = new JsonObject();
        foreach (var (key, value) in arguments)
        {
            result[key] = value switch
            {
                null => null,
                JsonElement element => JsonNode.Parse(element.GetRawText()),
                JsonNode node => node.DeepClone(),
                string text => JsonValue.Create(text),
                bool flag => JsonValue.Create(flag),
                int i => JsonValue.Create(i),
                long l => JsonValue.Create(l),
                double d => JsonValue.Create(d),
                _ => JsonValue.Create(value.ToString()),
            };
        }

        return result;
    }

    private static Dictionary<string, object?> ParseArguments(string arguments)
    {
        var result = new Dictionary<string, object?>(StringComparer.Ordinal);
        if (string.IsNullOrWhiteSpace(arguments))
        {
            return result;
        }

        try
        {
            // JsonNode rather than JsonSerializer: reflection-based deserialization is disabled
            // under trimming, and this runs on every turn.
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
            // Malformed arguments surface to the model as an empty argument set, as in Python.
        }

        return result;
    }
}
