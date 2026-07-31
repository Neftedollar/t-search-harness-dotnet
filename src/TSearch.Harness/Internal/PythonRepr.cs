using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace TSearch.Harness.Internal;

/// <summary>
/// Renders values the way Python's <c>repr()</c> would.
/// </summary>
/// <remarks>
/// Several harness strings interpolate a list straight into model-visible text — the coverage
/// state block, the concept-overlap rejections — so the list has to read as <c>['a', 'b']</c>
/// and not as .NET's default formatting.
/// </remarks>
internal static class PythonRepr
{
    /// <summary>Renders a string list as Python would, e.g. <c>['a', 'b']</c>.</summary>
    public static string List(IEnumerable<string> items)
    {
        var builder = new StringBuilder("[");
        var first = true;
        foreach (var item in items)
        {
            if (!first)
            {
                builder.Append(", ");
            }

            first = false;
            builder.Append(String(item));
        }

        return builder.Append(']').ToString();
    }

    /// <summary>
    /// Renders a JSON node the way Python's <c>repr()</c> would, so a container reads
    /// <c>[1, 2]</c> / <c>{'k': 1}</c> rather than in JSON spelling.
    /// </summary>
    public static string Node(JsonNode? node)
    {
        switch (node)
        {
            case null:
                return "None";

            case JsonArray array:
                return "[" + string.Join(", ", array.Select(Node)) + "]";

            case JsonObject obj:
                return "{" + string.Join(", ", obj.Select(pair => $"{String(pair.Key)}: {Node(pair.Value)}")) + "}";

            case JsonValue value when value.GetValueKind() == JsonValueKind.String:
                return String(value.GetValue<string>());

            default:
                return JsonHelpers.PyStr(node);
        }
    }

    /// <summary>Renders a single string as Python's <c>repr()</c> would.</summary>
    public static string String(string value)
    {
        // Python prefers single quotes, switching to double only when the value contains a
        // single quote but no double quote.
        var quote = value.Contains('\'') && !value.Contains('"') ? '"' : '\'';

        var builder = new StringBuilder();
        builder.Append(quote);
        foreach (var c in value)
        {
            switch (c)
            {
                case '\\':
                    builder.Append("\\\\");
                    break;
                case '\n':
                    builder.Append("\\n");
                    break;
                case '\r':
                    builder.Append("\\r");
                    break;
                case '\t':
                    builder.Append("\\t");
                    break;
                default:
                    if (c == quote)
                    {
                        builder.Append('\\').Append(c);
                    }
                    else
                    {
                        builder.Append(c);
                    }

                    break;
            }
        }

        return builder.Append(quote).ToString();
    }
}
