using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace TSearch.Harness.Internal;

/// <summary>
/// Coercions matching the ones the Python harness gets for free from <c>str()</c>, <c>float()</c>
/// and duck-typed argument handling.
/// </summary>
internal static class JsonHelpers
{
    /// <summary>Renders a node the way Python's <c>str()</c> would.</summary>
    public static string PyStr(JsonNode? node)
    {
        if (node is null)
        {
            return "None";
        }

        if (node is JsonValue value)
        {
            if (value.TryGetValue<string>(out var text))
            {
                return text;
            }

            if (value.TryGetValue<bool>(out var flag))
            {
                return flag ? "True" : "False";
            }

            if (value.TryGetValue<JsonElement>(out var element) && element.ValueKind == JsonValueKind.Number)
            {
                var raw = element.GetRawText();
                // Python renders an integral JSON number as an int and a fractional one as a float.
                return raw.Contains('.') || raw.Contains('e') || raw.Contains('E')
                    ? PyFloatText(element.GetDouble())
                    : raw;
            }

            if (value.TryGetValue<double>(out var number))
            {
                return PyFloatText(number);
            }
        }

        // Containers fall back to Python's repr spelling, not JSON's.
        return PythonRepr.Node(node);
    }

    /// <summary>
    /// Formats a double the way Python's <c>str()</c> would. This differs from
    /// <c>json.dumps</c> only for the non-finite values, which <c>str()</c> spells in lower case.
    /// </summary>
    private static string PyFloatText(double value) => value switch
    {
        double.PositiveInfinity => "inf",
        double.NegativeInfinity => "-inf",
        _ when double.IsNaN(value) => "nan",
        _ => PythonJson.Repr(value),
    };

    /// <summary>Reads a node as a double, the way Python's <c>float()</c> would, or fails.</summary>
    public static bool TryToDouble(JsonNode? node, out double result)
    {
        result = 0.0;
        if (node is not JsonValue value)
        {
            return false;
        }

        if (value.TryGetValue<double>(out var number))
        {
            result = number;
            return true;
        }

        // Python's float() also accepts a numeric string.
        return value.TryGetValue<string>(out var text) &&
               double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out result);
    }

    /// <summary>Reads a string-valued property, defaulting when absent or not a string.</summary>
    public static string GetString(JsonObject args, string key, string fallback = "") =>
        args.TryGetPropertyValue(key, out var node) && node is JsonValue value && value.TryGetValue<string>(out var text)
            ? text
            : fallback;

    /// <summary>
    /// Reads a property the way <c>str(args.get(key, fallback))</c> would: an absent key yields
    /// <paramref name="fallback"/>, while an explicit JSON null yields the string <c>"None"</c>.
    /// </summary>
    public static string PyGet(JsonObject args, string key, string fallback = "") =>
        args.TryGetPropertyValue(key, out var node) ? PyStr(node) : fallback;

    /// <summary>
    /// Reads a property the way <c>args.get(key) or []</c> would.
    /// </summary>
    /// <remarks>
    /// Python's <c>or []</c> swallows every falsy value, so an absent key, a null, an empty string,
    /// a zero, a <c>false</c>, and an empty container all become an empty list. Only a truthy
    /// non-list is a type error.
    /// </remarks>
    /// <returns>False when the value is a truthy non-list, i.e. a genuine type error.</returns>
    public static bool TryGetPyList(JsonObject args, string key, out JsonArray list)
    {
        list = [];
        if (!args.TryGetPropertyValue(key, out var node) || node is null)
        {
            return true;
        }

        if (node is JsonArray array)
        {
            list = array;
            return true;
        }

        return IsFalsy(node);
    }

    /// <summary>Whether a node is falsy by Python's rules.</summary>
    private static bool IsFalsy(JsonNode node) => node switch
    {
        JsonObject obj => obj.Count == 0,
        JsonArray array => array.Count == 0,
        JsonValue value => value.GetValueKind() switch
        {
            JsonValueKind.False => true,
            JsonValueKind.String => value.GetValue<string>().Length == 0,
            JsonValueKind.Number =>
                double.TryParse(value.ToJsonString(), NumberStyles.Float, CultureInfo.InvariantCulture, out var number) &&
                number == 0,
            _ => false,
        },
        _ => false,
    };

    /// <summary>
    /// Normalizes a concept list the way the harness does: <c>str(x).strip()</c>, dropping empties.
    /// </summary>
    public static List<string> NormalizeConcepts(JsonArray? items)
    {
        var result = new List<string>();
        if (items is null)
        {
            return result;
        }

        foreach (var item in items)
        {
            var text = PyStr(item).Trim();
            if (text.Length > 0)
            {
                result.Add(text);
            }
        }

        return result;
    }

    /// <summary>
    /// Wraps a double as a JSON number that renders like Python's, so <c>1.0</c> stays <c>1.0</c>
    /// instead of collapsing to <c>1</c>.
    /// </summary>
    /// <remarks>
    /// Python emits bare <c>Infinity</c> / <c>NaN</c>, which is not valid JSON and cannot be parsed
    /// back; those are carried as a raw literal so the payload still matches.
    /// </remarks>
    public static JsonNode PyFloat(double value) =>
        double.IsFinite(value)
            ? JsonNode.Parse(PythonJson.Repr(value))!
            : JsonValue.Create(value);

    /// <summary>Builds a JSON array of strings.</summary>
    public static JsonArray ToJsonArray(IEnumerable<string> items)
    {
        var array = new JsonArray();
        foreach (var item in items)
        {
            array.Add((JsonNode)JsonValue.Create(item)!);
        }

        return array;
    }
}
