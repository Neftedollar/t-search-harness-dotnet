using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace TSearch.Harness.Internal;

/// <summary>
/// Serializes JSON exactly the way the Python harness does — <c>json.dumps(obj, ensure_ascii=False)</c>
/// with the default <c>", "</c> / <c>": "</c> separators.
/// </summary>
/// <remarks>
/// Two things depend on byte-for-byte agreement with Python here, so this is not cosmetic:
/// tool payloads are text the model reads, and the pre-call context estimate is
/// <c>len(json.dumps(messages)) // 4</c> — a different spelling shifts the point at which
/// <c>search_corpus</c> hard-locks.
/// </remarks>
internal static class PythonJson
{
    /// <summary>Renders <paramref name="node"/> the way <c>json.dumps(..., ensure_ascii=False)</c> would.</summary>
    public static string Dumps(JsonNode? node)
    {
        var builder = new StringBuilder();
        Write(builder, node);
        return builder.ToString();
    }

    private static void Write(StringBuilder builder, JsonNode? node)
    {
        switch (node)
        {
            case null:
                builder.Append("null");
                break;

            case JsonObject obj:
                builder.Append('{');
                var firstProperty = true;
                foreach (var (key, value) in obj)
                {
                    if (!firstProperty)
                    {
                        builder.Append(", ");
                    }

                    firstProperty = false;
                    WriteString(builder, key);
                    builder.Append(": ");
                    Write(builder, value);
                }

                builder.Append('}');
                break;

            case JsonArray array:
                builder.Append('[');
                var firstItem = true;
                foreach (var item in array)
                {
                    if (!firstItem)
                    {
                        builder.Append(", ");
                    }

                    firstItem = false;
                    Write(builder, item);
                }

                builder.Append(']');
                break;

            case JsonValue value:
                WriteValue(builder, value);
                break;

            default:
                throw new NotSupportedException($"unsupported node type {node.GetType()}");
        }
    }

    private static void WriteValue(StringBuilder builder, JsonValue value)
    {
        if (value.TryGetValue<JsonElement>(out var element))
        {
            switch (element.ValueKind)
            {
                case JsonValueKind.String:
                    WriteString(builder, element.GetString()!);
                    return;
                case JsonValueKind.Number:
                    builder.Append(NumberFromJson(element.GetRawText()));
                    return;
                case JsonValueKind.True:
                    builder.Append("true");
                    return;
                case JsonValueKind.False:
                    builder.Append("false");
                    return;
                case JsonValueKind.Null:
                    builder.Append("null");
                    return;
            }
        }

        if (value.TryGetValue<string>(out var text))
        {
            WriteString(builder, text);
            return;
        }

        if (value.TryGetValue<bool>(out var flag))
        {
            builder.Append(flag ? "true" : "false");
            return;
        }

        if (value.TryGetValue<int>(out var i))
        {
            builder.Append(i.ToString(CultureInfo.InvariantCulture));
            return;
        }

        if (value.TryGetValue<long>(out var l))
        {
            builder.Append(l.ToString(CultureInfo.InvariantCulture));
            return;
        }

        if (value.TryGetValue<double>(out var d))
        {
            builder.Append(Repr(d));
            return;
        }

        throw new NotSupportedException($"unsupported JSON value {value.ToJsonString()}");
    }

    /// <summary>
    /// Re-renders a JSON number the way a Python round trip would.
    /// </summary>
    /// <remarks>
    /// <c>json.loads</c> turns an integer literal into an <c>int</c> and anything else into a
    /// <c>float</c>, and <c>json.dumps</c> then writes that value's <c>repr()</c>. So <c>0.90</c>
    /// comes back as <c>0.9</c> and <c>1E5</c> as <c>100000.0</c>, while integers survive exactly.
    /// </remarks>
    private static string NumberFromJson(string raw)
    {
        var isInteger = raw.AsSpan().IndexOfAny(".eE") < 0;
        if (isInteger)
        {
            // json.loads("-0") yields the int 0, which json.dumps writes without the sign.
            return raw == "-0" ? "0" : raw;
        }

        return double.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out var number)
            ? Repr(number)
            : raw;
    }

    /// <summary>
    /// Rounds like Python's <c>round(value, digits)</c>: half-to-even against the number's exact
    /// binary value, not against its shortest decimal rendering.
    /// </summary>
    /// <remarks>
    /// <c>Math.Round(0.525, 2)</c> gives 0.52 because it rounds the shortest representation;
    /// Python gives 0.53 because the stored double is fractionally above 0.525.
    /// </remarks>
    public static double Round(double value, int digits)
    {
        if (!double.IsFinite(value) || Math.Abs(value) > 7.9e28)
        {
            return Math.Round(value, digits, MidpointRounding.ToEven);
        }

        var exact = decimal.Parse(value.ToString("G17", CultureInfo.InvariantCulture), NumberStyles.Float, CultureInfo.InvariantCulture);
        return (double)Math.Round(exact, digits, MidpointRounding.ToEven);
    }

    /// <summary>Formats a float the way Python's <c>repr()</c> would, so <c>1.0</c> stays <c>1.0</c>.</summary>
    internal static string Repr(double value)
    {
        if (double.IsNaN(value))
        {
            return "NaN";
        }

        if (double.IsInfinity(value))
        {
            return double.IsPositiveInfinity(value) ? "Infinity" : "-Infinity";
        }

        var text = value.ToString("R", CultureInfo.InvariantCulture);

        // Python picks exponent notation exactly when the decimal exponent is < -4 or >= 16;
        // .NET's "R" switches at different points, so re-render whenever the two disagree.
        var (digits, exponent, negative) = Decompose(text);
        var wantsExponent = digits != "0" && (exponent >= 16 || exponent < -4);

        if (!wantsExponent)
        {
            return text.Contains('E', StringComparison.Ordinal)
                ? value.ToString("0.0#################", CultureInfo.InvariantCulture)
                : text.Contains('.', StringComparison.Ordinal) ? text : text + ".0";
        }

        var mantissa = digits.Length > 1 ? $"{digits[0]}.{digits[1..]}" : digits;
        var sign = exponent < 0 ? "-" : "+";
        return $"{(negative ? "-" : string.Empty)}{mantissa}e{sign}{Math.Abs(exponent).ToString("00", CultureInfo.InvariantCulture)}";
    }

    /// <summary>
    /// Splits a round-trip rendering into its significant digits and decimal exponent, so the value
    /// can be re-rendered in whichever notation Python would choose.
    /// </summary>
    private static (string Digits, int Exponent, bool Negative) Decompose(string text)
    {
        var negative = text.StartsWith('-');
        var body = negative ? text[1..] : text;

        var exponent = 0;
        var eIndex = body.IndexOf('E', StringComparison.Ordinal);
        if (eIndex >= 0)
        {
            exponent = int.Parse(body[(eIndex + 1)..], CultureInfo.InvariantCulture);
            body = body[..eIndex];
        }

        var dotIndex = body.IndexOf('.');
        var integerPart = dotIndex < 0 ? body : body[..dotIndex];
        var fractionPart = dotIndex < 0 ? string.Empty : body[(dotIndex + 1)..];

        var all = (integerPart + fractionPart).TrimStart('0');
        if (all.Length == 0)
        {
            return ("0", 0, negative);
        }

        // Exponent of the leading significant digit, counting from the decimal point.
        var leadingZeros = (integerPart + fractionPart).Length - all.Length;
        exponent += integerPart.Length - 1 - leadingZeros;

        return (all.TrimEnd('0') is { Length: > 0 } trimmed ? trimmed : "0", exponent, negative);
    }

    private static void WriteString(StringBuilder builder, string text)
    {
        builder.Append('"');
        foreach (var c in text)
        {
            switch (c)
            {
                case '"':
                    builder.Append("\\\"");
                    break;
                case '\\':
                    builder.Append("\\\\");
                    break;
                case '\b':
                    builder.Append("\\b");
                    break;
                case '\f':
                    builder.Append("\\f");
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
                    // ensure_ascii=False leaves every non-control character — including
                    // non-ASCII — as-is.
                    if (c < 0x20)
                    {
                        builder.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                    }
                    else
                    {
                        builder.Append(c);
                    }

                    break;
            }
        }

        builder.Append('"');
    }
}
