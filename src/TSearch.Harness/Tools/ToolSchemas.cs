using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Microsoft.Extensions.AI;
using TSearch.Harness.Internal;
using YamlDotNet.RepresentationModel;

namespace TSearch.Harness.Tools;

/// <summary>One tool's function schema, in the shape the Python harness emits.</summary>
public sealed class ToolSchema
{
    internal ToolSchema(JsonObject full)
    {
        Full = full;
        var function = full["function"]!.AsObject();
        Name = function["name"]!.GetValue<string>();
        Description = function["description"]?.GetValue<string>() ?? string.Empty;
        Parameters = function["parameters"]!.AsObject();
        Declaration = new HarnessToolDeclaration(this);
    }

    /// <summary>The whole <c>{type, function: {name, description, parameters}}</c> object.</summary>
    public JsonObject Full { get; }

    /// <summary>The tool name the model calls.</summary>
    public string Name { get; }

    /// <summary>The tool description the model reads.</summary>
    public string Description { get; }

    /// <summary>The JSON Schema for the tool's arguments.</summary>
    public JsonObject Parameters { get; }

    /// <summary>
    /// The declaration handed to the chat client. It carries the schema only — the harness
    /// invokes tools itself, because gating and round bookkeeping have to happen between the
    /// model's call and the tool body.
    /// </summary>
    public AIFunctionDeclaration Declaration { get; }

    /// <summary>Renders the full schema the way the Python harness would serialize it.</summary>
    public override string ToString() => PythonJson.Dumps(Full);
}

/// <summary>Exposes a harness tool's schema to a chat client without an invocable body.</summary>
internal sealed class HarnessToolDeclaration(ToolSchema schema) : AIFunctionDeclaration
{
    // JsonDocument.Parse rather than JsonSerializer: the reflection-based serializer is disabled
    // under trimming, and this runs in the RetrieverAgent constructor.
    private readonly JsonElement _jsonSchema =
        JsonDocument.Parse(schema.Parameters.ToJsonString()).RootElement.Clone();

    public override string Name => schema.Name;

    public override string Description => schema.Description;

    public override JsonElement JsonSchema => _jsonSchema;

    /// <summary>
    /// The complete <c>{type, function}</c> object as the Python harness emits it, so a client can
    /// put it on the wire untouched instead of re-deriving it from name/description/parameters.
    /// </summary>
    public JsonObject FullSchema => schema.Full;
}

/// <summary>Loads the packaged tool schemas and fills their config-derived thresholds.</summary>
public static partial class ToolSchemaLoader
{
    private const string ResourceName = "TSearch.Harness.Tools.schemas.yaml";

    /// <summary>
    /// Loads the tool schemas and substitutes <c>__KEY__</c> tokens from the config, keeping the
    /// thresholds quoted in the tool descriptions in sync with the gates that enforce them.
    /// </summary>
    /// <param name="config">The agent config whose scalar fields fill the schema tokens.</param>
    /// <param name="path">Optional override for the schemas YAML; defaults to the packaged file.</param>
    /// <returns>A mapping of tool name to its schema.</returns>
    public static Dictionary<string, ToolSchema> Load(AgentConfig config, string? path = null)
    {
        var yaml = path is null ? ReadPackagedYaml() : File.ReadAllText(path);
        var root = ParseYamlToJson(yaml) as JsonObject
            ?? throw new InvalidOperationException("tool schemas must be a mapping of tool name to schema");

        var tokens = config.ToSchemaTokens();
        var schemas = new Dictionary<string, ToolSchema>(StringComparer.Ordinal);
        foreach (var (name, node) in root)
        {
            var substituted = Substitute(node, tokens) as JsonObject
                ?? throw new InvalidOperationException($"schema for '{name}' must be a mapping");
            schemas[name] = new ToolSchema(substituted);
        }

        return schemas;
    }

    private static string ReadPackagedYaml()
    {
        using var stream = typeof(ToolSchemaLoader).Assembly.GetManifestResourceStream(ResourceName)
            ?? throw new InvalidOperationException($"embedded resource '{ResourceName}' is missing");
        using var reader = new StreamReader(stream);
        return reader.ReadToEnd();
    }

    /// <summary>Replaces <c>__KEY__</c> tokens in every string of a nested structure.</summary>
    private static JsonNode? Substitute(JsonNode? node, Dictionary<string, string> values)
    {
        switch (node)
        {
            case JsonObject obj:
                var result = new JsonObject();
                foreach (var (key, child) in obj)
                {
                    result[key] = Substitute(child, values);
                }

                return result;

            case JsonArray array:
                var items = new JsonArray();
                foreach (var child in array)
                {
                    items.Add(Substitute(child, values));
                }

                return items;

            case JsonValue value when value.TryGetValue<string>(out var text):
                foreach (var (key, replacement) in values)
                {
                    var token = $"__{key}__";
                    if (text.Contains(token, StringComparison.Ordinal))
                    {
                        text = text.Replace(token, replacement, StringComparison.Ordinal);
                    }
                }

                return JsonValue.Create(text);

            default:
                // Numbers and booleans pass through, detached from the source tree.
                return node?.DeepClone();
        }
    }

    /// <summary>
    /// Parses YAML into JSON nodes, resolving plain scalars the way PyYAML's safe_load does so
    /// that <c>default: 5</c> stays a number rather than becoming a string.
    /// </summary>
    private static JsonNode? ParseYamlToJson(string yaml)
    {
        var stream = new YamlStream();
        stream.Load(new StringReader(yaml));
        return stream.Documents.Count == 0 ? null : Convert(stream.Documents[0].RootNode);
    }

    private static JsonNode? Convert(YamlNode node)
    {
        switch (node)
        {
            case YamlMappingNode mapping:
                var obj = new JsonObject();
                foreach (var (key, value) in mapping.Children)
                {
                    obj[((YamlScalarNode)key).Value ?? string.Empty] = Convert(value);
                }

                return obj;

            case YamlSequenceNode sequence:
                var array = new JsonArray();
                foreach (var item in sequence.Children)
                {
                    array.Add(Convert(item));
                }

                return array;

            case YamlScalarNode scalar:
                return ConvertScalar(scalar);

            default:
                throw new NotSupportedException($"unsupported YAML node {node.GetType()}");
        }
    }

    private static JsonNode? ConvertScalar(YamlScalarNode scalar)
    {
        var text = scalar.Value ?? string.Empty;

        // Quoted scalars are always strings; only plain ones get type resolution.
        if (scalar.Style is not YamlDotNet.Core.ScalarStyle.Plain and not YamlDotNet.Core.ScalarStyle.Any)
        {
            return JsonValue.Create(text);
        }

        if (text.Length == 0 || text is "~" or "null" or "Null" or "NULL")
        {
            return null;
        }

        if (text is "true" or "True" or "TRUE")
        {
            return JsonValue.Create(true);
        }

        if (text is "false" or "False" or "FALSE")
        {
            return JsonValue.Create(false);
        }

        if (IntegerPattern().IsMatch(text) &&
            long.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out var integer))
        {
            return JsonValue.Create(integer);
        }

        if (FloatPattern().IsMatch(text) &&
            double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out var number))
        {
            return JsonValue.Create(number);
        }

        return JsonValue.Create(text);
    }

    [GeneratedRegex(@"^[-+]?[0-9]+$")]
    private static partial Regex IntegerPattern();

    [GeneratedRegex(@"^[-+]?(\.[0-9]+|[0-9]+(\.[0-9]*)?)([eE][-+]?[0-9]+)?$")]
    private static partial Regex FloatPattern();
}
