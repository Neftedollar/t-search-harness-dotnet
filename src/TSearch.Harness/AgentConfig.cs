using System.Globalization;
using System.Reflection;
using System.Text.Json;
using System.Text.Json.Nodes;
using TSearch.Harness.Internal;

namespace TSearch.Harness;

/// <summary>
/// Maps a config property onto the field name used by the Python harness. The name drives
/// YAML keys, environment variables (<c>RETRIEVER_AGENT_&lt;NAME&gt;</c>) and the
/// <c>__KEY__</c> tokens substituted into the tool schemas.
/// </summary>
[AttributeUsage(AttributeTargets.Property)]
internal sealed class ConfigNameAttribute(string name) : Attribute
{
    /// <summary>The Python harness's field name.</summary>
    public string Name { get; } = name;
}

/// <summary>
/// All tunable knobs for a retrieval session.
/// </summary>
/// <remarks>
/// Every property has a working default, so <c>new AgentConfig()</c> is a valid config.
/// Override per property (<c>new AgentConfig { MaxRounds = 3 }</c>), from a YAML mapping
/// (<see cref="FromYaml(string)"/>), or from the environment (<see cref="FromEnvironment"/>),
/// where each field maps to <c>RETRIEVER_AGENT_&lt;FIELD&gt;</c>.
///
/// You are not expected to change these; the defaults are the tuned operating point.
///
/// Unlike the Python harness — where <c>pydantic-settings</c> reads the environment on every
/// construction — environment binding here is explicit via <see cref="FromEnvironment"/>.
/// </remarks>
public sealed record AgentConfig
{
    // ── LLM sampling ────────────────────────────────────────────────────────

    /// <summary>Model name sent to the OpenAI-compatible endpoint.</summary>
    [ConfigName("model")]
    public string? Model { get; init; }

    /// <summary>Sampling temperature per LLM turn.</summary>
    [ConfigName("temperature")]
    public double Temperature { get; init; } = 0.7;

    /// <summary>Nucleus sampling cutoff.</summary>
    [ConfigName("top_p")]
    public double TopP { get; init; } = 1.0;

    /// <summary>Max generated tokens per assistant turn.</summary>
    [ConfigName("max_tokens_per_turn")]
    public int MaxTokensPerTurn { get; init; } = 16384;

    /// <summary>
    /// Extra sampling params merged into the request
    /// (top_k / min_p / repetition_penalty / presence_penalty / frequency_penalty).
    /// </summary>
    [ConfigName("sampling_extra")]
    public IReadOnlyDictionary<string, object?> SamplingExtra
    {
        get;
        init => field = value is null
            ? EmptySamplingExtra
            : new Dictionary<string, object?>(value, StringComparer.Ordinal);
    } = EmptySamplingExtra;

    private static readonly IReadOnlyDictionary<string, object?> EmptySamplingExtra =
        new Dictionary<string, object?>(StringComparer.Ordinal).AsReadOnly();

    // ── round flow ──────────────────────────────────────────────────────────

    /// <summary>Max rounds per session (a ceiling, not a target).</summary>
    [ConfigName("max_rounds")]
    public int MaxRounds { get; init; } = 5;

    /// <summary>Per-round context token budget.</summary>
    [ConfigName("budget_tokens")]
    public int BudgetTokens { get; init; } = 32768;

    /// <summary>Max documents in the final ranking.</summary>
    [ConfigName("max_results")]
    public int MaxResults { get; init; } = 10;

    /// <summary>Budget fraction at which search_corpus locks (only save/finalize remain).</summary>
    [ConfigName("hard_lock_ratio")]
    public double HardLockRatio { get; init; } = 0.75;

    // ── gates ───────────────────────────────────────────────────────────────

    /// <summary>save_and_advance is rejected before this many searches in the round.</summary>
    [ConfigName("min_searches_before_save")]
    public int MinSearchesBeforeSave { get; init; } = 5;

    /// <summary>save_and_advance must carry at least this many chunks forward.</summary>
    [ConfigName("min_saved_per_save_call")]
    public int MinSavedPerSaveCall { get; init; } = 1;

    /// <summary>Soft cap on the persistent saved set (advisory only, never blocks).</summary>
    [ConfigName("saved_soft_cap")]
    public int SavedSoftCap { get; init; } = 15;

    /// <summary>Min chars for a save/finalize chunk reason.</summary>
    [ConfigName("min_reason_len")]
    public int MinReasonLen { get; init; } = 20;

    /// <summary>Min chars for the save_and_advance round_summary.</summary>
    [ConfigName("min_round_summary_len")]
    public int MinRoundSummaryLen { get; init; } = 50;

    /// <summary>Min chars for the save_and_advance next_round_goal.</summary>
    [ConfigName("min_next_goal_len")]
    public int MinNextGoalLen { get; init; } = 30;

    /// <summary>
    /// Reject finalize when this fraction or more of declared concepts is unresolved,
    /// unless it is the last round.
    /// </summary>
    [ConfigName("finalize_unresolved_reject_ratio")]
    public double FinalizeUnresolvedRejectRatio { get; init; } = 0.5;

    /// <summary>A final ranking shorter than this gets a "very short" warning.</summary>
    [ConfigName("finalize_short_ranking_threshold")]
    public int FinalizeShortRankingThreshold { get; init; } = 3;

    // ── degenerate-state / termination guards ───────────────────────────────

    /// <summary>Consecutive zero-new-chunk searches before a state warning.</summary>
    [ConfigName("degenerate_zero_new_threshold")]
    public int DegenerateZeroNewThreshold { get; init; } = 5;

    /// <summary>Consecutive no-tool-call assistant turns before force-terminate.</summary>
    [ConfigName("free_text_guard_limit")]
    public int FreeTextGuardLimit { get; init; } = 2;

    /// <summary>Consecutive locked-search turns before force-terminate.</summary>
    [ConfigName("locked_search_streak_limit")]
    public int LockedSearchStreakLimit { get; init; } = 2;

    /// <summary>
    /// Absolute safety cap on assistant turns per round (budget usually bites first).
    /// </summary>
    [ConfigName("max_turns_per_round")]
    public int MaxTurnsPerRound { get; init; } = 60;

    // ── LLM client ──────────────────────────────────────────────────────────

    /// <summary>Chat client request timeout, seconds.</summary>
    [ConfigName("llm_timeout_s")]
    public double LlmTimeoutSeconds { get; init; } = 600.0;

    /// <summary>Number of attempts per LLM turn before the session ends with <c>llm_error</c>.</summary>
    [ConfigName("llm_max_tries")]
    public int LlmMaxTries { get; init; } = 5;

    private static readonly PropertyInfo[] s_properties =
        [.. typeof(AgentConfig).GetProperties()
            .Where(p => p.GetCustomAttribute<ConfigNameAttribute>() is not null)];

    private static string NameOf(PropertyInfo p) =>
        p.GetCustomAttribute<ConfigNameAttribute>()!.Name;

    /// <summary>
    /// Loads an <see cref="AgentConfig"/> from a YAML mapping of field names to values.
    /// Keys that are not fields are ignored.
    /// </summary>
    /// <param name="path">Path to a YAML file holding a flat mapping.</param>
    public static AgentConfig FromYaml(string path) =>
        FromYamlText(File.ReadAllText(path));

    /// <summary>Loads an <see cref="AgentConfig"/> from YAML text. See <see cref="FromYaml(string)"/>.</summary>
    public static AgentConfig FromYamlText(string yaml)
    {
        var values = new Dictionary<string, object?>(StringComparer.Ordinal);
        if (YamlJson.Parse(yaml) is JsonObject parsed)
        {
            foreach (var (key, value) in parsed)
            {
                values[key] = value?.DeepClone();
            }
        }

        return new AgentConfig().With(values);
    }

    /// <summary>
    /// Reads <c>RETRIEVER_AGENT_&lt;FIELD&gt;</c> variables over this config, mirroring the
    /// Python harness's environment binding. Values already set on this instance are replaced
    /// only when the matching variable is present.
    /// </summary>
    /// <param name="environment">
    /// Variable source; defaults to the process environment. Lookup is case-insensitive.
    /// </param>
    public AgentConfig FromEnvironment(IReadOnlyDictionary<string, string?>? environment = null)
    {
        var values = new Dictionary<string, object?>();
        foreach (var property in s_properties)
        {
            var key = $"RETRIEVER_AGENT_{NameOf(property).ToUpperInvariant()}";
            var raw = environment is null
                ? Environment.GetEnvironmentVariable(key)
                : environment.FirstOrDefault(kv => string.Equals(kv.Key, key, StringComparison.OrdinalIgnoreCase)).Value;
            if (raw is not null)
            {
                values[NameOf(property)] = raw;
            }
        }

        return With(values);
    }

    /// <summary>
    /// Returns a copy with the supplied field values applied, coercing each to its property type.
    /// Unknown keys are ignored, matching the Python harness's <c>extra="ignore"</c>.
    /// </summary>
    /// <param name="values">Field name (Python spelling) to value.</param>
    public AgentConfig With(IReadOnlyDictionary<string, object?> values)
    {
        ArgumentNullException.ThrowIfNull(values);

        // Clone first so the caller's instance is untouched; init-only properties are
        // reachable through reflection on the copy.
        var result = this with { };
        foreach (var property in s_properties)
        {
            if (values.TryGetValue(NameOf(property), out var raw))
            {
                property.SetValue(result, Coerce(raw, property.PropertyType, NameOf(property)));
            }
        }

        return result;
    }

    /// <summary>Parses a JSON object literal into a plain mapping without reflection.</summary>
    private static Dictionary<string, object?> ParseMapping(string text)
    {
        var result = new Dictionary<string, object?>(StringComparer.Ordinal);
        if (JsonNode.Parse(text) is JsonObject parsed)
        {
            foreach (var (key, value) in parsed)
            {
                result[key] = value?.DeepClone();
            }
        }

        return result;
    }

    private static object? Coerce(object? raw, Type target, string field)
    {
        if (raw is null)
        {
            return target == typeof(string) || Nullable.GetUnderlyingType(target) is not null
                ? null
                : throw new ArgumentException($"config field '{field}' cannot be null");
        }

        var underlying = Nullable.GetUnderlyingType(target) ?? target;

        if (underlying == typeof(IReadOnlyDictionary<string, object?>) ||
            underlying.IsAssignableFrom(typeof(Dictionary<string, object?>)))
        {
            return raw switch
            {
                JsonObject node => node.ToDictionary(pair => pair.Key, pair => (object?)pair.Value?.DeepClone(), StringComparer.Ordinal),
                string text => ParseMapping(text),
                IReadOnlyDictionary<string, object?> dict => dict,
                IDictionary<object, object?> yamlMap => yamlMap.ToDictionary(
                    kv => Convert.ToString(kv.Key, CultureInfo.InvariantCulture) ?? string.Empty,
                    kv => kv.Value),
                _ => throw new ArgumentException($"config field '{field}' must be a mapping"),
            };
        }

        // A YAML- or JSON-sourced scalar arrives as a JsonValue; read its literal text.
        var text2 = raw switch
        {
            string s => s,
            JsonValue value => value.GetValueKind() == JsonValueKind.String ? value.GetValue<string>() : value.ToJsonString(),
            _ => Convert.ToString(raw, CultureInfo.InvariantCulture)!,
        };

        if (underlying == typeof(string))
        {
            return text2;
        }

        if (underlying == typeof(int))
        {
            return int.Parse(text2, CultureInfo.InvariantCulture);
        }

        if (underlying == typeof(double))
        {
            return double.Parse(text2, CultureInfo.InvariantCulture);
        }

        if (underlying == typeof(bool))
        {
            return bool.Parse(text2);
        }

        throw new ArgumentException($"config field '{field}' has unsupported type {underlying}");
    }

    /// <summary>
    /// Returns the scalar fields as <c>KEY</c> → rendered value, for <c>__KEY__</c> substitution
    /// into the tool schemas. Mirrors the Python harness, which includes only str/int/float fields.
    /// </summary>
    internal Dictionary<string, string> ToSchemaTokens()
    {
        var tokens = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var property in s_properties)
        {
            var value = property.GetValue(this);
            var rendered = value switch
            {
                string s => s,
                int i => i.ToString(CultureInfo.InvariantCulture),
                double d => PythonRepr(d),
                _ => null,
            };
            if (rendered is not null)
            {
                tokens[NameOf(property).ToUpperInvariant()] = rendered;
            }
        }

        return tokens;
    }

    /// <summary>Formats a floating-point value the way Python's <c>str()</c> would.</summary>
    private static string PythonRepr(double value)
    {
        var text = value.ToString("R", CultureInfo.InvariantCulture);
        return text.Contains('.') || text.Contains('E') || text.Contains('e') || text.Contains("Infinity") || text.Contains("NaN")
            ? text
            : text + ".0";
    }

    /// <summary>Field values that differ from the defaults, for start-up logging.</summary>
    internal Dictionary<string, object?> NonDefaultValues()
    {
        var defaults = new AgentConfig();
        var diff = new Dictionary<string, object?>(StringComparer.Ordinal);
        foreach (var property in s_properties)
        {
            var mine = property.GetValue(this);
            var theirs = property.GetValue(defaults);
            if (!ValuesEqual(mine, theirs))
            {
                diff[NameOf(property)] = mine;
            }
        }

        return diff;
    }

    /// <inheritdoc />
    public bool Equals(AgentConfig? other) =>
        other is not null && s_properties.All(p => ValuesEqual(p.GetValue(this), p.GetValue(other)));

    /// <inheritdoc />
    public override int GetHashCode()
    {
        var hash = default(HashCode);
        foreach (var property in s_properties)
        {
            // SamplingExtra is compared by content, so it must not contribute reference identity.
            hash.Add(property.GetValue(this) is IReadOnlyDictionary<string, object?> map ? map.Count : property.GetValue(this));
        }

        return hash.ToHashCode();
    }

    /// <summary>
    /// Compares two field values, treating the dictionary-valued field by content — two empty
    /// <see cref="SamplingExtra"/> instances are the same config, not a difference.
    /// </summary>
    private static bool ValuesEqual(object? left, object? right)
    {
        if (left is IReadOnlyDictionary<string, object?> leftMap &&
            right is IReadOnlyDictionary<string, object?> rightMap)
        {
            return leftMap.Count == rightMap.Count &&
                   leftMap.All(pair => rightMap.TryGetValue(pair.Key, out var value) && Equals(pair.Value, value));
        }

        return Equals(left, right);
    }
}
