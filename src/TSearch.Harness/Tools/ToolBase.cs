using System.Text.Json.Nodes;
using TSearch.Harness.Clients;

namespace TSearch.Harness.Tools;

/// <summary>Read-only per-turn view passed to a tool's gate and body.</summary>
/// <param name="HardLocked">Whether the round budget is at or past the search lock.</param>
/// <param name="IsLastRound">Whether this is the final round of the session.</param>
/// <param name="Search">The injected search client (used by the search tool only).</param>
internal sealed record ToolContext(bool HardLocked, bool IsLastRound, ISearchClient? Search);

/// <summary>The parsed arguments the model sent for one <c>save_and_advance</c> call.</summary>
/// <param name="RoundSummary">What the model searched and found this round.</param>
/// <param name="NextRoundGoal">The plan the model set for the next round.</param>
/// <param name="CoveredConcepts">Query atoms now supported by saved chunks.</param>
/// <param name="UnresolvedConcepts">Query atoms still without evidence.</param>
/// <param name="GoalCarriedFromPrevRound">The goal this round was entered with.</param>
internal sealed record PendingAdvance(
    string RoundSummary,
    string NextRoundGoal,
    IReadOnlyList<string> CoveredConcepts,
    IReadOnlyList<string> UnresolvedConcepts,
    string GoalCarriedFromPrevRound);

/// <summary>Outcome of a single tool call.</summary>
internal sealed record ToolResult
{
    /// <summary>
    /// The JSON string returned to the model as the tool result; the harness appends a state
    /// line after it.
    /// </summary>
    public required string Payload { get; init; }

    /// <summary>
    /// Whether the call counts as progress: a search that reached its body, or a save/finalize
    /// that passed validation and mutated state.
    /// </summary>
    public bool Accepted { get; init; }

    /// <summary>Parsed args when <c>save_and_advance</c> is accepted, else null.</summary>
    public PendingAdvance? PendingAdvance { get; init; }

    /// <summary>The normalized ranking when <c>finalize_ranking</c> is accepted.</summary>
    public IReadOnlyList<RankedEntry> FinalizedRanking { get; init; } = [];

    /// <summary>Marker for a search rejected by the hard lock.</summary>
    public bool LockedSearch { get; init; }
}

/// <summary>
/// Base class for the three retrieval tools.
/// </summary>
/// <remarks>
/// Each tool receives its numeric config and its function schema at construction, so nothing is
/// computed at load time. <see cref="Gate"/> runs pre-call rejects; <see cref="ExecuteAsync"/>
/// runs the accepted-path body. All mutation flows through the shared <see cref="SessionState"/>.
/// </remarks>
internal abstract class HarnessTool(AgentConfig config, ToolSchema schema)
{
    protected AgentConfig Config { get; } = config;

    /// <summary>The tool's name, as the model sees it.</summary>
    public string Name => Schema.Name;

    /// <summary>The tool's schema, in the OpenAI function shape the Python harness emits.</summary>
    public ToolSchema Schema { get; } = schema;

    /// <summary>
    /// Runs a pre-call reject check.
    /// </summary>
    /// <returns>A <see cref="ToolResult"/> to reject the call, or null to proceed to the body.</returns>
    public virtual ToolResult? Gate(JsonObject args, SessionState state, ToolContext context) => null;

    /// <summary>Runs the tool body on arguments that passed the gate.</summary>
    public abstract ValueTask<ToolResult> ExecuteAsync(
        JsonObject args,
        SessionState state,
        ToolContext context,
        CancellationToken cancellationToken = default);
}
