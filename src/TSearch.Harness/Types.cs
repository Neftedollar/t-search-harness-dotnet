namespace TSearch.Harness;

/// <summary>Why a retrieval session ended.</summary>
public enum TerminationReason
{
    /// <summary>The model called <c>finalize_ranking</c> and it was accepted (<c>finalized</c>).</summary>
    Finalized,

    /// <summary>The round ceiling was exhausted, or a round hit the turn cap (<c>max_rounds_reached</c>).</summary>
    MaxRoundsReached,

    /// <summary>The chat client failed every attempt for a turn (<c>llm_error</c>).</summary>
    LlmError,

    /// <summary>The model replied without tool calls too many times in a row (<c>free_text_loop</c>).</summary>
    FreeTextLoop,

    /// <summary>The model kept calling <c>search_corpus</c> while locked (<c>search_lock_loop</c>).</summary>
    SearchLockLoop,
}

/// <summary>Maps <see cref="TerminationReason"/> onto the Python harness's string values.</summary>
public static class TerminationReasonExtensions
{
    /// <summary>Returns the wire spelling used by the Python harness, e.g. <c>max_rounds_reached</c>.</summary>
    public static string ToWireString(this TerminationReason reason) => reason switch
    {
        TerminationReason.Finalized => "finalized",
        TerminationReason.MaxRoundsReached => "max_rounds_reached",
        TerminationReason.LlmError => "llm_error",
        TerminationReason.FreeTextLoop => "free_text_loop",
        TerminationReason.SearchLockLoop => "search_lock_loop",
        _ => throw new ArgumentOutOfRangeException(nameof(reason)),
    };
}

/// <summary>A single document returned by the retriever agent.</summary>
/// <param name="ChunkId">The id of the retrieved chunk (the only id the harness carries).</param>
/// <param name="DocId">Alias of <paramref name="ChunkId"/>; the harness has no separate document id.</param>
/// <param name="Text">The snippet the retriever saw during search.</param>
/// <param name="Score">Backend relevance score, passed through from the search client.</param>
/// <param name="Rank">1-based position in the final ranking.</param>
/// <param name="RetrievalQuery">The query that first surfaced this chunk.</param>
public sealed record RankedDocument(
    string ChunkId,
    string DocId,
    string Text,
    double Score,
    int Rank = 0,
    string RetrievalQuery = "");

/// <summary>A tool call on an assistant turn of the transcript.</summary>
/// <param name="Id">The provider-assigned call id.</param>
/// <param name="Type">The call type, always <c>function</c>.</param>
/// <param name="FunctionName">The tool name.</param>
/// <param name="FunctionArguments">The raw JSON argument string, exactly as the model emitted it.</param>
public sealed record TranscriptToolCall(string Id, string Type, string FunctionName, string FunctionArguments);

/// <summary>
/// One message of the raw transcript, mirroring the OpenAI chat dict the Python harness keeps.
/// </summary>
/// <param name="Role">One of <c>system</c>, <c>user</c>, <c>assistant</c>, <c>tool</c>.</param>
/// <param name="Content">The message text; assistant reasoning is folded in as a <c>&lt;think&gt;</c> block.</param>
/// <param name="ToolCalls">Tool calls on an assistant turn, if any.</param>
/// <param name="ToolCallId">The call this message answers, on a tool turn.</param>
public sealed record TranscriptMessage(
    string Role,
    string Content,
    IReadOnlyList<TranscriptToolCall>? ToolCalls = null,
    string? ToolCallId = null);

/// <summary>A chunk the model saved via <c>save_and_advance</c>, as it stood at the end of the session.</summary>
/// <param name="ChunkId">The chunk id.</param>
/// <param name="Reason">The model's stated reason for keeping it.</param>
/// <param name="RoundSaved">The round in which it entered the saved set.</param>
/// <param name="Score">Backend relevance score at the time it was seen.</param>
public sealed record SavedChunkInfo(string ChunkId, string Reason, int RoundSaved, double Score);

/// <summary>The model's declared coverage for one completed round.</summary>
/// <param name="Round">The round this summary closed.</param>
/// <param name="Goal">The goal carried into the round.</param>
/// <param name="Summary">What the model searched and found.</param>
/// <param name="CoveredConcepts">Query atoms the model declared supported by evidence.</param>
/// <param name="UnresolvedConcepts">Query atoms the model declared still open.</param>
/// <param name="NextRoundGoal">The goal the model set for the next round.</param>
public sealed record RoundSummary(
    int Round,
    string Goal,
    string Summary,
    IReadOnlyList<string> CoveredConcepts,
    IReadOnlyList<string> UnresolvedConcepts,
    string NextRoundGoal);

/// <summary>The coverage the model declared when it finalized.</summary>
/// <param name="CoveredConcepts">Query atoms supported by evidence in the final ranking.</param>
/// <param name="UnresolvedConcepts">Query atoms still without evidence at finalize time.</param>
public sealed record CoverageDeclaration(
    IReadOnlyList<string> CoveredConcepts,
    IReadOnlyList<string> UnresolvedConcepts)
{
    /// <summary>An empty declaration, used when the session ended without an accepted finalize.</summary>
    public static CoverageDeclaration Empty { get; } = new([], []);
}

/// <summary>Per-tool call tallies for one session.</summary>
/// <param name="Search">Accepted <c>search_corpus</c> calls.</param>
/// <param name="SearchTurns">Assistant turns that landed at least one accepted search.</param>
/// <param name="SaveAndAdvance">Accepted <c>save_and_advance</c> calls.</param>
/// <param name="FinalizeRanking">Accepted <c>finalize_ranking</c> calls.</param>
/// <param name="SaveRejected">Rejected <c>save_and_advance</c> calls.</param>
/// <param name="FinalizeRejected">Rejected <c>finalize_ranking</c> calls.</param>
public sealed record ToolCallCounts(
    int Search,
    int SearchTurns,
    int SaveAndAdvance,
    int FinalizeRanking,
    int SaveRejected,
    int FinalizeRejected);

/// <summary>
/// The complete result of one <see cref="RetrieverAgent.RetrieveAsync"/> call.
/// </summary>
/// <remarks>
/// <see cref="Documents"/> is the ranking; the remaining members are per-run telemetry and the raw
/// transcript for inspection. Note that <see cref="Messages"/> embeds the full system prompt once
/// per round — read <see cref="Documents"/> if you only want the ranking, and avoid blindly logging
/// the transcript, which re-exposes the harness prompt text.
/// </remarks>
public sealed record RetrievalResult
{
    /// <summary>The query this session answered.</summary>
    public required string Query { get; init; }

    /// <summary>The final ranking, best first.</summary>
    public required IReadOnlyList<RankedDocument> Documents { get; init; }

    /// <summary>Accepted <c>search_corpus</c> calls across the session.</summary>
    public int TotalSearchCalls { get; init; }

    /// <summary>Assistant turns that landed at least one accepted search.</summary>
    public int TotalSearchTurns { get; init; }

    /// <summary>Accepted <c>finalize_ranking</c> calls.</summary>
    public int TotalFinalizeCalls { get; init; }

    /// <summary>Rounds the session got through.</summary>
    public int RoundsCompleted { get; init; }

    /// <summary>Why the session ended.</summary>
    public TerminationReason TerminationReason { get; init; }

    /// <summary>Accepted <c>save_and_advance</c> calls.</summary>
    public int SaveAndAdvanceCount { get; init; }

    /// <summary>The transcript of the final round.</summary>
    public IReadOnlyList<TranscriptMessage> Messages { get; init; } = [];

    /// <summary>The transcript of every round, in order.</summary>
    public IReadOnlyList<IReadOnlyList<TranscriptMessage>> AllRoundMessages { get; init; } = [];

    /// <summary>The saved set as it stood when the session ended.</summary>
    public IReadOnlyList<SavedChunkInfo> PersistentSavedFinal { get; init; } = [];

    /// <summary>Per-round coverage declarations.</summary>
    public IReadOnlyList<RoundSummary> RoundSummaries { get; init; } = [];

    /// <summary>Accepted searches per round.</summary>
    public IReadOnlyList<int> SearchesPerRound { get; init; } = [];

    /// <summary>Per-tool call tallies.</summary>
    public ToolCallCounts ToolCallCounts { get; init; } = new(0, 0, 0, 0, 0, 0);

    /// <summary>Every chunk id the session saw, sorted.</summary>
    public IReadOnlyList<string> RetrievedDocIds { get; init; } = [];

    /// <summary>The coverage the model declared at finalize time.</summary>
    public CoverageDeclaration FinalCoverageDeclaration { get; init; } = CoverageDeclaration.Empty;

    /// <summary>How many <c>finalize_ranking</c> calls the harness rejected.</summary>
    public int FinalizeRejectCount { get; init; }

    /// <summary>How many <c>search_corpus</c> calls repeated an earlier query.</summary>
    public int SearchDuplicateCount { get; init; }
}

/// <summary>A validated <c>{chunk_id, reason}</c> pair from a save or finalize call.</summary>
/// <param name="ChunkId">The chunk id.</param>
/// <param name="Reason">The model's stated reason.</param>
internal sealed record RankedEntry(string ChunkId, string Reason);

/// <summary>Tracks token usage against a per-round budget.</summary>
/// <param name="MaxTokens">The per-round token budget.</param>
/// <param name="HardLockRatio">Fraction of the budget at which search locks.</param>
internal sealed record ContextBudget(int MaxTokens, double HardLockRatio)
{
    /// <summary>The current token count for the round.</summary>
    public int CurrentTokens { get; set; }

    /// <summary>Whether the current token count is at or past the lock threshold.</summary>
    public bool HardLocked => CurrentTokens >= (int)(MaxTokens * HardLockRatio);
}
