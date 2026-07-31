using System.Collections;

namespace TSearch.Harness;

/// <summary>A set that iterates in insertion order, matching the ordering Python's dicts give the harness.</summary>
internal sealed class InsertionOrderedSet : IEnumerable<string>
{
    private readonly OrderedDictionary<string, byte> _items = new(StringComparer.Ordinal);

    public int Count => _items.Count;

    public bool Add(string value) => _items.TryAdd(value, 0);

    public bool Contains(string value) => _items.ContainsKey(value);

    public void Clear() => _items.Clear();

    public IEnumerator<string> GetEnumerator() => _items.Keys.GetEnumerator();

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
}

/// <summary>A chunk the model saved via <c>save_and_advance</c>, carried across rounds.</summary>
internal sealed class SavedChunk(string chunkId, string snippet, string reason, int roundSaved, double score)
{
    public string ChunkId { get; } = chunkId;

    public string Snippet { get; } = snippet;

    public string Reason { get; set; } = reason;

    public int RoundSaved { get; } = roundSaved;

    public double Score { get; } = score;
}

/// <summary>
/// Mutable state for one retrieval session.
/// </summary>
/// <remarks>
/// Cross-round fields persist for the whole session; the per-round fields are reset on each
/// accepted <c>save_and_advance</c>.
/// </remarks>
internal sealed class SessionState
{
    /// <summary>The saved set, in the order chunks were first saved.</summary>
    public OrderedDictionary<string, SavedChunk> PersistentSaved { get; } = new(StringComparer.Ordinal);

    /// <summary>Every chunk id the session has seen.</summary>
    public InsertionOrderedSet GlobalSeenChunkIds { get; } = new();

    /// <summary>Coverage declarations from every completed round.</summary>
    public List<RoundSummary> RoundSummaries { get; } = [];

    /// <summary>The round being executed; 1-based.</summary>
    public int CurrentRound { get; set; } = 1;

    /// <summary>Backend score per chunk id.</summary>
    public Dictionary<string, double> ChunkScoreCache { get; } = new(StringComparer.Ordinal);

    /// <summary>Snippet per chunk id, as first seen.</summary>
    public Dictionary<string, string> ChunkSnippetCache { get; } = new(StringComparer.Ordinal);

    /// <summary>The query that first surfaced each chunk.</summary>
    public Dictionary<string, string> ChunkFirstQuery { get; } = new(StringComparer.Ordinal);

    /// <summary>Chunk ids surfaced in the current round.</summary>
    public InsertionOrderedSet SeenThisRound { get; private set; } = new();

    /// <summary>Accepted searches in the current round.</summary>
    public int SearchesThisRound { get; set; }

    /// <summary>Consecutive searches this round that surfaced nothing new.</summary>
    public int ConsecutiveZeroNewThisRound { get; set; }

    /// <summary>Accepted searches per completed round.</summary>
    public List<int> SearchesPerRound { get; } = [];

    /// <summary>Consecutive turns spent calling <c>search_corpus</c> while locked.</summary>
    public int LockedSearchTurnsStreak { get; set; }

    /// <summary>How many <c>finalize_ranking</c> calls the harness rejected.</summary>
    public int FinalizeRejectCount { get; set; }

    /// <summary>Normalized queries already issued this session.</summary>
    public HashSet<string> SearchHistory { get; } = new(StringComparer.Ordinal);

    /// <summary>The round in which each normalized query was first issued.</summary>
    public Dictionary<string, int> SearchHistoryRound { get; } = new(StringComparer.Ordinal);

    /// <summary>How many searches repeated an earlier query.</summary>
    public int SearchDuplicateCount { get; set; }

    /// <summary>The coverage declared by an accepted finalize.</summary>
    public CoverageDeclaration FinalCoverage { get; set; } = CoverageDeclaration.Empty;

    /// <summary>Clears the per-round fields as the session advances to a new round.</summary>
    public void ResetForNewRound()
    {
        SeenThisRound = new InsertionOrderedSet();
        SearchesThisRound = 0;
        ConsecutiveZeroNewThisRound = 0;
    }
}
