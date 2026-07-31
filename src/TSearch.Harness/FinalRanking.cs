namespace TSearch.Harness;

/// <summary>Resolves the ranking a session hands off downstream.</summary>
internal static class FinalRanking
{
    /// <summary>
    /// Resolves the final ranked document list.
    /// </summary>
    /// <remarks>
    /// Priority: the model's accepted <c>finalize_ranking</c> list, if any; otherwise the
    /// persistent saved set in insertion order, then any globally seen chunk by score, up to
    /// <paramref name="maxResults"/>.
    /// </remarks>
    /// <param name="finalizedRanking">The normalized ranking from an accepted finalize (may be empty).</param>
    /// <param name="state">The session state carrying saved chunks, seen chunks, and caches.</param>
    /// <param name="maxResults">The maximum number of documents to return.</param>
    public static List<RankedDocument> Build(
        IReadOnlyList<RankedEntry> finalizedRanking,
        SessionState state,
        int maxResults)
    {
        var orderedIds = new List<string>();
        var present = new HashSet<string>(StringComparer.Ordinal);

        if (finalizedRanking.Count > 0)
        {
            foreach (var entry in finalizedRanking)
            {
                if (present.Add(entry.ChunkId))
                {
                    orderedIds.Add(entry.ChunkId);
                }
            }
        }
        else
        {
            foreach (var chunkId in state.PersistentSaved.Keys)
            {
                if (present.Add(chunkId))
                {
                    orderedIds.Add(chunkId);
                }
            }

            if (orderedIds.Count < maxResults)
            {
                // OrderBy is stable, so chunks with equal scores keep the order in which the
                // session first saw them.
                var extras = state.GlobalSeenChunkIds
                    .Where(id => !present.Contains(id))
                    .OrderByDescending(id => state.ChunkScoreCache.GetValueOrDefault(id, 0.0));

                foreach (var chunkId in extras)
                {
                    if (orderedIds.Count >= maxResults)
                    {
                        break;
                    }

                    present.Add(chunkId);
                    orderedIds.Add(chunkId);
                }
            }
        }

        var documents = new List<RankedDocument>();
        var rank = 1;
        foreach (var chunkId in orderedIds.Take(maxResults))
        {
            var snippet = state.PersistentSaved.TryGetValue(chunkId, out var saved)
                ? saved.Snippet
                : state.ChunkSnippetCache.GetValueOrDefault(chunkId, string.Empty);

            documents.Add(new RankedDocument(
                ChunkId: chunkId,
                DocId: chunkId,
                Text: snippet,
                Score: state.ChunkScoreCache.GetValueOrDefault(chunkId, 0.0),
                Rank: rank,
                RetrievalQuery: state.ChunkFirstQuery.GetValueOrDefault(chunkId, string.Empty)));
            rank++;
        }

        return documents;
    }
}
