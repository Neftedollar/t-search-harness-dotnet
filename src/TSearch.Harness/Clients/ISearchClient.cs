namespace TSearch.Harness.Clients;

/// <summary>The search interface the agent depends on.</summary>
/// <remarks>
/// You bring your own retrieval. Any object with this one method satisfies the contract — the
/// simplest path is an in-process wrapper around your retriever, no HTTP server required.
/// </remarks>
public interface ISearchClient
{
    /// <summary>
    /// Searches the corpus and returns hits as a JSON string.
    /// </summary>
    /// <param name="query">The search query.</param>
    /// <param name="topK">The number of hits the agent requested in its tool call.</param>
    /// <param name="cancellationToken">Cancels the backend call.</param>
    /// <returns>
    /// A JSON string encoding a list of <c>{docid, snippet, score}</c> objects. The agent drops
    /// empty-<c>docid</c> items and does not truncate snippets, so the backend must return bounded
    /// snippets or large hits overflow the round budget.
    /// </returns>
    /// <remarks>
    /// May throw: the harness retries up to 3 times with backoff, then surfaces the failure to the
    /// model as a tool error and the session continues. An empty list is a valid result; malformed
    /// JSON is likewise surfaced to the model rather than crashing the session.
    /// </remarks>
    Task<string> SearchAsync(string query, int topK, CancellationToken cancellationToken = default);
}
