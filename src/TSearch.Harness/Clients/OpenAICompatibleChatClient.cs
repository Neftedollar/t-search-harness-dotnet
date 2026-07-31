using Microsoft.Extensions.AI;

namespace TSearch.Harness.Clients;

/// <summary>
/// Builds an <see cref="IChatClient"/> against an OpenAI-compatible endpoint — a self-hosted vLLM
/// or SGLang server serving <c>t-tech/T-Search</c>, or any other OpenAI-shaped API.
/// </summary>
/// <remarks>
/// Returns a <see cref="TSearchChatClient"/>, which puts the request on the wire exactly as the
/// Python harness does. The returned client is deliberately <em>not</em> wrapped in automatic
/// function invocation: the harness drives the tool loop itself so it can gate calls, append the
/// state line, and rebuild context per round.
/// </remarks>
public static class OpenAICompatibleChatClient
{
    /// <summary>Creates a chat client for one endpoint.</summary>
    /// <param name="endpoint">The base URL, e.g. <c>http://localhost:8000/v1</c>.</param>
    /// <param name="model">The served model name; must match the server's <c>--served-model-name</c>.</param>
    /// <param name="apiKey">
    /// Ignored by self-hosted servers, so it defaults to a placeholder; pass a real key for
    /// secured endpoints.
    /// </param>
    /// <param name="timeout">Request timeout; defaults to 600 seconds.</param>
    public static IChatClient Create(
        string endpoint,
        string model = "t-tech/T-Search",
        string apiKey = "EMPTY",
        TimeSpan? timeout = null) =>
        new TSearchChatClient(endpoint, model, apiKey, timeout);

    /// <summary>
    /// Creates a chat client for one endpoint drawn at random from <paramref name="endpoints"/>,
    /// matching how the Python harness spreads sessions across replicas.
    /// </summary>
    /// <param name="endpoints">The candidate base URLs.</param>
    /// <param name="model">The served model name.</param>
    /// <param name="apiKey">The API key; ignored by self-hosted servers.</param>
    /// <param name="timeout">Request timeout; defaults to 600 seconds.</param>
    public static IChatClient Create(
        IReadOnlyList<string> endpoints,
        string model = "t-tech/T-Search",
        string apiKey = "EMPTY",
        TimeSpan? timeout = null)
    {
        ArgumentNullException.ThrowIfNull(endpoints);
        if (endpoints.Count == 0)
        {
            throw new ArgumentException("at least one endpoint is required", nameof(endpoints));
        }

        return Create(endpoints[Random.Shared.Next(endpoints.Count)], model, apiKey, timeout);
    }
}
