using System.Text;
using System.Text.Json.Nodes;
using TSearch.Harness.Internal;

namespace TSearch.Harness.Clients;

/// <summary>
/// Example adapter for a generic HTTP search backend.
/// </summary>
/// <remarks>
/// Assumes a backend with <c>POST /search {"query","top_k"} -&gt; {"result":[{"doc_id","snippet","score"}]}</c>;
/// adapt the remap to your backend's shape.
/// </remarks>
public sealed class HttpSearchClient : ISearchClient, IDisposable
{
    private readonly HttpClient _http;
    private readonly bool _ownsClient;

    /// <summary>Creates a client over its own <see cref="HttpClient"/>.</summary>
    /// <param name="baseUrl">The backend's base URL.</param>
    /// <param name="timeout">Request timeout; defaults to 600 seconds.</param>
    public HttpSearchClient(string baseUrl, TimeSpan? timeout = null)
    {
        _http = new HttpClient { BaseAddress = new Uri(baseUrl.TrimEnd('/') + "/"), Timeout = timeout ?? TimeSpan.FromSeconds(600) };
        _ownsClient = true;
    }

    /// <summary>Creates a client over a caller-owned <see cref="HttpClient"/>, e.g. from IHttpClientFactory.</summary>
    /// <param name="http">The HTTP client; its <see cref="HttpClient.BaseAddress"/> must be set.</param>
    public HttpSearchClient(HttpClient http)
    {
        _http = http;
        _ownsClient = false;
    }

    /// <inheritdoc />
    public async Task<string> SearchAsync(string query, int topK, CancellationToken cancellationToken = default)
    {
        var request = new JsonObject { ["query"] = query, ["top_k"] = topK };
        using var payload = new StringContent(request.ToJsonString(), Encoding.UTF8, "application/json");
        using var response = await _http.PostAsync("search", payload, cancellationToken).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        var text = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        var body = JsonNode.Parse(text);

        var hits = new JsonArray();
        if (body?["result"] is JsonArray results)
        {
            foreach (var hit in results.OfType<JsonObject>())
            {
                hits.Add((JsonNode)new JsonObject
                {
                    ["docid"] = hit["doc_id"]?.DeepClone() ?? JsonValue.Create(string.Empty),
                    ["snippet"] = hit["snippet"]?.DeepClone() ?? JsonValue.Create(string.Empty),
                    ["score"] = hit["score"]?.DeepClone() ?? JsonHelpers.PyFloat(0.0),
                });
            }
        }

        return PythonJson.Dumps(hits);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_ownsClient)
        {
            _http.Dispose();
        }
    }
}
