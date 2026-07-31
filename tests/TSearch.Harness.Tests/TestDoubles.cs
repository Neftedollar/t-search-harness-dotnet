using System.Text.Json.Nodes;
using Microsoft.Extensions.AI;
using TSearch.Harness.Clients;
using TSearch.Harness.Internal;

namespace TSearch.Harness.Tests;

/// <summary>Replays a fixed sequence of assistant turns, like the Python suite's scripted LLM.</summary>
internal sealed class ScriptedChatClient(IEnumerable<ChatMessage> turns) : IChatClient
{
    private readonly Queue<ChatMessage> _turns = new(turns);

    public int Calls { get; private set; }

    public IList<ChatOptions> ObservedOptions { get; } = [];

    public IList<IReadOnlyList<ChatMessage>> ObservedMessages { get; } = [];

    /// <summary>Usage reported with every turn; drives the budget's usage override when set.</summary>
    public UsageDetails? Usage { get; set; }

    public Task<ChatResponse> GetResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        Calls++;
        if (options is not null)
        {
            ObservedOptions.Add(options);
        }

        ObservedMessages.Add([.. messages]);

        // Fail loudly rather than letting the agent swallow the error as an LLM failure and the
        // test pass with the wrong termination reason.
        if (_turns.Count == 0)
        {
            throw new Xunit.Sdk.XunitException(
                $"the scripted chat client ran out of turns after {Calls} call(s); the session wanted another one");
        }

        return Task.FromResult(new ChatResponse(_turns.Dequeue()) { Usage = Usage });
    }

    public IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default) =>
        throw new NotSupportedException();

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }

    /// <summary>Builds an assistant turn carrying the given tool calls.</summary>
    public static ChatMessage Turn(params FunctionCallContent[] calls) =>
        new(ChatRole.Assistant, [.. calls.Cast<AIContent>()]);

    /// <summary>Builds a tool call with JSON-shaped arguments.</summary>
    public static FunctionCallContent Call(string id, string name, JsonObject arguments) =>
        new(id, name, arguments.ToDictionary(pair => pair.Key, pair => (object?)pair.Value?.DeepClone()));
}

/// <summary>A chat client whose every attempt fails with the given exception.</summary>
internal sealed class FailingChatClient(Func<Exception>? failure = null) : IChatClient
{
    private readonly Func<Exception> _failure = failure ?? (() => new InvalidOperationException("scripted failure"));

    public int Calls { get; private set; }

    public Task<ChatResponse> GetResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        Calls++;
        throw _failure();
    }

    public IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default) =>
        throw new NotSupportedException();

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}

/// <summary>Returns one unique hit per distinct query.</summary>
internal sealed class StubSearchClient : ISearchClient
{
    /// <summary>The <c>topK</c> value the harness passed on the most recent call.</summary>
    public int? LastTopK { get; private set; }

    /// <summary>Every query the harness issued, in order.</summary>
    public List<string> Queries { get; } = [];

    public Task<string> SearchAsync(string query, int topK, CancellationToken cancellationToken = default)
    {
        LastTopK = topK;
        Queries.Add(query);

        var hits = new JsonArray
        {
            new JsonObject
            {
                ["docid"] = $"doc-{query}",
                ["snippet"] = $"text for {query}",
                ["score"] = JsonHelpers.PyFloat(0.9),
            },
        };
        return Task.FromResult(PythonJson.Dumps(hits));
    }
}

/// <summary>Returns a fixed, caller-supplied payload.</summary>
internal sealed class ScriptedSearchClient(string payload) : ISearchClient
{
    public int Calls { get; private set; }

    public Task<string> SearchAsync(string query, int topK, CancellationToken cancellationToken = default)
    {
        Calls++;
        return Task.FromResult(payload);
    }
}

/// <summary>Returns a JSON object where the contract requires a list.</summary>
internal sealed class ObjectReturningSearchClient : ISearchClient
{
    public Task<string> SearchAsync(string query, int topK, CancellationToken cancellationToken = default) =>
        Task.FromResult("""{"error": "index loading"}""");
}

/// <summary>Returns an empty result set.</summary>
internal sealed class EmptySearchClient : ISearchClient
{
    public Task<string> SearchAsync(string query, int topK, CancellationToken cancellationToken = default) =>
        Task.FromResult("[]");
}

/// <summary>Fails every call with the given exception.</summary>
internal sealed class FailingSearchClient(Func<Exception> failure) : ISearchClient
{
    public int Calls { get; private set; }

    public Task<string> SearchAsync(string query, int topK, CancellationToken cancellationToken = default)
    {
        Calls++;
        throw failure();
    }
}
