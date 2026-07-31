# Contributing

Thanks for taking a look. This project has one unusual constraint that shapes almost every
decision, so please read this section before opening a PR.

## The parity constraint

This is a port of the [Python T-Search harness](https://github.com/turbo-llm/t-search-harness).
The T-Search model was trained against that harness, so **the text the model sees is part of the
contract, not an implementation detail**. That includes:

- the system prompt and the round re-entry template (`Prompts.cs`)
- the tool schemas (`Tools/schemas.yaml`)
- every tool result payload, including key order and JSON spacing
- the bracketed state line appended to every tool result
- the numeric thresholds that gate the tools

Changing any of it changes the model's behavior — usually for the worse, and silently. If a string
looks wrong, awkward, or like a typo, it is very likely intentional because upstream has it that
way. Check [the upstream source](https://github.com/turbo-llm/t-search-harness) before
"fixing" it.

Things that look like bugs but are not:

- `ToLowerInvariant()` where `ToLower()` would read better — it matches Python's `str.lower()`.
- `PyStr(null)` returning `"None"` — that is what Python's `str(None)` produces.
- `ISearchClient` returning a JSON `string` rather than a typed list — the raw number tokens in the
  backend's response survive into what the model reads and into the context estimate.
- The `json.dumps`-compatible serializer with its `", "` separators — the budget estimate is
  `len(json.dumps(messages)) // 4`, so spacing moves the point at which search hard-locks.

If you genuinely need to diverge, say so explicitly in the PR and add it to the divergences table
in `README.md`.

## Building

```bash
dotnet build
dotnet test
```

Requires the .NET SDK pinned in `global.json` (10.0.x). The build treats warnings as errors and
runs trim analysis, so a green local build is a green CI build.

## Tests

Parity is asserted against fixtures under `tests/TSearch.Harness.Tests/Fixtures/`, several of which
were produced by executing the upstream Python code. If you change anything model-visible, a
fixture test will fail — that is the point. Do not update a fixture to match new output unless you
have confirmed the upstream harness produces that output too.

`WireFormatTests` pins the JSON body that reaches the server. It exists because a chat client sits
between the harness and the model and can quietly reshape the request; every other test can pass
while the model reads something different. Please keep it that way.

New behavior wants a test that would fail without it. Prefer exact-string assertions over
`Contains` for anything the model reads.

## Licensing

By contributing you agree that your contributions are licensed under the Apache License 2.0, the
same terms that cover this project.

## Style

`.editorconfig` covers formatting. Beyond that: match the surrounding code, and write comments that
explain *why* rather than restating the code — especially where the reason is "because Python does
it this way".
