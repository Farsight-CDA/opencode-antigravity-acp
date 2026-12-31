# Contributing to `opencode-antigravity-acp`

Thanks for your interest in contributing!

## Development Setup

1. Clone the repository and install dependencies with [Bun](https://bun.sh):

   ```bash
   git clone https://github.com/system1970/opencode-antigravity-acp.git
   cd opencode-antigravity-acp
   bun install
   ```

2. Run checks:

   ```bash
   bun run typecheck
   bun test
   ```

3. Test locally in OpenCode by placing or symlinking the repo into `~/.config/opencode/plugins/opencode-antigravity-acp`, then running:

   ```bash
   opencode service restart
   ```

## Debugging

- `ANTIGRAVITY_ACP_DEBUG_TOOLS=1` logs the shape of `agy`'s tool calls to `antigravity-acp-toolcalls.jsonl` in the temporary directory, or to `ANTIGRAVITY_ACP_DEBUG_TOOLS_FILE`. Redaction is best-effort, so check the log before sharing it.
- `ANTIGRAVITY_ACP_NATIVE_TOOLS=off` shows `agy`'s tools with their raw names and inputs.
- `ANTIGRAVITY_ACP_AUTH_METHOD` selects `oauth-business`, `gemini-api-key` or `agent-platform` instead of the default `oauth-personal`. An API key in the environment is ignored otherwise.
- `ANTIGRAVITY_ACP_PREAMBLE_FILE` uses another preamble file, `ANTIGRAVITY_ACP_PREAMBLE=off` disables it.

## Non-Negotiable Architecture & Safety Rules

Pull requests **must** preserve these core invariants:

- **Official ACP only:** Never extract OAuth tokens from Antigravity storage, spoof client headers, or call private Cloud Code HTTP endpoints directly.
- **Strict context allowlist:** Keep `tools.opencode.*` / `session_move` stripped before prompts or MCP tool descriptions reach `agy acp`.
- **Fail-fast on upstream errors:** Do not add automatic retry loops on `429` / quota / permission errors, and never emit retryable stream errors on plugin unload.
- **Zero overhead for non-ACP models:** Do not eagerly spawn `agy acp`, bind `McpRelayServer`, or attach global SSE event streams when other OpenCode providers are in use.
- **No `build`, `prepare`, `prepack` or install scripts in `package.json`:** npm prepares a Git dependency with any of them by running `npm install` in the clone, and OpenCode's installer can't, so a Git install of the plugin fails.

## Submitting Changes

1. Fork the repository and create a topic branch (`git checkout -b fix/my-change`).
2. Add or update unit tests in `test/` for your changes.
3. Ensure `bun run typecheck` and `bun test` pass.
4. Open a pull request with a clear summary of what changed and how it was tested.

## Releasing

Releases publish to npm automatically — no tokens, no 2FA prompts:

1. Bump the version in `package.json`, `src/acp-client.ts` (`clientInfo.version`), and `src/mcp-relay.ts` (`serverInfo.version`) so all three match.
2. Commit, then tag and push: `git tag vX.Y.Z && git push origin main vX.Y.Z` (the tag must equal `package.json` `version`, or CI fails loudly).
3. The `publish` workflow runs `typecheck` + `test`, then `npm publish --provenance` via OIDC trusted publishing.

One-time setup (repo owner only): on npmjs.com, open the package Settings → Trusted Publisher and add this GitHub repository. After that, publishing needs no stored secrets.
