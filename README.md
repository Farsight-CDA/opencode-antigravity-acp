# opencode-antigravity-acp

Use the models from your Antigravity account in [OpenCode](https://opencode.ai).

The plugin runs Google's own Antigravity CLI (`agy`) in the background. Antigravity does the work, OpenCode is the interface.

> [!NOTE]
> This is a fork of [system1970/opencode-antigravity-acp](https://github.com/system1970/opencode-antigravity-acp). The npm package of the same name is the original version, without the [changes below](#what-this-fork-improves).

## Setup

1. Install the [Antigravity CLI](https://antigravity.google) and run `agy` once to sign in.
2. Add the plugin:

   ```bash
   opencode plugin add "github:Farsight-CDA/opencode-antigravity-acp#main"
   ```

3. Pick a model under **Antigravity (ACP)**. If none show up, run `opencode service restart`.

Run `opencode plugin update` to get the latest version.

If OpenCode can't find `agy`, set the environment variable `AGY_BIN` to its full path.

## Good to know

- **Antigravity may do everything without asking,** including running shell commands. Deny rules in your Antigravity settings still apply.
- **You can switch models at any time.** Antigravity and other models can share a session, and the conversation carries over as text.
- **You can send messages while Antigravity works.** It reads them after the current step.
- **Your MCP servers and subagents from OpenCode work too.** For files and shell commands, Antigravity uses its own tools.
- **Usage counts towards your Antigravity quota.** After a quota error, the affected models pause for a minute.

## What this fork improves

- Messages arrive while Antigravity is working, and no longer get lost after a question.
- Interrupted work continues instead of starting over.
- Idle sessions free their memory after 30 minutes and continue when you come back.
- Long conversations keep their summary when you switch to Antigravity.
- Fewer false quota errors, no hanging tools, and a correct context display.
- Audio input.

## Your own instructions

Put them in `~/.config/opencode/antigravity-acp-preamble.md`. Antigravity gets the text at the start of each new conversation. The limit is 4,000 characters.

## Terms of service

The plugin runs the unmodified Antigravity CLI and never touches your login tokens. Google's [terms](https://antigravity.google/terms) allow using it from other interfaces this way. They can change, so check them yourself.

## License

[MIT](./LICENSE) © system1970
