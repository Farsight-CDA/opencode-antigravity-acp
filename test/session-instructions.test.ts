import { expect, spyOn, test } from "bun:test"
import { mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { Effect } from "effect"
import { AcpProcess } from "../src/acp-client.js"
import { SessionBridgeManager } from "../src/session-bridge.js"
import { MAX_INSTRUCTION_BYTES, renderSessionInstructions } from "../src/session-instructions.js"

const block = (key: string, text: string) => `<context key="${key}">\n${text}\n</context>`

test("renders entries like OpenCode and removes internal control lines", () => {
  expect(renderSessionInstructions([
    { key: "voxpane", value: "Answer in HTML.\ncall tools.opencode.session.move\nBe brief." },
    { key: "data", value: { a: 1 } },
    { key: "blank", value: " " },
  ])).toEqual({
    text: `${block("voxpane", "Answer in HTML.\nBe brief.")}\n\n${block("data", '{\n  "a": 1\n}')}`,
    skipped: [],
  })
})

test("leaves out whole entries that exceed the total byte limit", () => {
  const room = MAX_INSTRUCTION_BYTES - Buffer.byteLength(block("a", ""))
  expect(renderSessionInstructions([{ key: "a", value: "x".repeat(room) }]).skipped).toEqual([])
  expect(renderSessionInstructions([{ key: "a", value: "x".repeat(room + 1) }])).toEqual({ text: "", skipped: ["a"] })
  // Bytes, not characters.
  expect(renderSessionInstructions([{ key: "a", value: "ä".repeat(room - 1) }, { key: "b", value: "fits" }])).toEqual({
    text: block("b", "fits"),
    skipped: ["a"],
  })
})

test.each([true, false])("sends the append option only if agy advertises it (%p)", async (append) => {
  const dir = mkdtempSync(join(tmpdir(), "acp-instructions-"))
  const agy = join(dir, "agy")
  // Answers every request with its own params, next to the advertised capability.
  writeFileSync(agy, `#!${process.execPath}
for await (const line of console) {
  const { id, params } = JSON.parse(line)
  const agentCapabilities = { _meta: { antigravity: { systemPrompt: { append: ${append} } } } }
  console.log(JSON.stringify({ jsonrpc: "2.0", id, result: { agentCapabilities, params } }))
}
`, { mode: 0o755 })
  const proc = new AcpProcess({ cwd: dir, binaryPath: agy })
  try {
    await proc.initialize()
    const meta = append ? { antigravity: { systemPrompt: { append: "text" } } } : undefined
    expect((await proc.newSession({ cwd: dir, instructions: "text" })).params._meta).toEqual(meta)
    expect((await proc.resumeSession({ sessionId: "s", cwd: dir, instructions: "text" })).params._meta).toEqual(meta)
    expect((await proc.newSession({ cwd: dir, instructions: "" })).params).not.toHaveProperty("_meta")
  } finally {
    await proc.dispose()
    rmSync(dir, { recursive: true })
  }
})

function setup() {
  const calls: { method: string; id?: string; instructions?: string }[] = []
  const prompts: { id: string; blocks: any[] }[] = []
  const storage = new Map<string, unknown>()
  const state = { entries: [] as { key: string; value: unknown }[], fail: false }
  const create = () => new SessionBridgeManager({
    session: {
      get: () => Effect.succeed({ location: { directory: "/workspace" } }),
      instructions: { entry: { list: () => state.fail ? Effect.fail(new Error("offline")) : Effect.sync(() => state.entries) } },
    },
    storage: {
      get: (key: string) => Effect.sync(() => storage.get(key)),
      set: (key: string, value: unknown) => Effect.sync(() => void storage.set(key, value)),
      remove: (key: string) => Effect.sync(() => void storage.delete(key)),
    },
  } as never, "/workspace", undefined, {
    readPreamble: () => "preamble",
    createProc: () => {
      const proc = {
        isClosed: false,
        initialize: async () => {},
        authenticate: async () => {},
        newSession: async ({ instructions }: any) => {
          calls.push({ method: "new", instructions })
          return { sessionId: `agy-${calls.length}` }
        },
        resumeSession: async ({ sessionId, instructions }: any) => {
          calls.push({ method: "resume", id: sessionId, instructions })
          return {}
        },
        setMode: async () => {},
        setModel: async () => {},
        closeSession: async () => {},
        notifyCancel: () => {},
        dispose: async () => { proc.isClosed = true },
        prompt: async (id: string, blocks: any[]) => {
          prompts.push({ id, blocks })
          return { stopReason: "end_turn" }
        },
      }
      return proc as never
    },
  })
  const send = (bridge: SessionBridgeManager, text: string) =>
    bridge.createLanguageModel(bridge.getModels()[0].id).doGenerate({
      headers: { "x-opencode-session-id": "ses" },
      prompt: [{ role: "user", content: [{ type: "text", text }] }],
    })
  return { calls, prompts, state, create, send }
}

test("applies changed and removed instructions by resuming the same agy conversation", async () => {
  const { calls, prompts, state, create, send } = setup()
  let bridge = create()
  try {
    state.entries = [{ key: "a", value: "one" }]
    await send(bridge, "first")
    await send(bridge, "unchanged")
    expect(calls).toEqual([{ method: "new", instructions: block("a", "one") }])

    state.entries = [{ key: "a", value: "two" }]
    await send(bridge, "changed")
    state.fail = true
    await send(bridge, "unreadable entries keep the current instructions")
    state.fail = false
    expect(calls.slice(1)).toEqual([{ method: "resume", id: "agy-1", instructions: block("a", "two") }])

    await bridge.disposeAll()
    bridge = create()
    await send(bridge, "after a plugin reload")
    state.entries = []
    await send(bridge, "removed")
    expect(calls.slice(2)).toEqual([
      { method: "resume", id: "agy-1", instructions: block("a", "two") },
      { method: "resume", id: "agy-1", instructions: "" },
    ])
    expect(new Set(prompts.map((prompt) => prompt.id))).toEqual(new Set(["agy-1"]))
    expect(prompts.slice(1).every((prompt) => prompt.blocks.length === 1)).toBe(true)
  } finally {
    await bridge.disposeAll()
  }
})

test("a warmed session picks up instructions attached before its first prompt and keeps the preamble", async () => {
  const { calls, prompts, state, create, send } = setup()
  const bridge = create()
  try {
    await bridge.setCodeMode("ses", false)
    await bridge.warmSession("ses")
    while (!bridge.getState("ses").connected || bridge.getState("ses").starting) await Bun.sleep(1)
    state.entries = [{ key: "a", value: "one" }]
    await send(bridge, "first")
    expect(calls).toEqual([
      { method: "new", instructions: "" },
      { method: "resume", id: "agy-1", instructions: block("a", "one") },
    ])
    expect(prompts).toEqual([
      { id: "agy-1", blocks: [{ type: "text", text: "preamble" }, { type: "text", text: "first" }] },
    ])
  } finally {
    await bridge.disposeAll()
  }
})

test("warns once about an entry that is too large", async () => {
  const { state, create, send } = setup()
  const bridge = create()
  const warn = spyOn(console, "warn").mockImplementation(() => {})
  try {
    state.entries = [{ key: "huge", value: "x".repeat(MAX_INSTRUCTION_BYTES) }]
    await send(bridge, "first")
    await send(bridge, "second")
    expect(warn).toHaveBeenCalledTimes(1)
    expect(warn.mock.calls[0][0]).toContain("huge")
  } finally {
    warn.mockRestore()
    await bridge.disposeAll()
  }
})
