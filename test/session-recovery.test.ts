import { afterEach, beforeEach, describe, expect, test } from "bun:test"
import { Effect } from "effect"
import {
  TEXT_ONLY_HANDOFF_HEADER,
  buildTextOnlyHandoffPromptBlocks,
  hasUnseenNonAcpAssistantHistory,
} from "../src/history-sanitizer.js"
import { SessionBridgeManager, resetSharedCatalogForTests } from "../src/session-bridge.js"

const SESSION = "ses-recovery"
const MINUTE = 60_000
const acp = { "antigravity-acp": { acp: true } }
const localStatus = { "antigravity-acp": { localStatus: true } }
const user = (text: string) => ({ role: "user", content: [{ type: "text", text }] })
const assistant = (text: string, providerOptions?: any) => ({ role: "assistant", content: [{ type: "text", text }], providerOptions })
const toolStep = (id: string, output: any) => [
  {
    role: "assistant",
    content: [{ type: "text", text: "Step 1 is done." }, { type: "tool-call", toolCallId: id, toolName: "question", input: {} }],
    providerOptions: acp,
  },
  { role: "tool", content: [{ type: "tool-result", toolCallId: id, toolName: "question", output }] },
]
const answered = { type: "text", value: "The user chose blue." }
const aborted = { type: "error-text", value: "Tool execution interrupted" }

let previousPreamble: string | undefined
let bridges: SessionBridgeManager[] = []
beforeEach(() => {
  previousPreamble = process.env.ANTIGRAVITY_ACP_PREAMBLE
  process.env.ANTIGRAVITY_ACP_PREAMBLE = "off"
})
afterEach(async () => {
  for (const bridge of bridges) await bridge.disposeAll()
  bridges = []
  if (previousPreamble === undefined) delete process.env.ANTIGRAVITY_ACP_PREAMBLE
  else process.env.ANTIGRAVITY_ACP_PREAMBLE = previousPreamble
  resetSharedCatalogForTests()
})

/** One agy install: conversations live in `store`, processes come and go. */
function makeAgy(options: { stored?: boolean; resumeFails?: boolean } = {}) {
  const store = new Map<string, unknown>()
  if (options.stored) store.set(`antigravity-acp:session:${SESSION}`, "acp-1")
  const log: string[] = []
  const prompts: string[] = []
  const agy = { log, prompts, hold: false, finish: () => {}, finishDispose: undefined as (() => void) | undefined, slowDispose: false }
  let spawned = 0
  const ctx = {
    location: { directory: "/tmp/acp-test-dir" },
    storage: {
      get: (key: string) => Effect.succeed(store.get(key)),
      set: (key: string, value: unknown) => Effect.sync(() => void store.set(key, value)),
      remove: (key: string) => Effect.sync(() => void store.delete(key)),
    },
    session: { get: () => Effect.succeed({ location: { directory: "/tmp/acp-test-dir" } }), update: () => Effect.void },
    permission: { assert: () => Effect.void },
  } as any
  const bridge = new SessionBridgeManager(ctx, "/tmp/acp-test-dir", undefined, {
    createProc: () => {
      const id = ++spawned
      log.push(`spawn ${id}`)
      return {
        isClosed: false,
        initialize: async () => ({}),
        authenticate: async () => ({}),
        newSession: async () => (log.push(`new ${id}`), { sessionId: `acp-${id}` }),
        resumeSession: async ({ sessionId }: any) => {
          log.push(`resume ${id} ${sessionId}`)
          if (options.resumeFails) throw Object.assign(new Error("unknown session"), { acpCode: -32002 })
          return {}
        },
        closeSession: async () => {},
        setModel: async () => void log.push(`model ${id}`),
        setMode: async () => {},
        notifyCancel() {},
        cancel: async () => {},
        dispose: async () => {
          if (agy.slowDispose) await new Promise<void>((resolve) => (agy.finishDispose = resolve))
          log.push(`exit ${id}`)
        },
        prompt: async (_: string, blocks: any[]) => {
          prompts.push(blocks.map((b) => b.text).join("|"))
          if (agy.hold) await new Promise<void>((resolve) => (agy.finish = resolve))
          return { stopReason: "end_turn" }
        },
      } as any
    },
  })
  bridges.push(bridge)
  const send = async (prompt: any[]) => {
    const { stream } = await bridge
      .createLanguageModel("gemini-4-neon")
      .doStream({ prompt, headers: { "x-opencode-session-id": SESSION } } as any)
    const parts: any[] = []
    for await (const part of stream as any) parts.push(part)
    return parts
  }
  const stopIdle = (minutes: number) => (bridge as any).stopIdleProcs(Date.now() + minutes * MINUTE)
  return { agy, bridge, send, stopIdle, store }
}
const settle = () => new Promise((resolve) => setTimeout(resolve, 10))

describe("idle agy processes", () => {
  test("stop after 30 minutes, and the next turn resumes the same conversation", async () => {
    const { agy, bridge, send, stopIdle } = makeAgy()
    await send([user("one")])
    stopIdle(0)
    stopIdle(29)
    expect(bridge.getState(SESSION).connected).toBe(true)
    stopIdle(31)
    await settle()
    expect(bridge.getState(SESSION).connected).toBe(false)

    await send([user("one"), assistant("ok", acp), user("two")])
    expect(agy.log).toEqual(["spawn 1", "new 1", "model 1", "exit 1", "spawn 2", "resume 2 acp-1", "model 2"])
    expect(agy.prompts).toEqual(["one", "two"])
  })

  test("count from the end of the last turn, and never stop a running one", async () => {
    const { agy, bridge, send, stopIdle } = makeAgy()
    await send([user("one")])
    stopIdle(0)
    agy.hold = true
    const turn = send([user("one"), assistant("ok", acp), user("two")])
    await settle()
    stopIdle(31)
    stopIdle(90)
    expect(bridge.getState(SESSION).connected).toBe(true)
    agy.finish()
    await turn
    stopIdle(91)
    stopIdle(120)
    expect(bridge.getState(SESSION).connected).toBe(true)
    stopIdle(121)
    await settle()
    expect(bridge.getState(SESSION).connected).toBe(false)
  })

  test("a turn that starts while the old process stops waits for it", async () => {
    const { agy, send, stopIdle } = makeAgy()
    await send([user("one")])
    agy.slowDispose = true
    stopIdle(0)
    stopIdle(30)
    const turn = send([user("one"), assistant("ok", acp), user("two")])
    await settle()
    expect(agy.log).not.toContain("spawn 2")
    agy.slowDispose = false
    agy.finishDispose!()
    await turn
    expect(agy.log.indexOf("exit 1")).toBeLessThan(agy.log.indexOf("spawn 2"))
    expect(agy.prompts).toEqual(["one", "two"])
  })
})

describe("tool results without a running agy turn", () => {
  test("continue the task instead of sending the original message again", async () => {
    const { agy, send } = makeAgy({ stored: true })
    await send([user("deploy everything"), ...toolStep("q1", answered)])
    expect(agy.log).toContain("resume 1 acp-1")
    expect(agy.prompts).toHaveLength(1)
    expect(agy.prompts[0]).toContain("Continue where you left off")
    expect(agy.prompts[0]).toContain("[question]\nThe user chose blue.")
    expect(agy.prompts[0]).not.toContain("deploy everything")
  })

  test("report a failed call, so that agy can decide", async () => {
    const { agy, send } = makeAgy({ stored: true })
    await send([user("deploy everything"), ...toolStep("q1", aborted)])
    expect(agy.prompts[0]).toContain("[question failed]\nTool execution interrupted")
    expect(agy.prompts[0]).not.toContain("deploy everything")
  })

  test("go out with a message that the user sent in the meantime", async () => {
    const { agy, send } = makeAgy({ stored: true })
    const notice = assistant("Plugin was reloaded. Send a new message to continue.", localStatus)
    await send([user("deploy everything"), ...toolStep("q1", answered), notice, user("go on")])
    expect(agy.prompts[0]).toContain("The user chose blue.")
    expect(agy.prompts[0]).not.toContain("Continue where you left off")
    expect(agy.prompts[0]).toEndWith("|go on")
  })

  test("are left out after Stop, where only the new message counts", async () => {
    const { agy, send } = makeAgy({ stored: true })
    await send([user("deploy everything"), ...toolStep("q1", aborted), user("do something else")])
    expect(agy.prompts).toEqual(["do something else"])
  })

  test("mark the original message as history when the conversation cannot be resumed", async () => {
    const { agy, send } = makeAgy({ stored: true, resumeFails: true })
    await send([user("deploy everything"), ...toolStep("q1", answered)])
    expect(agy.log).toContain("new 1")
    const [history, request, ...rest] = agy.prompts[0].split("|")
    expect(history).toContain("[Historical user]: deploy everything")
    expect(history).toContain("[Historical assistant]: Step 1 is done.")
    expect(request).toContain("The user chose blue.")
    expect(rest).toEqual([])
  })

  test("from another model still hand the request over", async () => {
    const { agy, send } = makeAgy()
    const [step, result] = toolStep("q1", answered)
    await send([user("deploy everything"), { ...step, providerOptions: undefined }, result])
    expect(agy.prompts[0]).toContain("deploy everything")
    expect(agy.prompts[0]).not.toContain("The user chose blue.")
  })
})

describe("summaries in a handoff", () => {
  const checkpoint = `<conversation-checkpoint>\nThe following is a summary.\n\n<summary>\nSTART${"s".repeat(20_000)}END\n</summary>\n</conversation-checkpoint>`
  const turns = Array.from({ length: 12 }, (_, i) => [user(`question ${i} ${"x".repeat(900)}`), assistant(`answer ${i} ${"y".repeat(900)}`)]).flat()

  test.each([
    ["OpenCode's checkpoint", user(checkpoint)],
    ["a provider's own compaction", assistant(`[Prior conversation summary]\n${checkpoint}`)],
  ])("%s survives whole, next to the newest turns", (_, summary) => {
    const prompt = [user("replaced by the summary"), summary, ...turns, user("latest")] as any
    const blocks = buildTextOnlyHandoffPromptBlocks(prompt, { maxChars: 16_000 }) as { text: string }[]
    expect(blocks).toHaveLength(2)
    expect(blocks[0].text).toStartWith(TEXT_ONLY_HANDOFF_HEADER)
    expect(blocks[0].text).toContain(checkpoint)
    expect(blocks[0].text.indexOf(checkpoint)).toBeLessThan(blocks[0].text.indexOf("[Historical"))
    expect(blocks[0].text).toContain("answer 11")
    expect(blocks[0].text).not.toContain("question 0")
    expect(blocks[0].text).not.toContain("replaced by the summary")
    expect(blocks[0].text.length - checkpoint.length).toBeLessThanOrEqual(16_100)
    expect(blocks[1].text).toBe("latest")
  })

  test("a summary of turns that agy never saw triggers a handoff, once", async () => {
    // The summary replaced every message of the other model.
    const prompt = [user(checkpoint), user("latest")] as any
    expect(hasUnseenNonAcpAssistantHistory(prompt)).toBe(true)
    expect(hasUnseenNonAcpAssistantHistory([...prompt, assistant("ok", acp), user("next")] as any)).toBe(false)

    const { agy, send } = makeAgy({ stored: true })
    await send(prompt)
    expect(agy.log.some((line) => line.startsWith("resume"))).toBe(false)
    expect(agy.prompts[0]).toContain("END\n</summary>")
    expect(agy.prompts[0]).toEndWith("|latest")
    await send([...prompt, assistant("ok", acp), user("next")])
    expect(agy.prompts[1]).toBe("next")
  })
})
