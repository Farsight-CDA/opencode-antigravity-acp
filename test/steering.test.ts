import { afterEach, beforeEach, describe, expect, test } from "bun:test"
import { Effect, Stream } from "effect"
import type { AcpSessionUpdate } from "../src/acp-client.js"
import { unsentUserInputs } from "../src/history-sanitizer.js"
import plugin from "../src/index.js"
import { SessionBridgeManager, resetSharedCatalogForTests } from "../src/session-bridge.js"

const SESSION = "ses-steer"
const headers = { "x-opencode-session-id": SESSION }
const acp = { "antigravity-acp": { acp: true } }
const user = (text: string) => ({ role: "user", content: [{ type: "text", text }] })
const assistant = (text: string) => ({ role: "assistant", content: [{ type: "text", text }], providerOptions: acp })
const form = {
  mode: "form",
  requestedSchema: {
    type: "object",
    properties: { q1: { type: "string", title: "Red or blue?", oneOf: [{ const: "1", title: "Red" }, { const: "2", title: "Blue" }] } },
  },
}
const WAITING =
  "Can't add this prompt to session acp-1: the running prompt is waiting for a permission or question answer; answer it or send session/cancel, then send this prompt again"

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

const makeCtx = () =>
  ({
    location: { directory: "/tmp/acp-test-dir" },
    storage: { get: () => Effect.succeed(undefined), set: () => Effect.void, remove: () => Effect.void },
    session: {
      get: () => Effect.succeed({ location: { directory: "/tmp/acp-test-dir" } }),
      update: () => Effect.void,
    },
    permission: { assert: () => Effect.void },
  }) as any

/** Follows agy 1.6.1: a prompt during a turn takes that turn over, and the older request settles at once. */
function makeAgy() {
  const received: string[] = []
  const refused: string[] = []
  let running: { resolve: (r: any) => void; reject: (e: Error) => void } | undefined
  let onUpdate!: (sid: string, update: AcpSessionUpdate) => void
  let onElicitation!: (params: any) => Promise<any>
  const agy = {
    received,
    refused,
    cancels: 0,
    refuseWith: undefined as string | undefined,
    get busy() {
      return running !== undefined
    },
    tool: (id: string, status: string) =>
      onUpdate("acp-1", {
        sessionUpdate: status === "in_progress" ? "tool_call" : "tool_call_update",
        toolCallId: id,
        name: "run_command",
        status,
        rawInput: { CommandLine: id },
      } as any),
    text: (text: string) =>
      onUpdate("acp-1", { sessionUpdate: "agent_message_chunk", content: { type: "text", text } } as any),
    ask: async () => {
      agy.refuseWith = WAITING
      onUpdate("acp-1", {
        sessionUpdate: "tool_call", toolCallId: "ask", name: "ask_question", status: "in_progress",
        rawInput: { questions: [{ question: "Red or blue?" }] },
      } as any)
      return onElicitation(form)
    },
    end: () => {
      const turn = running
      running = undefined
      turn?.resolve({ stopReason: "end_turn" })
    },
  }
  const bridge = new SessionBridgeManager(makeCtx(), "/tmp/acp-test-dir", undefined, {
    createProc: (options) => {
      onUpdate = options.onUpdate!
      onElicitation = options.onElicitation as any
      const cancel = () => {
        agy.cancels++
        const turn = running
        running = undefined
        turn?.resolve({ stopReason: "cancelled" })
      }
      return {
        isClosed: false,
        initialize: async () => ({}),
        authenticate: async () => ({}),
        newSession: async () => ({ sessionId: "acp-1" }),
        closeSession: async () => {},
        setModel: async () => {},
        setMode: async () => {},
        notifyCancel: cancel,
        cancel: async () => cancel(),
        dispose: async () => {},
        prompt: (_: string, blocks: any[]) => {
          const text = blocks.map((b) => b.text ?? `<${b.type}>`).join("|")
          if (running && agy.refuseWith) {
            refused.push(text)
            return Promise.reject(new Error(agy.refuseWith))
          }
          received.push(text)
          running?.resolve({ stopReason: "end_turn" })
          return new Promise((resolve, reject) => (running = { resolve, reject }))
        },
      } as any
    },
  })
  bridges.push(bridge)
  bridge.updateContextSnapshot(SESSION, {
    systemText: "", agent: "build", tools: { question: { description: "Ask", input: {} } },
  })
  return { agy, bridge }
}

function makeClient(bridge: SessionBridgeManager) {
  let lm = bridge.createLanguageModel("gemini-4-neon")
  return async (prompt: any[], model?: string) => {
    if (model) lm = bridge.createLanguageModel(model)
    const { stream } = await lm.doStream({ prompt, headers } as any)
    const parts: any[] = []
    const done = (async () => {
      for await (const part of stream as any) parts.push(part)
      return parts
    })()
    return { parts, done }
  }
}

const inbox = (bridge: SessionBridgeManager, type: string, inboxID: string, data: any = {}) =>
  bridge.handleInboxEvent({ type: `session.inbox.${type}`, data: { sessionID: SESSION, inboxID, ...data } })
const enqueue = (bridge: SessionBridgeManager, id: string, delivery = "steer", type = "user") =>
  inbox(bridge, "enqueued", id, { item: { type, delivery } })
const textOf = (parts: any[]) => parts.filter((p) => p.type === "text-delta").map((p) => p.delta).join("")
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))
async function until(cond: () => boolean) {
  for (const start = Date.now(); !cond(); await sleep(5)) if (Date.now() - start > 3000) throw new Error("timed out")
}

describe("messages behind an OpenCode tool result", () => {
  const questionHistory = (call: any, output: any) => [
    user("start"),
    { role: "assistant", content: [{ type: "tool-call", toolCallId: call.toolCallId, toolName: "question", input: {} }], providerOptions: acp },
    { role: "tool", content: [{ type: "tool-result", toolCallId: call.toolCallId, toolName: "question", output }] },
  ]
  const answer = (value: string) => ({
    type: "text",
    value: `User has answered your questions: "Red or blue?"="${value}". You can now continue with the user's answers in mind.`,
  })

  test.each([
    ["answered", answer("Red"), { action: "accept", content: { q1: "1" } }],
    ["skipped", answer("Unanswered"), { action: "cancel" }],
  ])("reach agy after the question was %s", async (_, output, expected) => {
    const { agy, bridge } = makeAgy()
    const send = makeClient(bridge)
    const first = await send([user("start")])
    const asked = agy.ask()
    const call = (await first.done).find((p) => p.type === "tool-call" && p.toolName === "question")

    const second = await send([...questionHistory(call, output), user("also do this")])
    expect(await asked).toEqual(expected as any)
    // agy still refuses until it has processed the answer.
    await until(() => agy.refused.length > 0)
    agy.refuseWith = undefined
    await until(() => agy.received.length === 2)
    expect(agy.received).toEqual(["start", "also do this"])

    // The first request has settled, but the turn goes on until the steered one does.
    await sleep(20)
    expect(second.parts.some((p) => p.type === "finish")).toBe(false)
    agy.text("done both")
    agy.end()
    expect(textOf(await second.done)).toBe("done both")
    expect(second.parts.at(-1).finishReason.unified).toBe("stop")
    expect(bridge.getState(SESSION).busy).toBe(false)
  })

  test("start a new prompt when agy finished right after the answer", async () => {
    const { agy, bridge } = makeAgy()
    const send = makeClient(bridge)
    const first = await send([user("start")])
    void agy.ask()
    const call = (await first.done).find((p) => p.type === "tool-call" && p.toolName === "question")
    const second = await send([...questionHistory(call, answer("Unanswered")), user("also do this")])
    await until(() => agy.refused.length > 0)
    agy.end()
    await until(() => agy.received.length === 2)
    agy.text("ok")
    agy.end()
    expect(textOf(await second.done)).toBe("ok")
  })

  test("go out with the next prompt when the user stops before agy took them", async () => {
    const { agy, bridge } = makeAgy()
    const send = makeClient(bridge)
    const first = await send([user("start")])
    void agy.ask()
    const call = (await first.done).find((p) => p.type === "tool-call" && p.toolName === "question")
    const history = [...questionHistory(call, answer("Red")), user("also do this")]
    const second = await send(history)
    await until(() => agy.refused.length > 0)
    await bridge.handleInterrupt(SESSION, "Interrupted by user")
    await second.done
    agy.refuseWith = undefined
    const third = await send([...history, user("and this")])
    await until(() => agy.received.length === 2)
    expect(agy.received[1]).toBe("also do this|and this")
    agy.end()
    await third.done
  })

  test("media that OpenCode moves out of a tool result is not a user message", async () => {
    const { agy, bridge } = makeAgy()
    const send = makeClient(bridge)
    const first = await send([user("start")])
    const asked = agy.ask()
    const call = (await first.done).find((p) => p.type === "tool-call" && p.toolName === "question")
    const second = await send([
      ...questionHistory(call, answer("Red")),
      { role: "user", content: [
        { type: "text", text: "Attached media from tool result:" },
        { type: "file", mediaType: "image/png", data: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ" },
      ] },
    ])
    await asked
    await sleep(30)
    agy.end()
    await second.done
    expect(agy.received).toEqual(["start"])
    expect(agy.refused).toEqual([])
  })
})

describe("messages while agy runs its own tools", () => {
  test("are delivered after the running tools, in the same agy turn", async () => {
    const { agy, bridge } = makeAgy()
    const send = makeClient(bridge)
    const first = await send([user("start")])
    agy.tool("one", "in_progress")
    agy.tool("two", "in_progress")
    enqueue(bridge, "msg_1")
    agy.tool("one", "completed")
    await sleep(10)
    expect(first.parts.some((p) => p.type === "finish")).toBe(false)
    agy.tool("two", "completed")
    await first.done
    expect(first.parts.filter((p) => p.type === "tool-result").map((p) => p.toolCallId)).toEqual(["one", "two"])
    expect(first.parts.at(-1)).toMatchObject({ type: "finish", finishReason: { unified: "stop" } })
    expect(agy.busy).toBe(true)

    // Output between the two OpenCode steps is kept.
    agy.text("meanwhile ")
    inbox(bridge, "delivered", "msg_1")
    const second = await send([user("start"), assistant("ran tools"), user("skip the rest")])
    await until(() => agy.received.length === 2)
    expect(agy.received[1]).toBe("skip the rest")
    agy.tool("three", "in_progress")
    agy.tool("three", "completed")
    agy.text("done")
    agy.end()
    await second.done
    expect(textOf(second.parts)).toBe("meanwhile done")
    expect(second.parts.filter((p) => p.type === "finish")).toHaveLength(1)
    expect(agy.cancels).toBe(0)
    expect(bridge.getState(SESSION).busy).toBe(false)
  })

  test("are sent as a new prompt when agy finishes between the steps", async () => {
    const { agy, bridge } = makeAgy()
    const send = makeClient(bridge)
    const first = await send([user("start")])
    agy.tool("one", "in_progress")
    enqueue(bridge, "msg_1")
    agy.tool("one", "completed")
    await first.done
    agy.text("first answer ")
    agy.end()
    await sleep(10)
    const second = await send([user("start"), assistant("ran tools"), user("more")])
    await until(() => agy.received.length === 2)
    agy.text("second answer")
    agy.end()
    expect(textOf(await second.done)).toBe("first answer second answer")
  })

  test("wait for the end of the turn when queued or withdrawn", async () => {
    const { agy, bridge } = makeAgy()
    const send = makeClient(bridge)
    const first = await send([user("start")])
    enqueue(bridge, "msg_queue", "queue")
    enqueue(bridge, "msg_gone")
    inbox(bridge, "cancelled", "msg_gone")
    enqueue(bridge, "msg_later")
    inbox(bridge, "delivery.changed", "msg_later", { delivery: "queue" })
    enqueue(bridge, "msg_compact", "steer", "compaction")
    agy.tool("one", "in_progress")
    agy.tool("one", "completed")
    await sleep(10)
    expect(first.parts.some((p) => p.type === "finish")).toBe(false)
    // Turned into a steer message by the user.
    inbox(bridge, "delivery.changed", "msg_queue", { delivery: "steer" })
    agy.tool("two", "in_progress")
    agy.tool("two", "completed")
    await first.done
    expect(first.parts.filter((p) => p.type === "tool-result")).toHaveLength(2)
  })

  test("keep their order while agy refuses them", async () => {
    const { agy, bridge } = makeAgy()
    const send = makeClient(bridge)
    const first = await send([user("start")])
    agy.tool("one", "in_progress")
    enqueue(bridge, "msg_1")
    agy.tool("one", "completed")
    await first.done
    inbox(bridge, "delivered", "msg_1")
    agy.refuseWith = WAITING
    const second = await send([user("start"), assistant("a"), user("m1")])
    await until(() => agy.refused.length > 0)
    agy.tool("two", "in_progress")
    enqueue(bridge, "msg_2")
    agy.tool("two", "completed")
    await second.done
    inbox(bridge, "delivered", "msg_2")
    const third = await send([user("start"), assistant("a"), user("m1"), assistant("b"), user("m2")])
    agy.refuseWith = undefined
    await until(() => agy.received.length === 3)
    expect(agy.received).toEqual(["start", "m1", "m2"])
    await sleep(20)
    expect(third.parts.some((p) => p.type === "finish")).toBe(false)
    agy.end()
    await third.done
  })

  test("go out after the turn when agy cannot steer", async () => {
    const { agy, bridge } = makeAgy()
    const send = makeClient(bridge)
    const first = await send([user("start")])
    agy.tool("one", "in_progress")
    enqueue(bridge, "msg_1")
    agy.tool("one", "completed")
    await first.done
    agy.refuseWith = "A prompt is already in progress"
    const second = await send([user("start"), assistant("a"), user("m1")])
    await until(() => agy.refused.length === 1)
    await sleep(300)
    expect(agy.refused).toHaveLength(1)
    agy.end()
    await until(() => agy.received.length === 2)
    agy.end()
    await second.done
    expect(agy.received).toEqual(["start", "m1"])
  })

  test("stop agy when OpenCode never delivers them", async () => {
    const { agy, bridge } = makeAgy()
    const send = makeClient(bridge)
    const first = await send([user("start")])
    await bridge.stopYieldedTurn(SESSION)
    expect(agy.cancels).toBe(0)
    agy.tool("one", "in_progress")
    enqueue(bridge, "msg_1")
    agy.tool("one", "completed")
    await first.done
    await bridge.stopYieldedTurn(SESSION)
    expect(agy.cancels).toBe(1)
    expect(bridge.getState(SESSION).busy).toBe(false)
  })
})

test("messages that arrive together at the end of a turn all reach agy", async () => {
  const { agy, bridge } = makeAgy()
  const send = makeClient(bridge)
  const first = await send([user("start")])
  agy.text("ok")
  agy.end()
  await first.done
  const second = await send([user("start"), assistant("ok"), user("m1"), user("m2")])
  await until(() => agy.received.length === 2)
  expect(agy.received[1]).toBe("m1|m2")
  agy.end()
  await second.done
})

test("only messages agy has not seen count as unsent", () => {
  const texts = (prompt: any[], sent: number) => unsentUserInputs(prompt, sent).map((m: any) => m.content[0].text)
  expect(texts([user("a"), user("b")], 1)).toEqual(["b"])
  expect(texts([user("a"), assistant("x"), user("b"), user("c")], 1)).toEqual(["b", "c"])
  expect(texts([user("a"), assistant("x")], 1)).toEqual([])
  // Compaction or undo shortened the history.
  expect(texts([user("summary"), assistant("x"), user("b")], 7)).toEqual(["b"])
})

test("the plugin follows inbox events and stops a yielded turn on a model switch", async () => {
  const hooks: Array<{ name: string; fn: (input: any) => any }> = []
  const seen: string[] = []
  const stopped: string[] = []
  const original = {
    inbox: SessionBridgeManager.prototype.handleInboxEvent,
    stop: SessionBridgeManager.prototype.stopYieldedTurn,
    has: SessionBridgeManager.prototype.hasSession,
  }
  SessionBridgeManager.prototype.handleInboxEvent = (event: any) => void seen.push(event.type)
  SessionBridgeManager.prototype.stopYieldedTurn = async (id: string) => void stopped.push(id)
  SessionBridgeManager.prototype.hasSession = () => true
  const events = [
    { type: "session.inbox.enqueued", data: { sessionID: "s1", inboxID: "m", item: { type: "user", delivery: "steer" } } },
    { type: "session.execution.succeeded", data: { sessionID: "s1" } },
  ]
  const base = makeCtx()
  const ctx: any = {
    ...base,
    session: { ...base.session, context: () => Effect.succeed([]), hook: (name: string, fn: any) => (hooks.push({ name, fn }), Effect.void) },
    provider: { transform: () => Effect.void, reload: () => Effect.void },
    aisdk: { hook: () => Effect.void },
    rpc: { register: () => Effect.void },
    event: { subscribe: ({ types }: any) => Stream.fromIterable(events.filter((e) => types.includes(e.type))) },
  }
  try {
    await Effect.runPromise(
      Effect.scoped(
        Effect.gen(function* () {
          yield* (plugin as any).effect(ctx)
          yield* Effect.promise(() => until(() => seen.length === 1 && stopped.length === 1))
          const context = hooks.find((h) => h.name === "context")!.fn
          yield* context({ sessionID: "s2", model: { providerID: "openai", id: "x" }, messages: [], system: [], tools: {} })
        }),
      ),
    )
    expect(seen).toEqual(["session.inbox.enqueued"])
    expect(stopped).toEqual(["s1", "s2"])
  } finally {
    SessionBridgeManager.prototype.handleInboxEvent = original.inbox
    SessionBridgeManager.prototype.stopYieldedTurn = original.stop
    SessionBridgeManager.prototype.hasSession = original.has
  }
})
