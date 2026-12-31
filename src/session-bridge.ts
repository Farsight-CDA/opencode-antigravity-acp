import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3FinishReason,
  LanguageModelV3StreamPart,
  LanguageModelV3Usage,
} from "@ai-sdk/provider"
import type { Plugin } from "@opencode/plugin/effect"
import { Effect } from "effect"
import {
  AcpProcess,
  AgyNotFoundError,
  FALLBACK_MODELS,
  buildModelCatalog,
  discoverAcpModels,
  hasLiveModelCatalog,
  isStructuredQuotaError,
  resolveAcpModelTarget,
  type AcpContentBlock,
  type AcpDiscoveredModel,
  type AcpElicitationRequestParams,
  type AcpElicitationResponse,
  type AcpPermissionOutcome,
  type AcpPermissionRequestParams,
  type AcpProcessOptions,
  type AcpPromptResult,
  type AcpSessionUpdate,
} from "./acp-client.js"
import { logNativeTool } from "./debug-tools-log.js"
import {
  ACP_PROVIDER_ID,
  API_ERROR_ABORT_PATTERN,
  STREAMED_API_ERROR_PATTERN,
  buildTextOnlyHandoffPromptBlocks,
  buildThinAcpPromptBlocks,
  countUserInputs,
  extractToolResultsFromPrompt,
  findInterruptedTurn,
  hasUnseenNonAcpAssistantHistory,
  isSyntheticRestartAfterError,
  unsentUserInputs,
  userInputBlocks,
} from "./history-sanitizer.js"
import { McpRelayServer, type McpCallToolResult, type McpToolDescriptor } from "./mcp-relay.js"
import { mapNativeTool } from "./native-tool-map.js"
import { readAcpPreamble } from "./preamble.js"
import { MAX_INSTRUCTION_BYTES, renderSessionInstructions } from "./session-instructions.js"
import {
  elicitationToQuestions,
  parseQuestionToolAnswers,
  type OpenCodeQuestion,
} from "./question-bridge.js"

/** OpenCode's built-in tool that asks the user questions. */
const OPENCODE_QUESTION_TOOL = "question"

export type AcpMode = "auto" | "accept-edits" | "default" | "plan"

class PluginDisposedError extends Error {
  constructor() {
    super("Antigravity ACP plugin instance was disposed")
    this.name = "PluginDisposedError"
  }
}

/**
 * Thrown when an in-flight `ensureAcpSession` start is invalidated by a
 * concurrent `setCodeMode()` / `resetSession()` (mode flip or generation bump).
 * The stale proc is disposed without being installed; the caller retries once
 * with the current mode.
 */
class StaleAcpStartError extends Error {
  constructor() {
    super("ACP session start superseded by a mode change; retrying")
    this.name = "StaleAcpStartError"
  }
}

// OpenCode tools that agy has its own version of, so the Code Mode relay doesn't offer them twice.
const NATIVE_SHADOWED_TOOLS = new Set([
  "read",
  "write",
  "edit",
  "multiedit",
  "apply_patch",
  "patch",
  "bash",
  "shell",
  "grep",
  "glob",
  "ls",
  "list",
  // agy has search_web and read_url_content.
  "websearch",
  "webfetch",
  // agy loads skills itself. OpenCode's skill tool doesn't name any skills: OpenCode lists them in its system
  // prompt, which this plugin never sends to agy, so the relayed tool would be a tool without its list.
  "skill",
  // agy's own ask_question is bridged to this tool, so don't offer it twice.
  OPENCODE_QUESTION_TOOL,
])

function isOpenCodeRelayTool(name: string, input: unknown): boolean {
  return name.startsWith("mcp_oc_") ||
    (name === "call_mcp_tool" &&
      typeof input === "object" &&
      input !== null &&
      "ServerName" in input &&
      input.ServerName === "oc")
}

export interface SessionContextSnapshot {
  readonly systemText: string
  readonly agent: string
  readonly toolSignature: string
  readonly tools: Record<string, { readonly description: string; readonly input: any }>
  readonly mcpSafeToOriginal: Map<string, string>
  readonly mcpDescriptors: McpToolDescriptor[]
}

export interface SessionPublicState {
  readonly sessionID: string
  readonly mode: AcpMode
  readonly codeModeEnabled: boolean
  readonly starting: boolean
  readonly acpSessionId: string | null
  readonly connected: boolean
  readonly busy: boolean
  readonly modelCount: number
  readonly relayedToolCount: number
  readonly lastError: string | null
  readonly cooldownUntil: number | null
}

interface PendingMcpCall {
  readonly toolCallId: string
  readonly mcpName: string
  readonly openCodeToolName: string
  readonly args: unknown
  emittedToOpenCode: boolean
  resolved: boolean
  readonly resolve: (res: McpCallToolResult) => void
  abortCleanup?: () => void
  readonly userQuestion?: boolean
  /** agy's own pending ask_question call, closed when the question is shown. */
  readonly nativeToolCallId?: string
  /**
   * Question relayed to OpenCode while agy's own ask_question call could not
   * be identified: flush even if other native tools are still open, so the
   * user is actually asked instead of the turn hanging.
   */
  readonly bypassNativeTools?: boolean
}

interface ActiveTurn {
  controller?: ReadableStreamDefaultController<LanguageModelV3StreamPart>
  controllerCleanup?: () => void
  readonly bufferedParts: LanguageModelV3StreamPart[]
  openTextId?: string
  openReasoningId?: string
  partSeq: number
  readonly activeNativeTools: Map<string, string>
  /** Searchable title/name/input of native tool calls, to find agy's ask_question call. */
  nativeToolText?: Map<string, string>
  readonly relayedUpdateIds: Set<string>
  readonly pendingMcpCalls: Map<string, PendingMcpCall>
  readonly dispatchedCallIds: Set<string>
  flushTimer?: ReturnType<typeof setTimeout>
  promptSettled: boolean
  abortedOnApiError?: boolean
  promptResult?: AcpPromptResult
  contextUsage?: ContextUsage
  promptError?: Error
  /** The OpenCode step ended early so a waiting user message can be delivered; agy keeps working on the turn. */
  yielded?: boolean
  /** Sends user messages into the running agy turn. */
  steer?: (blocks: readonly AcpContentBlock[], userInputs: number) => void
}

interface BridgeSession {
  readonly sessionID: string
  cwd: string
  mode: AcpMode
  codeModeEnabled: boolean
  acpSessionId?: string
  proc?: AcpProcess
  lastModelId?: string
  lastModeApplied?: AcpMode
  lastError: string | null
  lastTitleSent?: string
  /** A title lookup/update is running: later suggestions are dropped so they cannot race it. */
  titleUpdating?: boolean
  contextSnapshot?: SessionContextSnapshot
  activeTurn?: ActiveTurn
  compacting?: Promise<string>
  compactReply?: string
  startLock?: Promise<void>
  /** Bumped by resetSession to invalidate in-flight ensureAcpSession starts. */
  startGeneration: number
  /**
   * Settles when the latest resetSession cleanup (including runStorageRemove)
   * finishes. Joiners and stale-start retries await it before reading storage
   * or spawning, so a replacement session never resumes a half-torn-down id.
   */
  resetLock?: Promise<void>
  /**
   * Set when a fresh `agy acp` session is installed while the OpenCode thread
   * already has prior turns (e.g. resume failed during a background warm).
   * Consumed by the next real turn, which restores context via text handoff.
   */
  pendingFreshHandoff?: boolean
  /** Warming can create a session before its first prompt is dispatched. */
  pendingPreambleSessionId?: string
  /**
   * Settles when the latest `proc.prompt()` so a follow-up turn can wait for a
   * cancelled prompt to settle server-side before sending a new prompt on
   * the same live proc. Never rejects; cleared on settle.
   */
  settlingPrompt?: Promise<void>
  /** Undelivered OpenCode user messages by inbox ID. "steer" ones wait for the next step, "queue" ones for the next turn. */
  readonly inbox: Map<string, "steer" | "queue">
  /** User message count of the last OpenCode prompt that reached agy, to tell which messages are new. */
  sentUserInputs?: number
  /** Foreground reservations held by live doStream turns (excluded from idle LRU). */
  foregroundCount?: number
  /**
   * Signature of the MCP tool set actually served to `acpSessionId` at
   * session/new time (`agy acp` fetches `tools/list` once and caches it).
   * Compared against the live snapshot in `ensureAcpSession` so a warmed
   * empty-list session (or a mid-session tool change) forces a fresh ACP
   * session instead of reusing a stale 0-tool id.
   */
  acpToolsSignature?: string
  /** Client instructions that `acpSessionId` was last created or resumed with. */
  acpInstructions?: string
  /** Entry keys already reported as too large, so the warning isn't repeated every turn. */
  skippedInstructions?: string
  /** OpenCode tool calls whose results went to agy in the last step. */
  deliveredCalls?: ReadonlySet<string>
  /** When `proc` was first seen idle since its last use. */
  idleSince?: number
}

interface WarmSpare {
  proc: AcpProcess
  cwd: string
  holder: { owner?: BridgeSession }
}

const STORAGE_KEY_PREFIX = "antigravity-acp:session:"
const PREAMBLE_STORAGE_KEY_PREFIX = "antigravity-acp:preamble:"
const COOLDOWN_STORAGE_KEY = "antigravity-acp:cooldown"
const MODEL_CATALOG_STORAGE_KEY = "antigravity-acp:model-catalog:v1"
const MODEL_CATALOG_TTL_MS = 6 * 60 * 60 * 1000
// OpenCode's placeholder title: absent, or exactly "New session - <ISO time>" / "Child session - <ISO time>".
const DEFAULT_SESSION_TITLE_RE =
  /^(New session|Child session) - \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/

function isDefaultSessionTitle(title: unknown): boolean {
  return title === undefined || (typeof title === "string" && DEFAULT_SESSION_TITLE_RE.test(title))
}

// `session/resume` may fall back to `session/new` only when the stored session itself is the problem: unknown
// session (-32002) or unsupported method (-32601) per the ACP error codes, or the -32603 "Failed to read session"
// that `agy acp` 1.5.25 answers for a stored session it cannot read. Auth (-32000), quota, timeouts, process exits
// and other internal errors say nothing about the stored session and must not start a new conversation.
function mayFallBackToNewSession(err: unknown): boolean {
  if (isStructuredQuotaError(err)) return false
  const e = err as { acpCode?: unknown; message?: unknown } | null | undefined
  if (e?.acpCode === -32002 || e?.acpCode === -32601) return true
  return e?.acpCode === -32603 && typeof e.message === "string" && /failed to read session/i.test(e.message)
}

/**
 * Thrown when `session/resume` fails for a reason that is not about the stored session. It is turned into a local
 * status message instead of a rejected stream, because OpenCode Core retries a failed model call.
 */
class AcpResumeFailedError extends Error {
  constructor(cause: unknown) {
    super(cause instanceof Error ? cause.message : String(cause))
    this.name = "AcpResumeFailedError"
  }
}

/**
 * Upper bound on idle pre-warmed sessions. Clicking across many sessions must
 * not accumulate unbounded `agy acp` children; the LRU victim is torn down via
 * resetSession (never a session with an active turn or an in-flight start).
 */
const MAX_IDLE_WARMED_SESSIONS = 2

/**
 * An idle `agy acp` keeps several hundred MB, so it is stopped after this time. The next turn starts a new one and
 * resumes the stored conversation, which takes about a second.
 */
const IDLE_PROC_TIMEOUT_MS = 30 * 60_000
const IDLE_CHECK_INTERVAL_MS = 60_000

export type QuotaBucket = "claude-gpt" | "gemini" | "other"

type CooldownBucket = QuotaBucket | "global"

const COOLDOWN_BUCKETS: readonly CooldownBucket[] = ["global", "claude-gpt", "gemini", "other"]

/**
 * Upper bound for waiting on a previously cancelled ACP prompt to settle
 * server-side before a follow-up turn sends a new prompt on the same live
 * proc. If it hangs, the proc is torn down so the replacement starts clean.
 */
const SETTLING_PROMPT_TIMEOUT_MS = 2000

/** agy refuses to steer a turn that is waiting for the user, and accepts it as soon as that answer is in. */
const STEER_WAITING_PATTERN = /waiting for a permission or question answer/i
const STEER_RETRY_MS = 200

/** The turn ended before agy took a steered message. */
class SteerUndeliveredError extends Error {}

/**
 * Maps a model ID to its upstream quota pool. Claude & GPT models share one
 * pool, Gemini & Orchestrator models share another, everything else is "other".
 */
export function quotaBucketForModel(modelID: string): QuotaBucket {
  const id = (modelID ?? "").toLowerCase()
  if (id.includes("claude") || id.includes("gpt")) return "claude-gpt"
  if (id.includes("gemini") || id.includes("orchestrator")) return "gemini"
  return "other"
}

/**
 * Fatal/auth-level errors trip the "global" cooldown (all models blocked).
 * Everything else reaching the breaker is pool quota exhaustion.
 */
function isGlobalBreakerError(message: string): boolean {
  return /\(code 403\)|PERMISSION_DENIED/i.test(message)
}

let sharedCatalog: readonly AcpDiscoveredModel[] | undefined
let sharedCatalogUpdatedAt = 0
let sharedDiscoveryPromise: Promise<readonly AcpDiscoveredModel[]> | undefined

export function resetSharedCatalogForTests(): void {
  sharedCatalog = undefined
  sharedCatalogUpdatedAt = 0
  sharedDiscoveryPromise = undefined
}

function isValidCatalog(raw: unknown): raw is readonly AcpDiscoveredModel[] {
  if (!Array.isArray(raw) || raw.length === 0) return false
  return raw.every(
    (item) =>
      item &&
      typeof item === "object" &&
      typeof (item as any).id === "string" &&
      typeof (item as any).name === "string" &&
      typeof (item as any).defaultAcpModelId === "string" &&
      Array.isArray((item as any).variants),
  )
}

function normalizeCatalog(models: readonly AcpDiscoveredModel[]): readonly AcpDiscoveredModel[] {
  return models.map((m) => ({
    ...m,
    family: m.family || m.id,
  }))
}

function catalogSignature(models: readonly AcpDiscoveredModel[]): string {
  return JSON.stringify(models.map((m) => [m.id, m.name, m.family, m.defaultAcpModelId, m.variants]))
}

function usageCounters(raw?: AcpPromptResult["usage"]) {
  const count = (n?: number) => typeof n === "number" && Number.isFinite(n) && n >= 0 ? n : undefined
  return {
    total: count(raw?.totalTokens ?? raw?.total_tokens),
    input: count(raw?.inputTokens ?? raw?.input_tokens),
    output: count(raw?.outputTokens ?? raw?.output_tokens),
    reasoning: count(raw?.thoughtTokens ?? raw?.thought_tokens),
    read: count(raw?.cachedReadTokens ?? raw?.cached_read_tokens),
    write: count(raw?.cachedWriteTokens ?? raw?.cached_write_tokens),
  }
}

interface ContextUsage {
  used: number
  cumulative?: ReturnType<typeof usageCounters>
  previous?: ReturnType<typeof usageCounters>
}

function buildUsage(raw?: AcpPromptResult["usage"], context?: ContextUsage): LanguageModelV3Usage {
  const usage = context?.cumulative ?? usageCounters(raw)
  const prior = context?.previous
  // agy reports cumulative counters after each internal call. Only subtract consecutive
  // snapshots when the difference matches the entire current window (including output).
  const base =
    usage.total !== undefined && prior?.total !== undefined && usage.total - prior.total === context?.used
      ? prior
      : undefined
  const delta = (key: "output" | "reasoning" | "read" | "write", max = Infinity) => {
    const current = usage[key]
    const previous = base?.[key] ?? 0
    return current === undefined || current < previous ? undefined : Math.min(current - previous, max)
  }
  // OpenCode adds output back to input when estimating context. Without a live reading,
  // prefer the reported total: agy can report cache reads separately from inputTokens.
  const window = context?.used ?? usage.total
  const outputTotal = delta("output", window)
  const reasoning = delta("reasoning", outputTotal)
  const inputTotal =
    window !== undefined
      ? window - (outputTotal ?? 0)
      : usage.input === undefined
        ? undefined
        : usage.input + (usage.read ?? 0) + (usage.write ?? 0)
  const cacheRead = delta("read", inputTotal)
  const cacheWrite = delta("write", inputTotal === undefined ? undefined : inputTotal - (cacheRead ?? 0))
  const noCache = inputTotal === undefined ? undefined : inputTotal - (cacheRead ?? 0) - (cacheWrite ?? 0)
  const text = outputTotal === undefined ? undefined : outputTotal - (reasoning ?? 0)
  return {
    inputTokens: { total: inputTotal, noCache, cacheRead, cacheWrite },
    outputTokens: { total: outputTotal, text, reasoning },
  }
}

function sanitizeMcpToolName(name: string, used: Set<string>): string {
  let base = name.replace(/[^a-zA-Z0-9_-]/g, "_")
  if (!base) base = "tool"
  let candidate = base
  let n = 2
  while (used.has(candidate)) {
    candidate = `${base}_${n++}`
  }
  used.add(candidate)
  return candidate
}

function enrichMcpToolDescription(toolName: string, rawDescription: string): string {
  const base = rawDescription.trim() || `OpenCode tool: ${toolName}`
  if (toolName === "subagent") {
    return `${base}\n\nOpenCode agents include "explore" (read-only search/review), "general", "build", and "plan". Optional \`model\` uses "<provider>/<modelID>" (run \`opencode models\` only if you need to look up an exact model ID).`
  }
  if (toolName === "execute") {
    return `${base}\n\nOpenCode Code Mode JavaScript runtime: call \`await tools.<namespace>.<tool>(...)\` or \`await search({ query })\` to inspect hidden MCP and workspace tool namespaces.`
  }
  return base
}

function buildDescriptors(
  tools: Record<string, { readonly description: string; readonly input: any }>,
  includeNativeShadowed: boolean,
): { mcpDescriptors: McpToolDescriptor[]; mcpSafeToOriginal: Map<string, string> } {
  const used = new Set<string>()
  const mcpSafeToOriginal = new Map<string, string>()
  const mcpDescriptors: McpToolDescriptor[] = []

  for (const [toolName, info] of Object.entries(tools)) {
    if (toolName === ACP_PROVIDER_ID) continue
    if (!includeNativeShadowed && NATIVE_SHADOWED_TOOLS.has(toolName)) continue
    const safeName = sanitizeMcpToolName(toolName, used)
    mcpSafeToOriginal.set(safeName, toolName)
    mcpDescriptors.push({
      name: safeName,
      description: enrichMcpToolDescription(toolName, info.description || ""),
      inputSchema: info.input,
    })
  }
  return { mcpDescriptors, mcpSafeToOriginal }
}

/**
 * Signature of the MCP tool set that `agy acp` actually sees for a session
 * (`tools/list` is fetched once at session/new and cached per acpSessionId).
 * Pure ACP is a constant; Code Mode fingerprints the live snapshot so a
 * warmed empty-list session or a mid-session tool change is detectable.
 */
function acpToolsSignatureFor(s: BridgeSession): string {
  if (!s.codeModeEnabled) return "pure"
  const snap = s.contextSnapshot
  if (!snap) return "code:__missing__"
  return `code:${snap.toolSignature}`
}

function extractToolContentText(update: AcpSessionUpdate): unknown {
  if (update.rawOutput !== undefined) return update.rawOutput
  if (Array.isArray(update.content)) {
    const texts: string[] = []
    for (const block of update.content as any[]) {
      if (block?.type === "text" && typeof block.text === "string") texts.push(block.text)
      else if (block?.content?.type === "text" && typeof block.content.text === "string") {
        texts.push(block.content.text)
      } else {
        texts.push(JSON.stringify(block))
      }
    }
    if (texts.length > 0) return texts.join("\n")
  }
  return { status: update.status ?? "completed", title: update.title }
}

export class SessionBridgeManager {
  readonly mcpRelay: McpRelayServer
  private sessions = new Map<string, BridgeSession>()
  private catalog: readonly AcpDiscoveredModel[] = FALLBACK_MODELS
  private onStateChanged?: (sessionID: string) => void
  private onCatalogChanged?: () => void
  private discoverModelsFn: (cwd: string) => Promise<readonly AcpDiscoveredModel[]>
  private createProcFn: (options: AcpProcessOptions) => AcpProcess
  private cooldownsByBucket = new Map<CooldownBucket, { until: number; reason: string }>()
  private cooldownLoadPromise?: Promise<void> | null
  private disposed = false
  private activeProcs = new Set<AcpProcess>()
  private intentionallyDisposed = new WeakSet<AcpProcess>()
  private warmSpare?: WarmSpare
  private warmSpareLock?: Promise<void>
  /**
   * OpenCode session IDs whose proc was installed by a background warm and
   * which have not run a real turn yet (LRU order, oldest first). Bounded by
   * MAX_IDLE_WARMED_SESSIONS so clicking across sessions can't accumulate
   * unbounded idle `agy acp` children.
   */
  private warmedIdleSessions: string[] = []
  private readonly readPreamble: typeof readAcpPreamble
  private readonly idleCheck: ReturnType<typeof setInterval>

  constructor(
    private readonly ctx: Plugin.Context,
    private readonly defaultCwd: string,
    onStateChanged?: (sessionID: string) => void,
    options?: {
      readonly onCatalogChanged?: () => void
      readonly discoverModels?: (cwd: string) => Promise<readonly AcpDiscoveredModel[]>
      /** Injectable proc factory for tests; defaults to real `AcpProcess`. */
      readonly createProc?: (options: AcpProcessOptions) => AcpProcess
      readonly readPreamble?: typeof readAcpPreamble
    },
  ) {
    this.onStateChanged = onStateChanged
    this.onCatalogChanged = options?.onCatalogChanged
    this.discoverModelsFn = options?.discoverModels ?? ((cwd) => discoverAcpModels(cwd))
    this.createProcFn = options?.createProc ?? ((opts) => new AcpProcess(opts))
    this.readPreamble = options?.readPreamble ?? readAcpPreamble
    if (sharedCatalog && sharedCatalog.length > 0) {
      this.catalog = sharedCatalog
    }
    this.mcpRelay = new McpRelayServer({
      getTools: (sessionID) => {
        const s = this.sessions.get(sessionID)
        return s?.contextSnapshot?.mcpDescriptors ?? []
      },
      callTool: (sessionID, toolName, args, signal) =>
        this.handleIncomingMcpCall(sessionID, toolName, args, signal),
    })
    this.idleCheck = setInterval(() => this.stopIdleProcs(), IDLE_CHECK_INTERVAL_MS)
    this.idleCheck.unref?.()
  }

  async start(): Promise<void> {
    // Lazy: only start the loopback relay when at least one session has
    // Code Mode enabled. Pure ACP opt-out sessions never need it.
    for (const s of this.sessions.values()) {
      if (s.codeModeEnabled) {
        await this.mcpRelay.start()
        return
      }
    }
  }

  getModels(): readonly AcpDiscoveredModel[] {
    return this.catalog
  }

  async loadCachedModels(): Promise<{ readonly stale: boolean; readonly changed: boolean }> {
    if (sharedCatalog && sharedCatalog.length > 0) {
      const prevSig = catalogSignature(this.catalog)
      this.catalog = sharedCatalog
      return {
        stale: Date.now() - sharedCatalogUpdatedAt > MODEL_CATALOG_TTL_MS,
        changed: prevSig !== catalogSignature(sharedCatalog),
      }
    }

    try {
      const raw = (await Effect.runPromise(
        this.ctx.storage.get(MODEL_CATALOG_STORAGE_KEY),
      )) as { readonly updatedAt?: unknown; readonly models?: unknown } | undefined
      if (raw && typeof raw === "object" && isValidCatalog(raw.models)) {
        const normalized = normalizeCatalog(raw.models)
        const updatedAt = typeof raw.updatedAt === "number" ? raw.updatedAt : 0
        const prevSig = catalogSignature(this.catalog)
        sharedCatalog = normalized
        sharedCatalogUpdatedAt = updatedAt
        this.catalog = normalized
        return {
          stale: Date.now() - updatedAt > MODEL_CATALOG_TTL_MS,
          changed: prevSig !== catalogSignature(normalized),
        }
      }
    } catch {}

    return { stale: true, changed: false }
  }

  private async persistCatalog(
    models: readonly AcpDiscoveredModel[],
    updatedAt: number,
  ): Promise<void> {
    try {
      await Effect.runPromise(
        this.ctx.storage.set(MODEL_CATALOG_STORAGE_KEY, {
          version: 1,
          updatedAt,
          models: models as unknown as any,
        }),
      )
    } catch {}
  }

  async refreshModels(options?: {
    readonly force?: boolean
  }): Promise<{ readonly models: readonly AcpDiscoveredModel[]; readonly changed: boolean }> {
    if (
      !options?.force &&
      sharedCatalog &&
      sharedCatalog.length > 0 &&
      Date.now() - sharedCatalogUpdatedAt <= MODEL_CATALOG_TTL_MS
    ) {
      const changed = catalogSignature(this.catalog) !== catalogSignature(sharedCatalog)
      this.catalog = sharedCatalog
      return { models: this.catalog, changed }
    }

    if (!sharedDiscoveryPromise) {
      sharedDiscoveryPromise = (async () => {
        const discovered = await this.discoverModelsFn(this.defaultCwd)
        const normalized = normalizeCatalog(discovered)
        if (normalized.length > 0) {
          const updatedAt = Date.now()
          sharedCatalog = normalized
          sharedCatalogUpdatedAt = updatedAt
          await this.persistCatalog(normalized, updatedAt)
        }
        return normalized
      })().finally(() => {
        sharedDiscoveryPromise = undefined
      })
    }

    const normalized = await sharedDiscoveryPromise
    if (normalized.length === 0) {
      return { models: this.catalog, changed: false }
    }

    const prevSig = catalogSignature(this.catalog)
    this.catalog = normalized
    const changed = prevSig !== catalogSignature(normalized)
    return { models: normalized, changed }
  }

  async refreshModelsInBackground(): Promise<boolean> {
    try {
      const { changed } = await this.refreshModels({ force: false })
      if (!this.disposed && changed) {
        this.onCatalogChanged?.()
      }
      return changed
    } catch {
      return false
    }
  }

  hasSession(sessionID: string): boolean {
    return this.sessions.has(sessionID)
  }

  /**
   * Loads persisted per-bucket cooldowns once and shares the in-flight read:
   * concurrent callers await the same promise, so nobody proceeds on a
   * half-hydrated map and the storage read happens exactly once.
   */
  private loadPersistedCooldown(): Promise<void> {
    if (!this.cooldownLoadPromise) {
      this.cooldownLoadPromise = (async () => {
        const read = async (key: string): Promise<unknown> => {
          try {
            return await Effect.runPromise(this.ctx.storage.get(key))
          } catch {
            return undefined
          }
        }
        const applyRecord = (bucket: CooldownBucket, val: unknown) => {
          if (val && typeof val === "object") {
            const { until, reason } = val as { readonly until?: unknown; readonly reason?: unknown }
            if (typeof until === "number" && until > Date.now()) {
              const cur = this.cooldownsByBucket.get(bucket)
              if (!cur || until > cur.until) {
                this.cooldownsByBucket.set(bucket, {
                  until,
                  reason: typeof reason === "string" ? reason : "upstream error",
                })
              }
            }
          }
        }
        // Legacy single-key shape (pre-bucket) migrates into the global bucket.
        applyRecord("global", await read(COOLDOWN_STORAGE_KEY))
        for (const bucket of COOLDOWN_BUCKETS) {
          applyRecord(bucket, await read(`${COOLDOWN_STORAGE_KEY}:${bucket}`))
        }
      })()
    }
    return this.cooldownLoadPromise
  }

  private persistCooldownForBucket(bucket: CooldownBucket, until: number, reason: string): void {
    try {
      Effect.runFork(
        this.ctx.storage
          .set(`${COOLDOWN_STORAGE_KEY}:${bucket}`, { until, reason })
          .pipe(Effect.catch(() => Effect.void)),
      )
    } catch {}
  }

  private tripCircuitBreaker(
    reason: string,
    bucket: CooldownBucket = "global",
  ): { until: number; reason: string } {
    const until = Date.now() + 60_000
    const trimmed = reason.trim().slice(0, 180)
    this.cooldownsByBucket.set(bucket, { until, reason: trimmed })
    this.persistCooldownForBucket(bucket, until, trimmed)
    return { until, reason: trimmed }
  }

  /** Effective cooldown for a model: the global breaker wins, else its quota pool. */
  private cooldownForModel(modelID: string): { until: number; reason: string } | undefined {
    const now = Date.now()
    const g = this.cooldownsByBucket.get("global")
    if (g && g.until > now) return g
    const b = this.cooldownsByBucket.get(quotaBucketForModel(modelID))
    if (b && b.until > now) return b
    return undefined
  }

  private activeCooldownForSession(s: BridgeSession | undefined): { until: number; reason: string } | undefined {
    const now = Date.now()
    const g = this.cooldownsByBucket.get("global")
    if (g && g.until > now) return g
    const bucket = s?.lastModelId ? quotaBucketForModel(s.lastModelId) : undefined
    if (bucket) {
      const b = this.cooldownsByBucket.get(bucket)
      if (b && b.until > now) return b
    }
    return undefined
  }

  private getOrCreateSession(sessionID: string): BridgeSession {
    let s = this.sessions.get(sessionID)
    if (!s) {
      s = {
        sessionID,
        cwd: this.defaultCwd,
        mode: "auto",
        codeModeEnabled: true,
        lastError: null,
        startGeneration: 0,
        inbox: new Map(),
      }
      this.sessions.set(sessionID, s)
    }
    return s
  }

  updateContextSnapshot(
    sessionID: string,
    input: {
      readonly systemText: string
      readonly agent: string
      readonly tools: Record<string, { readonly description: string; readonly input: any }>
    },
  ): void {
    const s = this.getOrCreateSession(sessionID)
    // Fingerprint keys AND descriptions AND schemas: a same-keyed tool whose
    // description or input schema changed must rebuild the descriptors.
    const toolSignature = Object.entries(input.tools)
      .map(([name, info]) => {
        let schema: string
        try {
          const stringified = JSON.stringify(info.input ?? null)
          schema = typeof stringified === "string" ? stringified : String(typeof info.input)
        } catch {
          schema = String(typeof info.input)
        }
        return `${name}\0${info.description ?? ""}\0${schema}`
      })
      .sort()
      .join("\0")
    const prev = s.contextSnapshot
    if (
      prev &&
      prev.systemText === input.systemText &&
      prev.agent === input.agent &&
      prev.toolSignature === toolSignature
    ) {
      return
    }
    const { mcpDescriptors, mcpSafeToOriginal } = s.codeModeEnabled
      ? buildDescriptors(input.tools, false)
      : { mcpDescriptors: [], mcpSafeToOriginal: new Map<string, string>() }
    s.contextSnapshot = {
      systemText: input.systemText,
      agent: input.agent,
      toolSignature,
      tools: input.tools,
      mcpDescriptors,
      mcpSafeToOriginal,
    }
  }

  isCircuitOpen(): boolean {
    const now = Date.now()
    for (const rec of this.cooldownsByBucket.values()) {
      if (rec.until > now) return true
    }
    return false
  }

  /**
   * Pre-warm `agy acp` in the background so the first real turn doesn't pay
   * a cold spawn. With a real session ID the session's own `ensureAcpSession`
   * runs (deduplicated via `s.startLock`); with an empty ID (unsaved new tab)
   * a spare initialized + authenticated proc is parked for the first real
   * `ses_...` session to claim. Never throws — the foreground turn surfaces
   * and retries any failure itself.
   *
   * Note: a warm may create the ACP session before `contextSnapshot` exists,
   * so `agy acp` caches an empty `tools/list`. The first real turn detects
   * the signature mismatch in `ensureAcpSession` and refreshes the session
   * on the same proc (no extra spawn) with the correct tools.
   */
  async warmSession(sessionID?: string): Promise<SessionPublicState> {
    if (this.disposed) return this.getState(sessionID ?? "")
    try {
      await this.loadPersistedCooldown()
    } catch {}
    if (this.isCircuitOpen()) return this.getState(sessionID ?? "")
    if (sessionID && sessionID.length > 0) {
      const s = this.getOrCreateSession(sessionID)
      s.idleSince = undefined
      if (!s.proc && !s.startLock && !s.compacting) {
        // Pre-warm in the background; a real turn joins via startLock or reuses the install.
        // No retry on stale: if a reset invalidates this warm, it stays torn
        // down (the foreground turn re-warms on demand) instead of eagerly
        // reinstalling behind the reset. markFreshHandoff arms the text-handoff
        // restore in case resume fails and the fresh session owns no history.
        void this.ensureAcpSession(s, { retryOnStale: false, markFreshHandoff: true })
          .then(() => this.trackWarmedIdle(sessionID))
          .catch(() => {})
      }
      return this.getState(sessionID)
    }
    void this.ensureWarmSpare().catch(() => {})
    return this.getState("")
  }

  private ensureWarmSpare(): Promise<void> {
    if (this.disposed) return Promise.resolve()
    const existing = this.warmSpare
    if (existing && !existing.proc.isClosed) return Promise.resolve()
    if (existing) this.warmSpare = undefined
    if (this.warmSpareLock) return this.warmSpareLock
    const p = (async () => {
      const holder: { owner?: BridgeSession } = {}
      const proc = this.createProcFn({
        cwd: this.defaultCwd,
        dangerouslySkipPermissions: false,
        onUpdate: (_sid, update) => {
          if (holder.owner) this.handleAcpUpdate(holder.owner, update)
        },
        onPermissionRequest: (params) =>
          holder.owner
            ? this.handlePermissionRequest(holder.owner, params)
            : Promise.resolve({ outcome: "cancelled" as const }),
        onElicitation: (params) =>
          holder.owner
            ? this.handleElicitation(holder.owner, params)
            : Promise.resolve({ action: "decline" as const }),
        onExit: (code, signal, tail) => {
          this.activeProcs.delete(proc)
          const owner = holder.owner
          if (owner && owner.proc === proc) {
            // Claimed and installed: standard session cleanup. Otherwise the
            // spare was superseded before install — just drop the slot.
            this.handleProcExit(owner, proc, code, signal, tail)
          } else if (this.warmSpare?.proc === proc) {
            this.warmSpare = undefined
          }
        },
      })
      this.activeProcs.add(proc)
      try {
        await proc.initialize()
        if (this.disposed) throw new PluginDisposedError()
        try {
          await proc.authenticate()
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err)
          if (!/already (authenticated|logged in|signed in)/i.test(msg)) throw err
        }
        if (this.disposed) throw new PluginDisposedError()
        if (proc.isClosed) throw new Error("warmed agy acp closed before use")
        this.warmSpare = { proc, cwd: this.defaultCwd, holder }
      } catch {
        this.activeProcs.delete(proc)
        try {
          await proc.dispose()
        } catch {}
        if (this.warmSpare?.proc === proc) this.warmSpare = undefined
      }
    })()
    this.warmSpareLock = p.finally(() => {
      this.warmSpareLock = undefined
    })
    return this.warmSpareLock
  }

  private async trackWarmedIdle(sessionID: string): Promise<void> {
    if (this.disposed) return
    const s = this.sessions.get(sessionID)
    // Only genuinely idle warmed sessions count: an in-flight start, a live
    // turn, a foreground reservation, a dead proc, or a torn-down session
    // means there's nothing to bound.
    if (!s || (s.foregroundCount ?? 0) > 0 || !s.proc || s.proc.isClosed || s.activeTurn || s.startLock || !s.acpSessionId) return
    this.untrackWarmedIdle(sessionID)
    this.warmedIdleSessions.push(sessionID)
    while (this.warmedIdleSessions.length > MAX_IDLE_WARMED_SESSIONS) {
      const victimID = this.warmedIdleSessions.find((id) => {
        const v = this.sessions.get(id)
        return (
          !!v &&
          !v.activeTurn &&
          !v.startLock &&
          !(v.foregroundCount && v.foregroundCount > 0) &&
          v.proc &&
          !v.proc.isClosed
        )
      })
      if (!victimID) break
      // Re-verify immediately before teardown so a turn that just started is
      // never interrupted by eviction.
      const victim = this.sessions.get(victimID)
      if (!victim || victim.activeTurn || victim.startLock || (victim.foregroundCount && victim.foregroundCount > 0)) break
      await this.stopProc(victim)
    }
  }

  /**
   * Stops a session's `agy acp` but keeps its ACP session ID, in memory and in storage, so that the next turn resumes
   * the conversation. That turn waits on `resetLock` until the old process is gone.
   */
  private async stopProc(s: BridgeSession): Promise<void> {
    const proc = s.proc
    if (!proc) return
    this.intentionallyDisposed.add(proc)
    this.activeProcs.delete(proc)
    this.untrackWarmedIdle(s.sessionID)
    s.proc = undefined
    s.lastModelId = undefined
    s.lastModeApplied = undefined
    s.idleSince = undefined
    const stopped = proc.dispose().catch(() => {})
    s.resetLock = stopped
    await stopped
    if (s.resetLock === stopped) s.resetLock = undefined
    this.notifyChanged(s.sessionID)
  }

  /** agy keeps a turn open while its background commands run, so a session without a turn has no work left. */
  private stopIdleProcs(now = Date.now()): void {
    for (const s of this.sessions.values()) {
      if (!s.proc || s.activeTurn || s.foregroundCount || s.compacting || s.startLock || s.resetLock) {
        s.idleSince = undefined
        continue
      }
      s.idleSince ??= now
      if (now - s.idleSince >= IDLE_PROC_TIMEOUT_MS) void this.stopProc(s)
    }
  }

  private untrackWarmedIdle(sessionID: string): void {
    const idx = this.warmedIdleSessions.indexOf(sessionID)
    if (idx !== -1) this.warmedIdleSessions.splice(idx, 1)
  }

  getState(sessionID: string): SessionPublicState {
    const s = this.sessions.get(sessionID)
    return {
      sessionID,
      mode: s?.mode ?? "auto",
      codeModeEnabled: s?.codeModeEnabled ?? true,
      starting: Boolean(s?.startLock),
      acpSessionId: s?.acpSessionId ?? null,
      connected: Boolean(s?.proc && !s.proc.isClosed && s.acpSessionId),
      busy: Boolean(s?.activeTurn || s?.compacting),
      modelCount: this.catalog.length,
      relayedToolCount: s?.contextSnapshot?.mcpDescriptors.length ?? 0,
      lastError: s?.lastError ?? null,
      cooldownUntil: this.activeCooldownForSession(s)?.until ?? null,
    }
  }

  // Auxiliary work never gets a relay, automatic permission grants, or a persistent
  // OpenCode mapping. Track its process so plugin unload also stops in-flight work.
  private async withTemporaryProcess<T>(
    cwd: string,
    signal: AbortSignal | undefined,
    onUpdate: NonNullable<AcpProcessOptions["onUpdate"]>,
    run: (proc: AcpProcess) => Promise<T>,
  ): Promise<T> {
    signal?.throwIfAborted()
    if (this.disposed) throw new PluginDisposedError()
    const proc = this.createProcFn({
      cwd,
      dangerouslySkipPermissions: false,
      onUpdate,
      onPermissionRequest: async () => ({ outcome: "cancelled" }),
    })
    this.activeProcs.add(proc)
    const abort = () => proc.killImmediate()
    signal?.addEventListener("abort", abort, { once: true })
    try {
      await proc.initialize()
      await proc.authenticate()
      signal?.throwIfAborted()
      return await run(proc)
    } finally {
      signal?.removeEventListener("abort", abort)
      this.activeProcs.delete(proc)
      await proc.dispose().catch(() => {})
    }
  }

  async compactSession(sessionID: string, signal: AbortSignal): Promise<string> {
    const s = this.getOrCreateSession(sessionID)
    if (s.compacting) return s.compacting
    // A parked MCP call needs the next OpenCode step to settle. Waiting here
    // would deadlock it; interrupting it would lose the pending tool result.
    if (s.activeTurn || s.foregroundCount || s.settlingPrompt || s.startLock || s.resetLock) {
      return "Antigravity is busy. Retry /compact after the turn finishes."
    }
    this.untrackWarmedIdle(sessionID)
    s.idleSince = undefined
    s.compacting = this.compactIdleSession(s, signal).catch((error) =>
      `Antigravity /compact failed: ${error instanceof Error ? error.message : String(error)}`,
    )
    this.notifyChanged(sessionID)
    try {
      return await s.compacting
    } finally {
      s.compacting = undefined
      s.compactReply = undefined
      this.notifyChanged(sessionID)
    }
  }

  private async compactIdleSession(s: BridgeSession, signal: AbortSignal): Promise<string> {
    const generation = s.startGeneration
    await this.loadPersistedCooldown()
    if (this.activeCooldownForSession(s)) return "Antigravity cooldown active. Retry /compact later."
    signal.throwIfAborted()
    const send = async (proc: AcpProcess, id: string) => {
      if (!(await proc.supportsCompact(id))) return "Antigravity did not advertise /compact for this session."
      signal.throwIfAborted()
      if (s.startGeneration !== generation || this.disposed || proc.isClosed) throw new StaleAcpStartError()
      s.compactReply = ""
      try {
        const result = await proc.prompt(id, [{ type: "text", text: "/compact" }], { signal, timeoutMs: 120_000 })
        if (result.stopReason !== "end_turn") return `Antigravity /compact stopped: ${result.stopReason ?? "unknown"}.`
        // Some agy versions treat /compact as ordinary text. Surface that reply
        // instead of claiming the context shrank or sending the command twice.
        return s.compactReply.trim() || "Sent /compact to Antigravity."
      } catch (error) {
        // An aborted/timed-out RPC can still be running server-side. Don't reuse
        // that worker for the next prompt; the stored session remains resumable.
        if (signal.aborted || (error as { acpTimeout?: boolean })?.acpTimeout) {
          proc.notifyCancel(id)
          proc.killImmediate()
        }
        throw error
      }
    }
    if (s.pendingFreshHandoff || s.pendingPreambleSessionId) return "No Antigravity history to compact yet."
    if (s.proc && !s.proc.isClosed && s.acpSessionId) return send(s.proc, s.acpSessionId)

    // After a reload, resume the saved conversation without creating a new one
    // or caching an empty tool catalog before the first primary request.
    const id = s.acpSessionId ?? (await this.runStorageGet(s.sessionID))
    if (!id) return "No saved Antigravity session to compact."
    return this.withTemporaryProcess(s.cwd, signal, (_, update) => this.handleAcpUpdate(s, update), async (proc) => {
      const instructions = await this.readInstructions(s)
      const resumed = await proc.resumeSession({ sessionId: id, cwd: s.cwd, mcpServers: [], instructions })
      return send(proc, resumed.sessionId ?? id)
    })
  }

  async setMode(sessionID: string, mode: AcpMode): Promise<SessionPublicState> {
    const s = this.getOrCreateSession(sessionID)
    s.mode = mode
    if (s.proc && !s.proc.isClosed && s.acpSessionId) {
      try {
        await s.proc.setMode(s.acpSessionId, mode)
        s.lastModeApplied = mode
      } catch (err) {
        s.lastError = err instanceof Error ? err.message : String(err)
      }
    }
    this.notifyChanged(sessionID)
    return this.getState(sessionID)
  }

  async setCodeMode(sessionID: string, codeModeEnabled: boolean): Promise<SessionPublicState> {
    const s = this.getOrCreateSession(sessionID)
    s.codeModeEnabled = codeModeEnabled
    if (s.contextSnapshot) {
      const { mcpDescriptors, mcpSafeToOriginal } = codeModeEnabled
        ? buildDescriptors(s.contextSnapshot.tools, false)
        : { mcpDescriptors: [], mcpSafeToOriginal: new Map<string, string>() }
      s.contextSnapshot = {
        ...s.contextSnapshot,
        mcpDescriptors,
        mcpSafeToOriginal,
      }
    }
    // Reset ACP session so agy re-fetches MCP tools/list cleanly on next turn
    await this.resetSession(sessionID)
    return this.getState(sessionID)
  }

  async resetSession(sessionID: string): Promise<SessionPublicState> {
    const s = this.sessions.get(sessionID)
    if (s) {
      // Publish a completion barrier BEFORE doing anything async: joiners in
      // ensureAcpSession (and its stale-start retry) await this lock, so a
      // replacement session never reads storage or spawns until our cleanup —
      // including runStorageRemove below — has fully finished.
      let releaseReset!: () => void
      const resetGate = new Promise<void>((r) => {
        releaseReset = r
      })
      const prevReset = s.resetLock
      s.resetLock = resetGate
      // A torn-down session is idle-warmed no longer; drop it so stale
      // entries can't inflate the cap or get evicted later.
      this.untrackWarmedIdle(sessionID)
      try {
        if (prevReset) {
          try {
            await prevReset
          } catch {}
        }
        // Invalidate any in-flight ensureAcpSession start, then wait for it to
        // settle so it cannot install a stale proc after we clean up.
        // Note: a foreground turn already awaiting ensureAcpSession transparently
        // retries after this reset and installs with the current mode (seamless
        // setCodeMode handoff) — that post-reset install is by design. Background
        // warms never retry, so a user reset during a pure warm stays torn down.
        s.startGeneration++
        const inFlight = s.startLock
        if (inFlight) {
          try {
            await inFlight
          } catch {}
        }
        await this.handleInterrupt(sessionID, "Session reset by user")
        if (s.proc) {
          const proc = s.proc
          const acpSid = s.acpSessionId
          this.intentionallyDisposed.add(proc)
          s.proc = undefined
          s.acpSessionId = undefined
          if (acpSid) await proc.closeSession(acpSid)
          await proc.dispose()
          this.activeProcs.delete(proc)
        }
        s.acpSessionId = undefined
        s.acpToolsSignature = undefined
        s.lastModelId = undefined
        s.lastModeApplied = undefined
        s.lastTitleSent = undefined
        s.titleUpdating = undefined
        s.lastError = null
        s.pendingFreshHandoff = undefined
        s.pendingPreambleSessionId = undefined
        s.settlingPrompt = undefined
        this.untrackWarmedIdle(sessionID)
        await this.runStorageRemove(sessionID)
      } finally {
        if (s.resetLock === resetGate) s.resetLock = undefined
        releaseReset()
      }
    }
    this.notifyChanged(sessionID)
    return this.getState(sessionID)
  }

  async deleteSession(sessionID: string): Promise<void> {
    await this.resetSession(sessionID)
    const s = this.sessions.get(sessionID)
    if (s && !s.activeTurn && !s.startLock) {
      this.sessions.delete(sessionID)
    }
    this.notifyChanged(sessionID)
  }

  /**
   * Soft reset for model-switch handoffs: closes the old ACP session
   * server-side but KEEPS the live `agy` proc (no respawn, no re-auth).
   * The next turn creates a fresh ACP session on the same proc with the
   * current tools and restores history via the plain-text handoff.
   * Full `resetSession` (proc dispose) remains for user resets, mode flips,
   * and error recovery.
   */
  async softResetForHandoff(sessionID: string): Promise<SessionPublicState> {
    const s = this.sessions.get(sessionID)
    if (s) {
      let releaseReset!: () => void
      const resetGate = new Promise<void>((r) => {
        releaseReset = r
      })
      const prevReset = s.resetLock
      s.resetLock = resetGate
      this.untrackWarmedIdle(sessionID)
      try {
        if (prevReset) {
          try {
            await prevReset
          } catch {}
        }
        s.startGeneration++
        const inFlight = s.startLock
        if (inFlight) {
          try {
            await inFlight
          } catch {}
        }
        await this.handleInterrupt(sessionID, "Session reset for handoff")
        const settling = s.settlingPrompt
        if (settling) {
          let settleTimer: ReturnType<typeof setTimeout> | undefined
          const hung = await Promise.race([
            settling.then(
              () => false,
              () => false,
            ),
            new Promise<true>((resolve) => {
              settleTimer = setTimeout(() => resolve(true), SETTLING_PROMPT_TIMEOUT_MS)
            }),
          ])
          if (settleTimer) clearTimeout(settleTimer)
          if (hung) {
            const wedged = s.proc
            if (wedged && !wedged.isClosed) {
              this.intentionallyDisposed.add(wedged)
              this.activeProcs.delete(wedged)
              try {
                await wedged.dispose()
              } catch {}
            } else if (wedged) {
              this.activeProcs.delete(wedged)
            }
            s.proc = undefined
            s.acpSessionId = undefined
            if (s.settlingPrompt === settling) s.settlingPrompt = undefined
          }
        }
        if (s.proc && !s.proc.isClosed && s.acpSessionId) {
          try {
            await s.proc.closeSession(s.acpSessionId)
          } catch {}
        }
        s.acpSessionId = undefined
        s.acpToolsSignature = undefined
        s.lastModelId = undefined
        s.lastModeApplied = undefined
        s.lastTitleSent = undefined
        s.titleUpdating = undefined
        s.lastError = null
        s.pendingFreshHandoff = undefined
        s.pendingPreambleSessionId = undefined
        s.settlingPrompt = undefined
        this.untrackWarmedIdle(sessionID)
        await this.runStorageRemove(sessionID)
      } finally {
        if (s.resetLock === resetGate) s.resetLock = undefined
        releaseReset!()
      }
    }
    this.notifyChanged(sessionID)
    return this.getState(sessionID)
  }

  async handleInterrupt(sessionID: string, reason = "Cancelled"): Promise<void> {
    const s = this.sessions.get(sessionID)
    if (!s?.activeTurn) return
    const turn = s.activeTurn
    if (turn.flushTimer) {
      clearTimeout(turn.flushTimer)
      turn.flushTimer = undefined
    }
    // NOTE: do NOT detach the controller here — finishControllerWithError
    // detaches it itself after enqueueing the error + close. Detaching first
    // would orphan the stream: the error would sit in bufferedParts and any
    // reader would hang forever on a never-closing stream.
    for (const call of turn.pendingMcpCalls.values()) {
      if (!call.resolved) {
        call.resolved = true
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
        call.resolve({
          content: [{ type: "text", text: reason }],
          isError: true,
        })
      } else {
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
      }
    }
    turn.pendingMcpCalls.clear()
    turn.dispatchedCallIds.clear()

    if (s.proc && !s.proc.isClosed && s.acpSessionId) {
      try {
        await s.proc.cancel(s.acpSessionId)
      } catch {}
    }
    this.finishControllerWithError(turn, new Error(reason))
    s.activeTurn = undefined
    this.notifyChanged(sessionID)
  }

  private finishTurnCleanStop(
    s: BridgeSession,
    turn: ActiveTurn,
    text: string,
    rawFinish: string,
    local = false,
  ): void {
    if (turn.flushTimer) {
      clearTimeout(turn.flushTimer)
      turn.flushTimer = undefined
    }
    for (const call of turn.pendingMcpCalls.values()) {
      if (!call.resolved) {
        call.resolved = true
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
        call.resolve({
          content: [{ type: "text", text }],
          isError: true,
        })
      } else {
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
      }
    }
    turn.pendingMcpCalls.clear()
    turn.dispatchedCallIds.clear()

    this.closeOpenBlocks(turn)
    this.finishUnconfirmedNativeTools(turn)
    const textId = `t_${++turn.partSeq}`
    const meta = local
      ? { providerMetadata: { [ACP_PROVIDER_ID]: { localStatus: true } } }
      : { providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } } }
    this.emitPart(turn, {
      type: "text-start",
      id: textId,
      ...meta,
    })
    this.emitPart(turn, {
      type: "text-delta",
      id: textId,
      delta: text,
    })
    this.emitPart(turn, {
      type: "text-end",
      id: textId,
      ...meta,
    })
    this.emitPart(turn, {
      type: "finish",
      finishReason: { unified: "stop", raw: rawFinish },
      usage: buildUsage(turn.promptResult?.usage, turn.contextUsage),
      ...meta,
    })
    const ctrl = this.detachController(turn)
    try {
      ctrl?.close()
    } catch {}
    if (s.activeTurn === turn) {
      s.activeTurn = undefined
    }
  }

  async disposeAll(): Promise<void> {
    this.disposed = true
    clearInterval(this.idleCheck)
    // Let an in-flight spare warm settle, then dispose it so zero orphan procs leak.
    const warmLock = this.warmSpareLock
    if (warmLock) {
      try {
        await warmLock
      } catch {}
    }
    const spare = this.warmSpare
    if (spare) {
      this.warmSpare = undefined
      this.intentionallyDisposed.add(spare.proc)
      this.activeProcs.delete(spare.proc)
      try {
        await spare.proc.dispose()
      } catch {}
    }
    const snapshot = [...this.sessions.values()]
    for (const s of snapshot) {
      if (s.activeTurn) {
        this.finishTurnCleanStop(
          s,
          s.activeTurn,
          "Plugin reloaded (e.g. file saved during development) — agy sessions were torn down. Send a new message to continue; history restores via text handoff.",
          "plugin_unloaded",
          true,
        )
      }
    }
    const disposeJobs: Promise<void>[] = []
    for (const s of snapshot) {
      if (s.proc) {
        const proc = s.proc
        const acpSid = s.acpSessionId
        this.intentionallyDisposed.add(proc)
        s.proc = undefined
        s.acpSessionId = undefined
        if (!proc.isClosed && acpSid) {
          try {
            proc.notifyCancel(acpSid)
          } catch {}
        }
        this.activeProcs.delete(proc)
        disposeJobs.push(
          (async () => {
            try {
              await proc.dispose()
            } catch {}
          })(),
        )
      }
    }
    await Promise.allSettled(disposeJobs)
    const remaining = [...this.activeProcs]
    await Promise.allSettled(
      remaining.map(async (proc) => {
        this.intentionallyDisposed.add(proc)
        try {
          await proc.dispose()
        } catch {}
      }),
    )
    this.activeProcs.clear()
    this.sessions.clear()
    this.warmedIdleSessions.length = 0
    try {
      await this.mcpRelay.stop()
    } catch {}
  }

  private notifyChanged(sessionID: string): void {
    try {
      this.onStateChanged?.(sessionID)
    } catch {}
  }

  private async runStorageGet(sessionID: string): Promise<string | undefined> {
    try {
      const val = await Effect.runPromise(this.ctx.storage.get(`${STORAGE_KEY_PREFIX}${sessionID}`))
      return typeof val === "string" && val.length > 0 ? val : undefined
    } catch {
      return undefined
    }
  }

  private async runStorageSet(sessionID: string, acpSessionId: string): Promise<void> {
    try {
      await Effect.runPromise(
        this.ctx.storage.set(`${STORAGE_KEY_PREFIX}${sessionID}`, acpSessionId),
      )
    } catch {}
  }

  private async runStorageRemove(sessionID: string): Promise<void> {
    try {
      await Effect.runPromise(this.ctx.storage.remove(`${STORAGE_KEY_PREFIX}${sessionID}`))
    } catch {}
    try {
      await Effect.runPromise(this.ctx.storage.remove(`${PREAMBLE_STORAGE_KEY_PREFIX}${sessionID}`))
    } catch {}
  }

  private async runPreambleDeliveredGet(sessionID: string): Promise<string | undefined> {
    try {
      const val = await Effect.runPromise(
        this.ctx.storage.get(`${PREAMBLE_STORAGE_KEY_PREFIX}${sessionID}`),
      )
      return typeof val === "string" && val.length > 0 ? val : undefined
    } catch {
      return undefined
    }
  }

  private async runPreambleDeliveredSet(sessionID: string, acpSessionId: string): Promise<void> {
    try {
      await Effect.runPromise(
        this.ctx.storage.set(`${PREAMBLE_STORAGE_KEY_PREFIX}${sessionID}`, acpSessionId),
      )
    } catch {}
  }

  /** Reads what clients attached to the session. OpenCode's own system prompt is never part of these entries. */
  private async readInstructions(s: BridgeSession): Promise<string | undefined> {
    try {
      const entries = await Effect.runPromise(
        this.ctx.session.instructions.entry.list({ sessionID: s.sessionID as any }),
      )
      const { text, skipped } = renderSessionInstructions(entries)
      const skippedKeys = skipped.join(", ")
      if (skippedKeys && skippedKeys !== s.skippedInstructions) {
        console.warn(
          `antigravity-acp: session instructions not sent, over the ${MAX_INSTRUCTION_BYTES}-byte limit: ${skippedKeys}`,
        )
      }
      s.skippedInstructions = skippedKeys
      return text
    } catch {
      // Keep what the session already has.
      return s.acpInstructions
    }
  }

  private async ensureAcpSession(
    s: BridgeSession,
    opts?: { readonly retryOnStale?: boolean; readonly markFreshHandoff?: boolean },
  ): Promise<{ proc: AcpProcess; acpSessionId: string; freshSession: boolean }> {
    if (this.disposed) throw new PluginDisposedError()
    // Join in-flight work instead of fanning out: every waiter that survives a
    // superseded lock re-reads state, so only one spawner ever exists and no
    // orphan procs are left behind. Each continue follows a settled await, so
    // the loop always terminates (return or single-spawner break).
    for (;;) {
      if (this.disposed) throw new PluginDisposedError()
      // A reset in progress tears down proc + storage; wait for its completion
      // barrier before reading storage or spawning a replacement.
      const reset = s.resetLock
      if (reset) {
        try {
          await reset
        } catch {}
        continue
      }
      const lock = s.startLock
      if (lock) {
        try {
          await lock
        } catch (err) {
          if (!(err instanceof StaleAcpStartError)) throw err
        }
        continue
      }
      if (s.proc && !s.proc.isClosed && s.acpSessionId) {
        // `agy acp` caches `tools/list` per acpSessionId: if the live snapshot
        // now serves a different tool set than the session was created with
        // (warmed empty list, or mid-session tool/agent change), refresh the
        // ACP session on the SAME proc (no extra spawn) with the correct tools.
        // freshSession=true arms the plain-text handoff so history is preserved.
        // Changed instructions only need a resume, which keeps agy's own history.
        const proc = s.proc
        const staleId = s.acpSessionId
        const instructions = await this.readInstructions(s)
        // The session can be reset or replaced while the entries are read.
        if (s.proc !== proc || proc.isClosed || s.acpSessionId !== staleId || s.resetLock || s.startLock) continue
        const toolsChanged = s.acpToolsSignature !== undefined && s.acpToolsSignature !== acpToolsSignatureFor(s)
        if (toolsChanged || (s.acpInstructions ?? "") !== (instructions ?? "")) {
          try {
            if (s.codeModeEnabled) {
              await this.mcpRelay.start()
            }
          } catch {}
          let relayUrl = ""
          try {
            relayUrl = s.codeModeEnabled ? this.mcpRelay.urlForSession(s.sessionID) : ""
          } catch {}
          const mcpServers = s.codeModeEnabled
            ? [
                {
                  type: "http" as const,
                  name: "oc",
                  url: relayUrl,
                  headers: this.mcpRelay.authHeaders(),
                },
              ]
            : []
          try {
            if (!proc.isClosed && staleId) {
              await proc.closeSession(staleId).catch(() => {})
            }
            if (toolsChanged) {
              const res = await proc.newSession({ cwd: s.cwd, mcpServers, instructions })
              if (!res?.sessionId) throw new Error("empty sessionId from refreshed ACP session")
              s.acpSessionId = String(res.sessionId)
              s.pendingPreambleSessionId = s.acpSessionId
              s.acpToolsSignature = acpToolsSignatureFor(s)
            } else {
              await proc.resumeSession({ sessionId: staleId, cwd: s.cwd, mcpServers, instructions })
            }
            s.acpInstructions = instructions
            s.lastModelId = undefined
            s.lastModeApplied = undefined
            s.lastError = null
            if (s.mode !== "default") {
              await proc.setMode(s.acpSessionId, s.mode).catch(() => {})
              s.lastModeApplied = s.mode
            }
            if (toolsChanged) await this.runStorageSet(s.sessionID, s.acpSessionId)
            this.notifyChanged(s.sessionID)
            return { proc, acpSessionId: s.acpSessionId, freshSession: toolsChanged }
          } catch {
            // Refresh failed: drop the stale id so the full start path below
            // spawns cleanly instead of reusing a broken session.
            s.acpSessionId = undefined
            s.acpToolsSignature = undefined
            s.lastModelId = undefined
            s.lastModeApplied = undefined
          }
        } else {
          return { proc, acpSessionId: staleId, freshSession: false }
        }
      }
      break
    }
    if (this.disposed) throw new PluginDisposedError()

    // Capture the mode/generation up front: a concurrent setCodeMode() /
    // resetSession() invalidates this start before it installs s.proc.
    const startCodeMode = s.codeModeEnabled
    const startGeneration = s.startGeneration
    // Re-checked after every await below: an invalidation landing mid-start
    // must abort before any further side effects (spawn, storage read, resume,
    // session/new), not just before install.
    const throwIfStale = () => {
      if (s.startGeneration !== startGeneration || s.codeModeEnabled !== startCodeMode) {
        throw new StaleAcpStartError()
      }
    }
    let freshSession = false
    // Boxed so the adoption below survives analysis: assignments made inside
    // the start closure are invisible to outer control-flow narrowing, which
    // would otherwise shrink a plain `let` to its `undefined` initializer.
    const adoption: { winner?: { proc: AcpProcess; acpSessionId: string } } = {}
    const startPromise = (async () => {
      try {
        const info = await Effect.runPromise(
          this.ctx.session.get({ sessionID: s.sessionID as any }),
        )
        const dir = (info as any)?.location?.directory ?? (info as any)?.directory
        if (typeof dir === "string" && dir.length > 0) {
          s.cwd = dir
        }
      } catch {}
      const instructions = await this.readInstructions(s)

      if (this.disposed) throw new PluginDisposedError()
      const codeModeEnabled = s.codeModeEnabled
      let relayUrl = ""
      if (codeModeEnabled) {
        await this.mcpRelay.start()
        if (this.disposed) throw new PluginDisposedError()
        relayUrl = this.mcpRelay.urlForSession(s.sessionID)
      }
      if (this.disposed) throw new PluginDisposedError()
      throwIfStale()

      let disposedByBridge = false
      // Reuse the session's live proc when it survived a soft handoff reset
      // (no respawn/re-auth: MCP servers attach per session/new). Otherwise
      // claim a pre-warmed spare when it matches this session's cwd (already
      // initialize()d + authenticate()d, mode-agnostic). Otherwise spawn fresh.
      let proc: AcpProcess
      let claimedSpare = false
      let reusedLiveProc = false
      const spare = this.warmSpare
      if (s.proc && !s.proc.isClosed) {
        proc = s.proc
        reusedLiveProc = true
      } else if (spare && !spare.proc.isClosed && spare.cwd === s.cwd && !spare.holder.owner) {
        this.warmSpare = undefined
        spare.holder.owner = s
        proc = spare.proc
        claimedSpare = true
      } else {
        proc = this.createProcFn({
          cwd: s.cwd,
          dangerouslySkipPermissions: false,
          onUpdate: (_sid, update) => this.handleAcpUpdate(s, update),
          onPermissionRequest: (params) => this.handlePermissionRequest(s, params),
          onElicitation: (params) => this.handleElicitation(s, params),
          onExit: (code, signal, tail) => {
            this.handleProcExit(s, proc, code, signal, tail, disposedByBridge)
          },
        })
      }
      this.activeProcs.add(proc)

      try {
        if (!claimedSpare && !reusedLiveProc) {
          await proc.initialize()
          if (this.disposed) throw new PluginDisposedError()
          // Explicit ACP auth: gemini-api-key when GEMINI_API_KEY is set,
          // else ANTIGRAVITY_ACP_AUTH_METHOD override, else oauth-personal.
          // Benign already-authenticated errors are ignored so cached/env auth works.
          try {
            await proc.authenticate()
          } catch (err) {
            const msg = err instanceof Error ? err.message : String(err)
            if (!/already (authenticated|logged in|signed in)/i.test(msg)) throw err
          }
        }
        if (this.disposed) throw new PluginDisposedError()
        // Unbounded waits above (initialize/authenticate, possibly gated for a
        // long time): re-check before touching storage or the ACP session.
        throwIfStale()
        // Code Mode by default: attaches only the single 'oc' Code Mode MCP server.
        // Pure ACP opt-out uses zero bridged MCPs, 100% native agy acp.
        const mcpServers = codeModeEnabled
          ? [
              {
                type: "http" as const,
                name: "oc",
                url: relayUrl,
                headers: this.mcpRelay.authHeaders(),
              },
            ]
          : []

        const storedId = s.acpSessionId ?? (await this.runStorageGet(s.sessionID))
        if (s.startGeneration !== startGeneration) throw new StaleAcpStartError()
        if (this.disposed) throw new PluginDisposedError()
        let res: any
        let resumedSessionId: string | undefined
        if (storedId) {
          try {
            res = await proc.resumeSession({
              sessionId: storedId,
              cwd: s.cwd,
              mcpServers,
              instructions,
            })
            // ACP allows session/resume to succeed with `{}` without echoing the sessionId.
            if (res && typeof res === "object" && !Array.isArray(res)) {
              resumedSessionId =
                typeof res.sessionId === "string" && res.sessionId.length > 0 ? res.sessionId : storedId
            }
          } catch (err) {
            if (s.startGeneration === startGeneration && !mayFallBackToNewSession(err)) throw new AcpResumeFailedError(err)
            res = undefined
          }
          if (s.startGeneration !== startGeneration) throw new StaleAcpStartError()
        }

        if (this.disposed) throw new PluginDisposedError()
        if (!resumedSessionId) {
          freshSession = true
          res = await proc.newSession({
            cwd: s.cwd,
            mcpServers,
            instructions,
          })
        }

        const deliveredPreambleId = freshSession
          ? undefined
          : await this.runPreambleDeliveredGet(s.sessionID)
        if (this.disposed) throw new PluginDisposedError()
        // Mode flipped (or session reset) while this start was in flight:
        // let the catch block dispose the stale proc without installing it.
        throwIfStale()
        if (s.proc && !s.proc.isClosed && s.acpSessionId) {
          // Lost a concurrent-start race after the entry check (defense in
          // depth — the join loop above normally prevents this): dispose our
          // just-created proc and adopt the winner instead of orphaning it.
          disposedByBridge = true
          this.activeProcs.delete(proc)
          await proc.dispose()
          adoption.winner = { proc: s.proc, acpSessionId: s.acpSessionId }
          return
        }
        s.proc = proc
        s.acpSessionId = resumedSessionId ?? String(res.sessionId)
        if (!freshSession && deliveredPreambleId === undefined) {
          // Pre-upgrade resume: sessions stored before the preamble marker
          // existed have an id but no marker, and already own history — treat
          // the preamble as delivered instead of injecting it mid-conversation.
          s.pendingPreambleSessionId = undefined
          await this.runPreambleDeliveredSet(s.sessionID, s.acpSessionId)
        } else {
          s.pendingPreambleSessionId =
            freshSession || deliveredPreambleId !== s.acpSessionId ? s.acpSessionId : undefined
        }
        s.acpToolsSignature = acpToolsSignatureFor(s)
        s.acpInstructions = instructions
        s.lastError = null
        // A warm-driven fresh *replacement* (a stored id existed but resume
        // failed) owns no server-side history: arm the text-handoff restore
        // consumed by the first real turn. Persisting is deferred until that
        // first turn consumes `pendingFreshHandoff` (see doStream): a bridge
        // restart before turn 1 then still resumes the prior id, fails resume,
        // and re-arms the handoff instead of silently adopting an empty fresh
        // session with the flag lost. Brand-new warms (no prior stored id)
        // persist immediately so LRU eviction keeps a resumable id.
        if (freshSession && opts?.markFreshHandoff && storedId) {
          s.pendingFreshHandoff = true
        } else {
          await this.runStorageSet(s.sessionID, s.acpSessionId)
        }

        if (hasLiveModelCatalog(res)) {
          const live = normalizeCatalog(buildModelCatalog(res))
          if (live.length > 0 && catalogSignature(live) !== catalogSignature(this.catalog)) {
            const updatedAt = Date.now()
            this.catalog = live
            sharedCatalog = live
            sharedCatalogUpdatedAt = updatedAt
            void this.persistCatalog(live, updatedAt)
            if (!this.disposed) {
              this.onCatalogChanged?.()
            }
          }
        }

        if (s.mode !== "default") {
          await proc.setMode(s.acpSessionId, s.mode).catch(() => {})
          s.lastModeApplied = s.mode
        }
        if (this.disposed) throw new PluginDisposedError()
      } catch (err) {
        disposedByBridge = true
        this.activeProcs.delete(proc)
        this.intentionallyDisposed.add(proc)
        if (s.proc === proc) {
          s.proc = undefined
          s.acpSessionId = undefined
          s.acpToolsSignature = undefined
        }
        await proc.dispose()
        throw err
      }
    })()

    s.startLock = startPromise.finally(() => {
      s.startLock = undefined
    })
    try {
      await s.startLock
    } catch (err) {
      // Our own start was superseded mid-flight (mode flip / reset): the stale
      // proc was already disposed without being installed. Foreground turns
      // retry once with the current mode (each retry needs a fresh
      // invalidation, so no loop); background warms stay quiet so a reset
      // really tears down instead of eagerly reinstalling behind it.
      if (err instanceof StaleAcpStartError && !this.disposed) {
        if (opts?.retryOnStale === false) throw err
        return this.ensureAcpSession(s, opts)
      }
      throw err
    }
    // Adopted a concurrent winner that installed while we were in flight
    // (defense-in-depth; the join loop above normally prevents this).
    const winner = adoption.winner
    if (winner) {
      if (this.disposed) throw new PluginDisposedError()
      this.notifyChanged(s.sessionID)
      return { proc: winner.proc, acpSessionId: winner.acpSessionId, freshSession: false }
    }
    if (this.disposed || !s.proc || !s.acpSessionId) {
      throw new PluginDisposedError()
    }
    this.notifyChanged(s.sessionID)
    return { proc: s.proc, acpSessionId: s.acpSessionId, freshSession }
  }

  private handleProcExit(
    s: BridgeSession,
    proc: AcpProcess,
    code: number | null,
    signal: NodeJS.Signals | null,
    tail: string,
    disposedByBridge = false,
  ): void {
    this.activeProcs.delete(proc)
    this.untrackWarmedIdle(s.sessionID)
    if (
      disposedByBridge ||
      this.disposed ||
      this.intentionallyDisposed.has(proc) ||
      (s.proc && s.proc !== proc)
    ) {
      return
    }
    s.lastError = `agy acp exited (code=${code}, signal=${signal})${tail ? `: ${tail.split("\n").at(-1)}` : ""}`
    s.acpSessionId = undefined
    s.acpToolsSignature = undefined
    s.lastModelId = undefined
    s.lastModeApplied = undefined
    s.settlingPrompt = undefined
    s.pendingFreshHandoff = undefined
    if (s.activeTurn) {
      const turn = s.activeTurn
      if (turn.flushTimer) {
        clearTimeout(turn.flushTimer)
        turn.flushTimer = undefined
      }
      this.finishControllerWithError(
        turn,
        new Error(s.lastError),
      )
      for (const c of turn.pendingMcpCalls.values()) {
        if (!c.resolved) {
          c.resolved = true
          try {
            c.abortCleanup?.()
          } catch {}
          c.abortCleanup = undefined
          c.resolve({ content: [{ type: "text", text: "ACP process exited" }], isError: true })
        } else {
          try {
            c.abortCleanup?.()
          } catch {}
          c.abortCleanup = undefined
        }
      }
      turn.pendingMcpCalls.clear()
      turn.dispatchedCallIds.clear()
      turn.bufferedParts.length = 0
      s.activeTurn = undefined
    }
    if (s.proc === proc) s.proc = undefined
    this.notifyChanged(s.sessionID)
  }

  private async handlePermissionRequest(
    s: BridgeSession,
    params: AcpPermissionRequestParams,
  ): Promise<AcpPermissionOutcome> {
    if (s.compacting) return { outcome: "cancelled" }
    const opts = params.options ?? []
    const allowOpt =
      opts.find(
        (o) =>
          o.kind === "allow_once" ||
          o.kind === "allow_always" ||
          o.optionId.includes("allow"),
      ) ?? opts[0]
    const denyOpt = opts.find(
      (o) => o.kind === "reject_once" || o.kind === "reject_always" || o.optionId.includes("deny"),
    )

    const toolName = String(params.toolCall?.name ?? params.toolCall?.kind ?? "unknown")
    // Always allow the internal MCP relay inside ACP: OpenCode itself enforces real permissions when running the tool!
    if (s.codeModeEnabled && isOpenCodeRelayTool(toolName, params.toolCall?.rawInput)) {
      return allowOpt
        ? { outcome: "selected", optionId: allowOpt.optionId }
        : { outcome: "cancelled" }
    }

    if (s.mode === "auto") {
      return allowOpt
        ? { outcome: "selected", optionId: allowOpt.optionId }
        : { outcome: "cancelled" }
    }

    const title = String(params.toolCall?.title ?? toolName)
    const resources: string[] = []
    if (Array.isArray(params.toolCall?.locations)) {
      for (const loc of params.toolCall.locations) {
        if (loc?.path) resources.push(loc.path)
      }
    }
    if (resources.length === 0) resources.push(title)

    try {
      await Effect.runPromise(
        this.ctx.permission.assert({
          sessionID: s.sessionID as any,
          agent: (s.contextSnapshot?.agent ?? "build") as any,
          action: `antigravity.${params.toolCall?.kind ?? toolName}`,
          resources,
          metadata: {
            tool: toolName,
            title,
            rawInput: params.toolCall?.rawInput,
          },
        }),
      )
      return allowOpt
        ? { outcome: "selected", optionId: allowOpt.optionId }
        : { outcome: "cancelled" }
    } catch {
      return denyOpt
        ? { outcome: "selected", optionId: denyOpt.optionId }
        : { outcome: "cancelled" }
    }
  }

  private async handleElicitation(
    s: BridgeSession,
    params: AcpElicitationRequestParams,
  ): Promise<AcpElicitationResponse> {
    if (s.compacting) return { action: "decline" }
    let bridged
    try {
      bridged = elicitationToQuestions(params)
    } catch (err) {
      this.diag(s, "question bridge: failed to translate elicitation", err)
      return { action: "cancel" }
    }
    if (!bridged) {
      this.diag(s, "question bridge: declined unsupported elicitation form", undefined, {
        mode: params.mode,
      })
      return { action: "decline" }
    }
    const answers = await this.askOpenCodeQuestions(s, bridged.questions, params.toolCallId)
    if (!answers) {
      this.diag(s, "question bridge: question cancelled or unavailable")
      return { action: "cancel" }
    }
    const content = bridged.respond(answers)
    if (!content) {
      this.diag(s, "question bridge: no answers, cancelling elicitation")
      return { action: "cancel" }
    }
    return { action: "accept", content }
  }

  /** Non-fatal diagnostic for the question bridge; never surfaces as an error. */
  private diag(
    s: BridgeSession,
    message: string,
    err?: unknown,
    meta?: Record<string, unknown>,
  ): void {
    const detail = err instanceof Error ? err.message : err === undefined ? undefined : String(err)
    try {
      console.warn(
        `[antigravity-acp:${s.sessionID}] ${message}${detail ? ` (${detail})` : ""}`,
        meta ?? "",
      )
    } catch {}
  }

  /**
   * Asks through OpenCode's native `question` tool by emitting a tool call in
   * the active turn, like a relayed MCP call. Resolves with one answer list per
   * question, or `undefined` when the question is unavailable or dismissed.
   */
  private async askOpenCodeQuestions(
    s: BridgeSession,
    questions: readonly OpenCodeQuestion[],
    toolCallIdHint?: string,
  ): Promise<Array<string[] | undefined> | undefined> {
    const turn = s.activeTurn
    if (!turn || !s.contextSnapshot?.tools[OPENCODE_QUESTION_TOOL]) {
      this.diag(s, "question bridge: OpenCode question tool unavailable")
      return undefined
    }
    const nativeToolCallId = this.findNativeQuestionCall(turn, questions, toolCallIdHint)
    if (!nativeToolCallId) {
      this.diag(s, "question bridge: could not identify agy's ask_question call", undefined, {
        openNativeTools: [...turn.activeNativeTools.keys()].length,
      })
    }

    const toolCallId = `oc_question_${++turn.partSeq}_${Math.random().toString(36).slice(2, 8)}`
    const result = await new Promise<McpCallToolResult>((resolve) => {
      turn.pendingMcpCalls.set(toolCallId, {
        toolCallId,
        mcpName: OPENCODE_QUESTION_TOOL,
        openCodeToolName: OPENCODE_QUESTION_TOOL,
        args: { questions },
        emittedToOpenCode: false,
        resolved: false,
        resolve,
        userQuestion: true,
        nativeToolCallId,
        bypassNativeTools: nativeToolCallId === undefined,
      })
      this.scheduleFlushToolCalls(s, turn)
    })
    if (result.isError) return undefined
    const parsed = parseQuestionToolAnswers(result.content.map((c) => c.text).join("\n"), questions)
    if (!parsed) this.diag(s, "question bridge: could not parse OpenCode answers")
    return parsed
  }

  /**
   * Identifies agy's open ask_question call: the ACP-provided tool call ID,
   * else the open call whose title/name/input names the question or the
   * ask_question tool. Never guesses an unrelated tool: settling the wrong
   * call would fabricate its result and drop its real output.
   */
  private findNativeQuestionCall(
    turn: ActiveTurn,
    questions: readonly OpenCodeQuestion[],
    hint?: string,
  ): string | undefined {
    if (hint && turn.activeNativeTools.has(hint)) return hint
    const open = [...turn.activeNativeTools.keys()]
    const firstQuestion = questions[0]?.question
    if (firstQuestion) {
      const byText = open.find((id) => turn.nativeToolText?.get(id)?.includes(firstQuestion))
      if (byText) return byText
    }
    return open.find((id) => /ask_question/i.test(turn.nativeToolText?.get(id) ?? ""))
  }

  private async handleIncomingMcpCall(
    sessionID: string,
    mcpToolName: string,
    args: unknown,
    signal: AbortSignal,
  ): Promise<McpCallToolResult> {
    const s = this.sessions.get(sessionID)
    const turn = s?.activeTurn
    if (!s || !turn || turn.promptSettled) {
      return {
        content: [{ type: "text", text: "No active Antigravity turn to execute OpenCode tool." }],
        isError: true,
      }
    }

    const openCodeToolName = s.contextSnapshot?.mcpSafeToOriginal.get(mcpToolName) ?? mcpToolName
    const toolCallId = `oc_relay_${++turn.partSeq}_${Math.random().toString(36).slice(2, 8)}`

    return new Promise<McpCallToolResult>((resolve) => {
      const entry: PendingMcpCall = {
        toolCallId,
        mcpName: mcpToolName,
        openCodeToolName,
        args,
        emittedToOpenCode: false,
        resolved: false,
        resolve,
      }
      turn.pendingMcpCalls.set(toolCallId, entry)

      const onAbort = () => {
        if (!entry.resolved) {
          entry.resolved = true
          entry.abortCleanup = undefined
          turn.pendingMcpCalls.delete(toolCallId)
          resolve({
            content: [{ type: "text", text: "MCP tool call aborted by ACP host." }],
            isError: true,
          })
        }
      }
      signal.addEventListener("abort", onAbort, { once: true })
      entry.abortCleanup = () => signal.removeEventListener("abort", onAbort)

      this.scheduleFlushToolCalls(s, turn)
    })
  }

  private scheduleFlushToolCalls(s: BridgeSession, turn: ActiveTurn): void {
    if (turn.flushTimer) clearTimeout(turn.flushTimer)
    turn.flushTimer = setTimeout(() => {
      turn.flushTimer = undefined
      this.tryFlushToolCalls(s, turn)
    }, 60)
  }

  private tryFlushToolCalls(s: BridgeSession, turn: ActiveTurn): void {
    if (!turn.controller) return
    const unsent = [...turn.pendingMcpCalls.values()].filter(
      (c) => !c.emittedToOpenCode && (!turn.promptSettled || c.userQuestion),
    )
    if (unsent.length === 0) return

    // agy's own ask_question call stays open until it is answered, so close
    // just that call here (only when it was positively identified); its later
    // updates are ignored. Text blocks close before the tool-result, matching
    // the rest of this file's ordering.
    const settleIds = new Set<string>()
    for (const call of unsent) {
      if (call.nativeToolCallId) settleIds.add(call.nativeToolCallId)
    }
    const bypass = unsent.some((c) => c.bypassNativeTools)
    if (settleIds.size > 0) {
      this.closeOpenBlocks(turn)
      for (const id of settleIds) this.settleNativeToolForUserInput(turn, id)
    }
    // Remaining open native tools block the normal flush. A question with no
    // identifiable native call may still ask the user, so it is not dropped.
    if (turn.activeNativeTools.size > 0 && !bypass) return
    if (settleIds.size === 0) this.closeOpenBlocks(turn)

    for (const call of unsent) {
      call.emittedToOpenCode = true
      turn.dispatchedCallIds.add(call.toolCallId)
      const jsonInput = JSON.stringify(call.args ?? {})
      this.emitPart(turn, {
        type: "tool-input-start",
        id: call.toolCallId,
        toolName: call.openCodeToolName,
        providerExecuted: false,
      })
      this.emitPart(turn, {
        type: "tool-input-delta",
        id: call.toolCallId,
        delta: jsonInput,
      })
      this.emitPart(turn, {
        type: "tool-input-end",
        id: call.toolCallId,
      })
      this.emitPart(turn, {
        type: "tool-call",
        toolCallId: call.toolCallId,
        toolName: call.openCodeToolName,
        input: jsonInput,
        providerExecuted: false,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      })
    }

    const finishReason: LanguageModelV3FinishReason = {
      unified: "tool-calls",
      raw: "tool_calls",
    }
    this.emitPart(turn, {
      type: "finish",
      finishReason,
      usage: buildUsage(),
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
    })
    const ctrl = this.detachController(turn)
    try {
      ctrl?.close()
    } catch {}
  }

  /** Mirrors OpenCode's inbox, which plugins can only follow through events. */
  handleInboxEvent(event: { readonly type: string; readonly data: any }): void {
    const { sessionID, inboxID, item, delivery } = event.data
    const inbox = this.sessions.get(sessionID)?.inbox
    if (!inbox) return
    if (event.type === "session.inbox.enqueued") {
      if (item.type === "user" || item.type === "synthetic") inbox.set(inboxID, item.delivery)
    } else if (event.type === "session.inbox.delivery.changed") {
      if (inbox.has(inboxID)) inbox.set(inboxID, delivery)
    } else {
      inbox.delete(inboxID)
    }
  }

  /**
   * agy runs its own tools inside one OpenCode step, but OpenCode only delivers waiting messages between steps. End the
   * step once the running tools are done. OpenCode then starts the next step with the message, which goes to agy as a
   * steering prompt while the turn keeps running.
   */
  private yieldForSteer(s: BridgeSession, turn: ActiveTurn): void {
    if (!turn.controller || turn.promptSettled || turn.activeNativeTools.size > 0) return
    if (![...s.inbox.values()].includes("steer")) return
    this.closeOpenBlocks(turn)
    this.emitPart(turn, {
      type: "finish",
      finishReason: { unified: "stop", raw: "steer" },
      usage: buildUsage(),
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
    })
    turn.yielded = true
    try {
      this.detachController(turn)?.close()
    } catch {}
  }

  /** Stops a turn that yielded for a message OpenCode then did not deliver, so agy never works on unseen. */
  async stopYieldedTurn(sessionID: string): Promise<void> {
    if (this.sessions.get(sessionID)?.activeTurn?.yielded) {
      await this.handleInterrupt(sessionID, "The waiting message was withdrawn")
    }
  }

  private detachController(turn: ActiveTurn): ReadableStreamDefaultController<LanguageModelV3StreamPart> | undefined {
    const ctrl = turn.controller
    turn.controller = undefined
    const cleanup = turn.controllerCleanup
    turn.controllerCleanup = undefined
    cleanup?.()
    return ctrl
  }

  private createBoundStream(
    s: BridgeSession,
    turn: ActiveTurn,
    abortSignal: AbortSignal | undefined,
    onStart: (controller: ReadableStreamDefaultController<LanguageModelV3StreamPart>) => void,
  ): ReadableStream<LanguageModelV3StreamPart> {
    let stepController: ReadableStreamDefaultController<LanguageModelV3StreamPart> | undefined
    return new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        stepController = controller
        turn.controller = controller
        if (abortSignal) {
          const onAbort = () => {
            if (turn.controller === stepController) {
              void this.handleInterrupt(s.sessionID, "Aborted")
            }
          }
          if (abortSignal.aborted) {
            onAbort()
          } else {
            abortSignal.addEventListener("abort", onAbort, { once: true })
            turn.controllerCleanup = () => abortSignal.removeEventListener("abort", onAbort)
          }
        }
        controller.enqueue({ type: "stream-start", warnings: [] })
        onStart(controller)
      },
      cancel: () => {
        if (turn.controller === stepController) {
          void this.handleInterrupt(s.sessionID, "Stream cancelled")
        }
      },
    })
  }

  private emitPart(turn: ActiveTurn, part: LanguageModelV3StreamPart): void {
    if (turn.controller) {
      try {
        turn.controller.enqueue(part)
        return
      } catch {}
    }
    turn.bufferedParts.push(part)
  }

  private closeOpenBlocks(turn: ActiveTurn): void {
    if (turn.openReasoningId) {
      const id = turn.openReasoningId
      turn.openReasoningId = undefined
      this.emitPart(turn, {
        type: "reasoning-end",
        id,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      })
    }
    if (turn.openTextId) {
      const id = turn.openTextId
      turn.openTextId = undefined
      this.emitPart(turn, {
        type: "text-end",
        id,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      })
    }
  }

  private finishControllerWithError(turn: ActiveTurn, error: Error): void {
    const ctrl = this.detachController(turn)
    if (!ctrl) {
      turn.bufferedParts.push({ type: "error", error })
      return
    }
    try {
      ctrl.enqueue({ type: "error", error })
      ctrl.close()
    } catch {}
  }

  private handleAcpUpdate(s: BridgeSession, update: AcpSessionUpdate): void {
    const kind = update.sessionUpdate
    if (s.compacting) {
      if (s.compactReply !== undefined && kind === "agent_message_chunk" && update.content && "text" in update.content) {
        s.compactReply = (s.compactReply + (update.content.text ?? "")).slice(0, 2000)
      }
      return
    }
    if (kind === "session_info_update" && typeof update.title === "string" && update.title.trim()) {
      const title = update.title.trim()
      if (s.lastTitleSent !== title && !s.titleUpdating) {
        // Only replace OpenCode's placeholder title, never one the user set, and remember the
        // suggestion only once the update succeeded so a failed update can be retried.
        s.titleUpdating = true
        Effect.runFork(
          Effect.suspend(() => this.ctx.session.get({ sessionID: s.sessionID as any })).pipe(
            Effect.flatMap((info) => {
              if (!info || typeof info !== "object" || !isDefaultSessionTitle((info as any).title)) {
                return Effect.void
              }
              return this.ctx.session.update({ sessionID: s.sessionID as any, title }).pipe(
                Effect.tap(() =>
                  Effect.sync(() => {
                    s.lastTitleSent = title
                  }),
                ),
              )
            }),
            Effect.catchCause(() => Effect.void),
            Effect.ensuring(
              Effect.sync(() => {
                s.titleUpdating = false
              }),
            ),
          ),
        )
      }
      return
    }

    if (kind === "usage_update") {
      const turn = s.activeTurn
      if (turn && typeof update.used === "number" && Number.isFinite(update.used) && update.used > 0) {
        const usage = update._meta?.antigravity?.turnUsage
        turn.contextUsage = {
          used: update.used,
          cumulative: usage && usageCounters(usage),
          previous: turn.contextUsage?.cumulative,
        }
      }
      return
    }

    const turn = s.activeTurn
    if (!turn || turn.abortedOnApiError) return

    if (kind === "agent_thought_chunk") {
      const text = (update.content as any)?.text
      if (typeof text !== "string" || text.length === 0) return
      if (turn.openTextId) {
        const tid = turn.openTextId
        turn.openTextId = undefined
        this.emitPart(turn, {
          type: "text-end",
          id: tid,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })
      }
      if (!turn.openReasoningId) {
        turn.openReasoningId = `r_${++turn.partSeq}`
        this.emitPart(turn, {
          type: "reasoning-start",
          id: turn.openReasoningId,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })
      }
      this.emitPart(turn, {
        type: "reasoning-delta",
        id: turn.openReasoningId,
        delta: text,
      })
      return
    }

    if (kind === "agent_message_chunk") {
      const text = (update.content as any)?.text
      if (typeof text !== "string" || text.length === 0) return

      if (STREAMED_API_ERROR_PATTERN.test(text)) {
        turn.abortedOnApiError = true
        const bannerLine = text.trimStart().split(/\r?\n/, 1)[0] ?? text
        if (isGlobalBreakerError(bannerLine)) {
          // Fatal/auth-level: trip the global breaker and tear the session down.
          const rec = this.tripCircuitBreaker(text, "global")
          s.lastError = rec.reason
          void this.runStorageRemove(s.sessionID)

          const proc = s.proc
          const sid = s.acpSessionId
          s.proc = undefined
          s.acpSessionId = undefined
          s.lastModelId = undefined
          s.lastModeApplied = undefined
          s.settlingPrompt = undefined
          if (proc) {
            this.intentionallyDisposed.add(proc)
            this.activeProcs.delete(proc)
            if (!proc.isClosed) {
              if (sid) proc.notifyCancel(sid)
              proc.killImmediate()
            }
          }

          this.finishTurnCleanStop(
            s,
            turn,
            `Antigravity ACP halted immediately after 1st upstream error to prevent retry loops:\n${text.trim()}`,
            "api_error_halted",
          )
        } else {
          // Model-pool quota: trip only this model's bucket and keep the live
          // session intact (proc, acpSessionId, and storage all preserved) so
          // switching to a healthy model in another pool resumes seamlessly.
          const bucket = quotaBucketForModel(s.lastModelId ?? "")
          const rec = this.tripCircuitBreaker(text, bucket)
          s.lastError = rec.reason
          if (s.proc && !s.proc.isClosed && s.acpSessionId) {
            s.proc.notifyCancel(s.acpSessionId)
          }

          this.finishTurnCleanStop(
            s,
            turn,
            `Antigravity ACP halted this turn on a ${bucket} quota error (60s cooldown for ${bucket} models — other model pools are unaffected, switch models to continue immediately):\n${text.trim()}`,
            "quota_cooldown",
          )
        }
        this.notifyChanged(s.sessionID)
        return
      }

      if (turn.openReasoningId) {
        const rid = turn.openReasoningId
        turn.openReasoningId = undefined
        this.emitPart(turn, {
          type: "reasoning-end",
          id: rid,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })
      }
      if (!turn.openTextId) {
        turn.openTextId = `t_${++turn.partSeq}`
        this.emitPart(turn, {
          type: "text-start",
          id: turn.openTextId,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })
      }
      this.emitPart(turn, {
        type: "text-delta",
        id: turn.openTextId,
        delta: text,
      })
      return
    }

    if (kind === "tool_call" || kind === "tool_call_update") {
      const callId = String(update.toolCallId ?? "")
      if (!callId || turn.relayedUpdateIds.has(callId)) return

      const status = String(update.status ?? "")
      // OpenCode requires the result to use the name emitted on the call.
      let displayName = turn.activeNativeTools.get(callId)
      if (displayName === undefined) {
        const name = String(update.name ?? update.kind ?? "tool")
        // Relayed MCP calls already have their own OpenCode tool parts.
        if (s.codeModeEnabled && isOpenCodeRelayTool(name, update.rawInput ?? update.args)) {
          turn.relayedUpdateIds.add(callId)
          return
        }
        if (kind !== "tool_call") return

        this.closeOpenBlocks(turn)
        const rawInput = update.rawInput ?? update.args ?? {}
        const { toolName, input } = mapNativeTool(name, update.kind, rawInput)
        displayName = toolName
        turn.activeNativeTools.set(callId, displayName)
        logNativeTool(name, update.kind, rawInput, displayName)
        const jsonInput = JSON.stringify(
          toolName === "bash" && typeof update.title === "string" && update.title.trim()
            ? { ...(input as Record<string, unknown>), description: update.title }
            : input,
        )
        ;(turn.nativeToolText ??= new Map()).set(callId, `${name}\n${update.title ?? ""}\n${JSON.stringify(rawInput)}`)
        this.emitPart(turn, {
          type: "tool-input-start",
          id: callId,
          toolName: displayName,
          providerExecuted: true,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })
        this.emitPart(turn, {
          type: "tool-input-delta",
          id: callId,
          delta: jsonInput,
        })
        this.emitPart(turn, {
          type: "tool-input-end",
          id: callId,
        })
        this.emitPart(turn, {
          type: "tool-call",
          toolCallId: callId,
          toolName: displayName,
          input: jsonInput,
          providerExecuted: true,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })
      }

      if (status === "completed" || status === "failed" || status === "error" || status === "cancelled") {
        turn.activeNativeTools.delete(callId)
        const isError = status !== "completed"
        const resultPayload = extractToolContentText(update)
        this.emitPart(turn, {
          type: "tool-result",
          toolCallId: callId,
          toolName: displayName,
          result: (resultPayload ?? { status }) as any,
          isError,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })

        // If any relayed OpenCode tool calls were waiting for this native tool to settle, flush them now!
        if (turn.pendingMcpCalls.size > 0) {
          this.tryFlushToolCalls(s, turn)
        } else {
          this.yieldForSteer(s, turn)
        }
      }
    }
  }

  /** Closes agy's ask_question call; the OpenCode question part shows the answer. */
  private settleNativeToolForUserInput(turn: ActiveTurn, toolCallId: string): void {
    const toolName = turn.activeNativeTools.get(toolCallId)
    if (toolName === undefined) return
    turn.activeNativeTools.delete(toolCallId)
    turn.relayedUpdateIds.add(toolCallId)
    this.emitPart(turn, {
      type: "tool-result",
      toolCallId,
      toolName,
      result: { status: "asked", message: "Asked the user with OpenCode's question tool." },
      isError: false,
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
    })
  }

  private finishUnconfirmedNativeTools(turn: ActiveTurn): void {
    for (const [toolCallId, toolName] of turn.activeNativeTools) {
      this.emitPart(turn, {
        type: "tool-result",
        toolCallId,
        toolName,
        result: {
          status: "unknown",
          message: "ACP did not report a final status for this tool call.",
        },
        isError: true,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      })
    }
    turn.activeNativeTools.clear()
  }

  private finalizeTurnStop(s: BridgeSession, turn: ActiveTurn): void {
    if (turn.flushTimer) {
      clearTimeout(turn.flushTimer)
      turn.flushTimer = undefined
    }
    for (const call of turn.pendingMcpCalls.values()) {
      if (!call.resolved) {
        call.resolved = true
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
        call.resolve({
          content: [{ type: "text", text: "Turn ended before OpenCode tool dispatch." }],
          isError: true,
        })
      } else {
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
      }
    }
    turn.pendingMcpCalls.clear()
    turn.dispatchedCallIds.clear()

    this.closeOpenBlocks(turn)
    this.finishUnconfirmedNativeTools(turn)

    const stopReason = turn.promptResult?.stopReason
    const unified: LanguageModelV3FinishReason["unified"] =
      stopReason === "max_tokens" ? "length" : "stop"

    this.emitPart(turn, {
      type: "finish",
      finishReason: { unified, raw: stopReason ?? "end_turn" },
      usage: buildUsage(turn.promptResult?.usage, turn.contextUsage),
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
    })

    const ctrl = this.detachController(turn)
    try {
      ctrl?.close()
    } catch {}
    if (s.activeTurn === turn) {
      s.activeTurn = undefined
    }
    this.notifyChanged(s.sessionID)
  }

  private async generateIsolated(modelID: string, variant: string | undefined, options: LanguageModelV3CallOptions) {
    await this.loadPersistedCooldown()
    if (this.cooldownForModel(modelID)) throw new Error("Antigravity ACP cooldown active")
    const chunks: string[] = []
    const onUpdate = (_: string, update: AcpSessionUpdate) => {
      if (update.sessionUpdate === "agent_message_chunk" && update.content && "text" in update.content) {
        if (update.content.text) chunks.push(update.content.text)
      }
    }
    return this.withTemporaryProcess(this.defaultCwd, options.abortSignal, onUpdate, async (proc) => {
      const { sessionId } = await proc.newSession({ cwd: this.defaultCwd, mcpServers: [] })
      try {
        const target = resolveAcpModelTarget(this.catalog, modelID, variant)
        await proc.setModel(sessionId, target.acpModelId)
        await proc.setMode(sessionId, "plan")
        const result = await proc.prompt(sessionId, buildTextOnlyHandoffPromptBlocks(options.prompt), {
          signal: options.abortSignal,
          timeoutMs: 120_000,
        })
        if (result.stopReason !== "end_turn" && result.stopReason !== "max_tokens") {
          throw new Error(`Antigravity generation stopped: ${result.stopReason ?? "unknown"}`)
        }
        return this.createImmediateTextStream(chunks.join(""), result.stopReason, buildUsage(result.usage))
      } finally {
        await proc.closeSession(sessionId).catch(() => {})
      }
    })
  }

  private createImmediateTextStream(
    text: string,
    rawFinish: string,
    usage?: LanguageModelV3Usage,
  ): ReadableStream<LanguageModelV3StreamPart> {
    // Only local statuses lack usage. Keep them out of history handoffs.
    const id = "t_1"
    const localMeta = usage ? {} : { providerMetadata: { [ACP_PROVIDER_ID]: { localStatus: true } } }
    return new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        controller.enqueue({ type: "stream-start", warnings: [] })
        controller.enqueue({
          type: "text-start",
          id,
          ...localMeta,
        })
        controller.enqueue({ type: "text-delta", id, delta: text })
        controller.enqueue({
          type: "text-end",
          id,
          ...localMeta,
        })
        controller.enqueue({
          type: "finish",
          finishReason: { unified: rawFinish === "max_tokens" ? "length" : "stop", raw: rawFinish },
          usage: usage ?? buildUsage(),
          ...localMeta,
        })
        controller.close()
      },
    })
  }

  createLanguageModel(modelID: string): LanguageModelV3 {
    const bridge = this
    return {
      specificationVersion: "v3",
      provider: ACP_PROVIDER_ID,
      modelId: modelID,
      supportedUrls: {},
      async doGenerate(options: LanguageModelV3CallOptions) {
        const { stream } = await this.doStream(options)
        const reader = stream.getReader()
        const texts: string[] = []
        const reasonings: string[] = []
        let finishReason: LanguageModelV3FinishReason = { unified: "stop", raw: "stop" }
        let usage: LanguageModelV3Usage = buildUsage()

        while (true) {
          const { done, value } = await reader.read()
          if (done) break
          if (value.type === "text-delta") texts.push(value.delta)
          else if (value.type === "reasoning-delta") reasonings.push(value.delta)
          else if (value.type === "finish") {
            finishReason = value.finishReason
            usage = value.usage
          } else if (value.type === "error") {
            throw value.error
          }
        }
        const content: any[] = []
        if (reasonings.length > 0) content.push({ type: "reasoning", text: reasonings.join("") })
        if (texts.length > 0) content.push({ type: "text", text: texts.join("") })
        return {
          content,
          finishReason,
          usage,
          warnings: [],
        }
      },
      async doStream(options: LanguageModelV3CallOptions) {
        options.abortSignal?.throwIfAborted()
        if (bridge.disposed) {
          return {
            stream: bridge.createImmediateTextStream(
              "Antigravity ACP plugin was disabled or reloaded. Send a new message to continue.",
              "plugin_disposed",
            ),
          }
        }
        const hdrs = options.headers ?? {}
        const sessionID = String(hdrs["x-opencode-session-id"] ?? "__default__")
        const variant = String(hdrs["x-opencode-variant"] ?? "") || undefined
        // Route before looking up or superseding a live turn, including one
        // parked on an OpenCode tool. Older hosts omit the kind on primary calls.
        const kind = hdrs["x-opencode-request-kind"] ?? "primary"
        if (kind === "generate") return { stream: await bridge.generateIsolated(modelID, variant, options) }
        if (kind !== "primary") throw new Error(`Unhandled Antigravity auxiliary request: ${kind}`)
        const s = bridge.getOrCreateSession(sessionID)
        s.idleSince = undefined

        // Check if this is an OpenCode tool-result continuation step for an active ACP turn
        const existingTurn = s.activeTurn
        if (existingTurn && (existingTurn.dispatchedCallIds.size > 0 || existingTurn.yielded)) {
          const matchedResults = extractToolResultsFromPrompt(
            options.prompt,
            existingTurn.dispatchedCallIds,
          )
          const resumesYield =
            existingTurn.yielded &&
            resolveAcpModelTarget(bridge.catalog, modelID, variant).acpModelId === s.lastModelId
          if (matchedResults.size > 0 || resumesYield) {
            existingTurn.yielded = false
            s.deliveredCalls = new Set(matchedResults.keys())
            const steerBlocks = userInputBlocks(unsentUserInputs(options.prompt, s.sentUserInputs ?? 0))
            const stream = bridge.createBoundStream(s, existingTurn, options.abortSignal, (controller) => {
              while (existingTurn.bufferedParts.length > 0) {
                controller.enqueue(existingTurn.bufferedParts.shift()!)
              }

              // Feed OpenCode's tool results back into the waiting HTTP MCP calls
              for (const callId of [...existingTurn.dispatchedCallIds]) {
                existingTurn.dispatchedCallIds.delete(callId)
                const pending = existingTurn.pendingMcpCalls.get(callId)
                if (!pending) continue
                existingTurn.pendingMcpCalls.delete(callId)
                if (!pending.resolved) {
                  pending.resolved = true
                  try {
                    pending.abortCleanup?.()
                  } catch {}
                  pending.abortCleanup = undefined
                  const res = matchedResults.get(callId) ?? {
                    text: "Tool result missing for " + callId,
                    isError: true,
                  }
                  pending.resolve({
                    content: [{ type: "text", text: res.text }],
                    isError: res.isError,
                  })
                } else {
                  try {
                    pending.abortCleanup?.()
                  } catch {}
                  pending.abortCleanup = undefined
                }
              }

              if (steerBlocks.length > 0 && !existingTurn.promptError) {
                existingTurn.steer?.(steerBlocks, countUserInputs(options.prompt))
              }
              if (existingTurn.promptSettled) {
                if (existingTurn.promptError) {
                  bridge.finishControllerWithError(existingTurn, existingTurn.promptError)
                  s.activeTurn = undefined
                } else {
                  bridge.finalizeTurnStop(s, existingTurn)
                }
              } else if (!existingTurn.flushTimer && existingTurn.pendingMcpCalls.size > 0) {
                bridge.scheduleFlushToolCalls(s, existingTurn)
              }
            })
            return { stream }
          }

          // Mismatched turn (user interrupted & sent new prompt): tear down stale activeTurn
          await bridge.handleInterrupt(sessionID, "Superseded by new prompt")
        } else if (existingTurn) {
          await bridge.handleInterrupt(sessionID, "Superseded by new prompt")
        }

        if (isSyntheticRestartAfterError(options.prompt)) {
          return {
            stream: bridge.createImmediateTextStream(
              "Skipped auto-resume after server restart because the previous Antigravity turn halted on an API error. Send a new message when ready.",
              "restart_skipped",
            ),
          }
        }

        await bridge.loadPersistedCooldown()
        if (s.compacting) {
          await s.compacting
          options.abortSignal?.throwIfAborted()
        }

        // Per-pool breaker: the global cooldown blocks everything, otherwise
        // only the current turn's quota pool is gated — switching pools works
        // with zero lockout.
        const activeCooldown = bridge.cooldownForModel(modelID)
        if (activeCooldown) {
          const secs = Math.ceil((activeCooldown.until - Date.now()) / 1000)
          return {
            stream: bridge.createImmediateTextStream(
              `Antigravity ACP cooldown active (${secs}s remaining) after upstream API error (${activeCooldown.reason}) to protect your account from retry loops.`,
              "circuit_open",
            ),
          }
        }

        // A real turn is starting on this session: it is no longer an idle
        // warmed session, so drop it from the LRU pool (eviction only bounds
        // sessions that never ran a turn).
        bridge.untrackWarmedIdle(sessionID)

        // Foreground reservation: protects `s.proc` from idle-LRU eviction
        // while ensureAcpSession / setModel await. Released once s.activeTurn
        // is installed (which then protects the session) or on early exit.
        s.foregroundCount = (s.foregroundCount ?? 0) + 1
        try {
          // A quota-cancelled prompt resolves asynchronously server-side; don't
        // fire a new prompt on the same live proc until the previous one has
        // settled. `s.settlingPrompt` stays installed as the shared recovery
        // barrier until the cancelled prompt settles OR the wedged proc is
        // replaced (including storage cleanup) — it is never cleared before
        // awaiting, so concurrent follow-ups all join the same barrier instead
        // of racing past it. Bounded wait — a wedged proc is torn down instead.
        // The wait is tied to the exact proc + startGeneration that owned the
        // prompt: only that owner is disposed, and only if still current.
        const settling = s.settlingPrompt
        const settlingProc = s.proc
        const settlingGeneration = s.startGeneration
        if (settling) {
          let settleTimer: ReturnType<typeof setTimeout> | undefined
          const hung = await Promise.race([
            settling.then(
              () => false,
              () => false,
            ),
            new Promise<true>((resolve) => {
              settleTimer = setTimeout(() => resolve(true), SETTLING_PROMPT_TIMEOUT_MS)
            }),
          ])
          if (settleTimer) clearTimeout(settleTimer)
          if (hung) {
            if (
              settlingProc &&
              !settlingProc.isClosed &&
              s.proc === settlingProc &&
              s.startGeneration === settlingGeneration &&
              s.settlingPrompt === settling
            ) {
              bridge.intentionallyDisposed.add(settlingProc)
              bridge.activeProcs.delete(settlingProc)
              s.proc = undefined
              s.acpSessionId = undefined
              // Drop cached model/mode targets so the replacement proc below
              // is (re)configured instead of inheriting the wedged state.
              s.lastModelId = undefined
              s.lastModeApplied = undefined
              s.lastError =
                "Previous Antigravity prompt did not settle in time; started a fresh session."
              // Await the removal so the replacement session below never
              // resumes the wedged id, even if storage is slow.
              await bridge.runStorageRemove(sessionID)
              try {
                await settlingProc.dispose()
              } catch {}
              // Replaced (including storage cleanup): release the barrier.
              if (s.settlingPrompt === settling) s.settlingPrompt = undefined
            }
          }
          // Settled path: the tracked prompt clears `s.settlingPrompt` itself
          // on settle; the barrier stays until it does, so a concurrent
          // follow-up still joins it rather than racing past.
        }

        // The settling prompt may have tripped a pool breaker while we waited:
        // recheck AFTER the barrier (and before ensureAcpSession) so the
        // follow-up is blocked for that pool while unrelated pools proceed.
        {
          const postSettleCooldown = bridge.cooldownForModel(modelID)
          if (postSettleCooldown) {
            const secs = Math.ceil((postSettleCooldown.until - Date.now()) / 1000)
            return {
              stream: bridge.createImmediateTextStream(
                `Antigravity ACP cooldown active (${secs}s remaining) after upstream API error (${postSettleCooldown.reason}) to protect your account from retry loops.`,
                "circuit_open",
              ),
            }
          }
        }

        // T3-Code-style create_with_handoff (v0.2.0): never hit a thread lock.
        // Normal ACP-to-ACP flow (no unseen non-ACP turns) uses the raw thin
        // prompt; switching back after normal-model turns starts a fresh agy
        // session on the SAME live proc (no respawn/re-auth) and sends a
        // plain-text-only handoff (no tool/reasoning replay).
        const needsHandoff = hasUnseenNonAcpAssistantHistory(options.prompt)
        if (needsHandoff) {
          await bridge.softResetForHandoff(sessionID)
        }

        // A failed resume ends the turn with a status message: a rejected stream would be retried by OpenCode Core.
        const resumeFailedResponse = (err: unknown) => {
          if (!(err instanceof AcpResumeFailedError)) return undefined
          const msg = `Could not resume the Antigravity session: ${err.message}. Send another message to try again, or run /agy-reset to start a fresh session.`
          s.lastError = msg
          bridge.notifyChanged(sessionID)
          return { stream: bridge.createImmediateTextStream(msg, "resume_failed") }
        }

        let ensured: { proc: AcpProcess; acpSessionId: string; freshSession: boolean }
        try {
          ensured = await bridge.ensureAcpSession(s)
        } catch (err) {
          if (err instanceof PluginDisposedError || bridge.disposed) {
            return {
              stream: bridge.createImmediateTextStream(
                "Antigravity ACP plugin was disabled or reloaded. Send a new message to continue.",
                "plugin_disposed",
              ),
            }
          }
          if (err instanceof AgyNotFoundError || (err as NodeJS.ErrnoException)?.code === "ENOENT") {
            const msg = err instanceof Error ? err.message : String(err)
            s.lastError = msg
            bridge.notifyChanged(sessionID)
            return {
              stream: bridge.createImmediateTextStream(msg, "agy_unavailable"),
            }
          }
          const failed = resumeFailedResponse(err)
          if (failed) return failed
          throw err
        }
        let { proc, acpSessionId, freshSession } = ensured
        if (freshSession) s.pendingFreshHandoff = true
        let ensuredGeneration = s.startGeneration

        // Apply model + thinking level target
        const target = resolveAcpModelTarget(bridge.catalog, modelID, variant)
        const applyModelTarget = async (): Promise<void> => {
          if (s.lastModelId !== target.acpModelId) {
            try {
              await proc.setModel(acpSessionId, target.acpModelId)
            } catch {
              // Fallback to configOptions if combined ID isn't accepted on a model update
              await proc.setConfigOption(acpSessionId, "model", target.baseModelId).catch(() => {})
              if (target.thoughtLevel) {
                await proc
                  .setConfigOption(acpSessionId, "thought_level", target.thoughtLevel)
                  .catch(() => {})
              }
            }
            s.lastModelId = target.acpModelId
          }
        }
        await applyModelTarget()

        // A resetSession landing during setModel disposes `proc` and clears the
        // session: revalidate BEFORE installing s.activeTurn or calling
        // proc.prompt. If the session moved on, retry setup with the current
        // session rather than prompting a disposed process. Empty session
        // slots (test-injected ensure stubs that return without installing)
        // are not stale — only a generation bump or a *different* installed
        // proc/id indicates a reset raced us.
        const isStaleInstall = (): boolean =>
          s.startGeneration !== ensuredGeneration ||
          (s.proc !== undefined && s.proc !== proc) ||
          (s.acpSessionId !== undefined && s.acpSessionId !== acpSessionId)
        if (isStaleInstall()) {
          let retry: Awaited<ReturnType<typeof bridge.ensureAcpSession>>
          try {
            retry = await bridge.ensureAcpSession(s)
          } catch (err) {
            const failed = resumeFailedResponse(err)
            if (failed) return failed
            throw err
          }
          proc = retry.proc
          acpSessionId = retry.acpSessionId
          freshSession = freshSession || retry.freshSession
          if (retry.freshSession) s.pendingFreshHandoff = true
          ensuredGeneration = s.startGeneration
          await applyModelTarget()
          if (isStaleInstall()) {
            throw new StaleAcpStartError()
          }
        }

        // T3-Code-style create_with_handoff: plain-text-only history when
        // switching back after normal-model turns, else raw thin prompt.
        // Zero outer system prompt, zero tool schemas, zero tool/reasoning replay.
        // Fallback: if session/resume failed on an existing ACP thread, the fresh
        // session/new owns no history — hand off prior turns as plain text so the
        // earlier conversation isn't silently lost. Brand-new conversations (a
        // single user turn, nothing prior) stay on the raw thin prompt.
        // pendingFreshHandoff covers the warm path: the fresh install happened
        // in an earlier call, so this turn consumes the flag to restore history.
        const nonSystemTurnCount = options.prompt.filter((m) => m.role !== "system").length
        const hadPendingFresh = s.pendingFreshHandoff === true
        // A cancelled setup can leave a fresh session installed without its
        // first prompt. On retry pendingFreshHandoff still triggers the handoff.
        const hadFreshStart = freshSession || hadPendingFresh
        if (hadPendingFresh && !freshSession) {
          // Warm-installed fresh session deferred its storage write: persist
          // on its first real turn.
          await bridge.runStorageSet(sessionID, acpSessionId)
        }
        options.abortSignal?.throwIfAborted()
        const interrupted = needsHandoff ? undefined : findInterruptedTurn(options.prompt, s.deliveredCalls)
        const promptBlocks =
          needsHandoff || (hadFreshStart && nonSystemTurnCount > 1)
            ? buildTextOnlyHandoffPromptBlocks(options.prompt, { maxChars: 16_000, interrupted })
            : (interrupted?.blocks ?? buildThinAcpPromptBlocks(options.prompt))
        // Messages that arrived together, e.g. two sent while the last answer was being written, all go out.
        const unsent = s.sentUserInputs === undefined ? [] : unsentUserInputs(options.prompt, s.sentUserInputs)
        if (!needsHandoff && !hadFreshStart && !interrupted && unsent.length > 1) {
          promptBlocks.splice(0, promptBlocks.length, ...userInputBlocks(unsent))
        }

        const turn: ActiveTurn = {
          bufferedParts: [],
          partSeq: 0,
           activeNativeTools: new Map(),
          relayedUpdateIds: new Set(),
          pendingMcpCalls: new Map(),
          dispatchedCallIds: new Set(),
          promptSettled: false,
        }
        s.activeTurn = turn
        bridge.notifyChanged(sessionID)

        const stream = bridge.createBoundStream(s, turn, options.abortSignal, () => {
          if (options.abortSignal?.aborted) return
          s.pendingFreshHandoff = undefined
          // Consumed here but persisted only after the prompt settles
          // successfully: a failed first prompt retries with the preamble.
          let consumedPreambleSessionId: string | undefined
          if (s.pendingPreambleSessionId === acpSessionId) {
            consumedPreambleSessionId = acpSessionId
            s.pendingPreambleSessionId = undefined
            const preamble = bridge.readPreamble(s.sessionID, s.cwd)
            if (preamble !== undefined) promptBlocks.unshift({ type: "text", text: preamble })
          }
          // A steering prompt replaces the running one: agy settles the old request right away and reports the rest of
          // the turn on the new request. Only the latest request may therefore end the turn.
          let latest = 0
          let settled = Promise.resolve()
          const watchPrompt = (pending: Promise<AcpPromptResult>): void => {
            const request = ++latest
            turn.promptSettled = false
            // Track the in-flight prompt so a follow-up turn waits for a
            // cancelled prompt to settle server-side before sending a new one
            // on the same live proc. Never rejects; clears itself on settle.
            const tracked: Promise<void> = Promise.allSettled([settled, pending]).then(() => {
              if (s.settlingPrompt === tracked) s.settlingPrompt = undefined
            })
            settled = tracked
            s.settlingPrompt = tracked
            pending
              .then((res) => {
                if (turn.abortedOnApiError || bridge.disposed) return
                if (consumedPreambleSessionId !== undefined) {
                  // Fire-and-forget like before: settling has happened, and an
                  // await here would delay turn teardown by storage round-trips.
                  void bridge.runPreambleDeliveredSet(s.sessionID, consumedPreambleSessionId)
                  consumedPreambleSessionId = undefined
                }
                if (request !== latest) return
                turn.promptSettled = true
                turn.promptResult = res
                s.lastError = null
                if (turn.flushTimer) {
                  clearTimeout(turn.flushTimer)
                  turn.flushTimer = undefined
                }
                for (const [id, call] of turn.pendingMcpCalls) {
                  if (call.emittedToOpenCode || call.userQuestion) continue
                  turn.pendingMcpCalls.delete(id)
                  try { call.abortCleanup?.() } catch {}
                  call.abortCleanup = undefined
                  if (!call.resolved) {
                    call.resolved = true
                    call.resolve({
                      content: [{ type: "text", text: "Turn ended before OpenCode tool dispatch." }],
                      isError: true,
                    })
                  }
                }
                // Wait if any OpenCode tool call is still mid-roundtrip (shouldn't happen before HTTP reply, unless aborted)
                if (turn.dispatchedCallIds.size === 0 && turn.controller) {
                  bridge.finalizeTurnStop(s, turn)
                }
              })
              .catch((err) => {
                if (turn.abortedOnApiError || bridge.disposed || err instanceof SteerUndeliveredError) return
                if (consumedPreambleSessionId !== undefined && s.acpSessionId === consumedPreambleSessionId) {
                  // The first prompt never settled on a live session: re-arm so
                  // the retry still carries the preamble.
                  s.pendingPreambleSessionId = consumedPreambleSessionId
                }
                const error = err instanceof Error ? err : new Error(String(err))
                if (request !== latest && !API_ERROR_ABORT_PATTERN.test(error.message)) return
                turn.promptSettled = true
                turn.promptError = error

                if (API_ERROR_ABORT_PATTERN.test(error.message)) {
                  turn.abortedOnApiError = true
                  if (isGlobalBreakerError(error.message)) {
                    // Fatal/auth-level: trip the global breaker and tear the session down.
                    const rec = bridge.tripCircuitBreaker(error.message, "global")
                    s.lastError = rec.reason
                    void bridge.runStorageRemove(sessionID)
                    bridge.intentionallyDisposed.add(proc)
                    bridge.activeProcs.delete(proc)
                    if (s.proc === proc) {
                      s.proc = undefined
                      s.acpSessionId = undefined
                    }
                    s.lastModelId = undefined
                    s.lastModeApplied = undefined
                    s.settlingPrompt = undefined
                    proc.killImmediate()
                    bridge.finishTurnCleanStop(
                      s,
                      turn,
                      `Antigravity ACP halted immediately after upstream API error to prevent retry loops:\n${error.message}`,
                      "api_error_halted",
                    )
                  } else {
                    // Model-pool quota: trip only this turn's bucket; keep the
                    // live proc, session id, and storage so a healthy pool
                    // resumes the same session seamlessly.
                    const rec = bridge.tripCircuitBreaker(
                      error.message,
                      quotaBucketForModel(s.lastModelId ?? modelID),
                    )
                    s.lastError = rec.reason
                    if (!proc.isClosed) {
                      proc.notifyCancel(acpSessionId)
                    }
                    bridge.finishTurnCleanStop(
                      s,
                      turn,
                      `Antigravity ACP halted this turn on a quota error (60s cooldown for this model pool — other pools are unaffected, switch models to continue immediately):\n${error.message}`,
                      "quota_cooldown",
                    )
                  }
                  bridge.notifyChanged(sessionID)
                  return
                }

                if (turn.flushTimer) {
                  clearTimeout(turn.flushTimer)
                  turn.flushTimer = undefined
                }
                for (const c of turn.pendingMcpCalls.values()) {
                  if (!c.resolved) {
                    c.resolved = true
                    try {
                      c.abortCleanup?.()
                    } catch {}
                    c.abortCleanup = undefined
                    c.resolve({ content: [{ type: "text", text: error.message }], isError: true })
                  } else {
                    try {
                      c.abortCleanup?.()
                    } catch {}
                    c.abortCleanup = undefined
                  }
                }
                turn.pendingMcpCalls.clear()
                turn.dispatchedCallIds.clear()

                s.lastError = error.message
                bridge.finishControllerWithError(turn, error)
                if (s.activeTurn === turn) s.activeTurn = undefined
                bridge.notifyChanged(sessionID)
              })
          }

          // Resolves once agy has taken the previous message, so a refused one is never overtaken by the next.
          let accepted = Promise.resolve()
          turn.steer = (blocks, userInputs) => {
            const running = settled
            const previous = accepted
            let accept!: () => void
            accepted = new Promise((resolve) => (accept = resolve))
            const sentBefore = s.sentUserInputs ?? 0
            s.sentUserInputs = userInputs

            const send = async (): Promise<AcpPromptResult> => {
              await previous
              let runningSettled = false
              void running.then(() => {
                runningSettled = true
              })
              for (;;) {
                // Let the answer that OpenCode just returned reach agy first.
                await new Promise((resolve) => setTimeout(resolve, 0))
                if (s.activeTurn !== turn || turn.abortedOnApiError || bridge.disposed || proc.isClosed) {
                  // The next prompt picks the message up again.
                  s.sentUserInputs = Math.min(s.sentUserInputs ?? 0, sentBefore)
                  throw new SteerUndeliveredError()
                }
                let refused = false
                const request = proc.prompt(acpSessionId, blocks)
                void running.then(() => {
                  if (!refused) accept()
                })
                try {
                  return await request
                } catch (err) {
                  const message = err instanceof Error ? err.message : String(err)
                  const waiting = STEER_WAITING_PATTERN.test(message)
                  if (!waiting && (runningSettled || API_ERROR_ABORT_PATTERN.test(message))) throw err
                  // The running prompt goes on. Any other refusal means this agy cannot steer, so the message goes out
                  // as the next prompt.
                  refused = true
                  const retry = waiting ? [new Promise<void>((resolve) => setTimeout(resolve, STEER_RETRY_MS))] : []
                  await Promise.race([running, ...retry])
                }
              }
            }
            watchPrompt(send().finally(accept))
          }

          s.sentUserInputs = countUserInputs(options.prompt)
          watchPrompt(proc.prompt(acpSessionId, promptBlocks))
        })

        return { stream }
        } finally {
          s.foregroundCount = Math.max(0, (s.foregroundCount ?? 1) - 1)
        }
      },
    }
  }
}
