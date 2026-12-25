import { stripUnsafeInternalLines, UNSAFE_INTERNAL_SIGNATURE } from "./history-sanitizer.js"

export const MAX_INSTRUCTION_BYTES = 2048

/**
 * Renders the instructions that clients attached to an OpenCode session through its instruction entries API, in the
 * same format OpenCode uses. Entries that no longer fit are left out whole, because half an instruction can mislead.
 */
export function renderSessionInstructions(entries: readonly { readonly key: string; readonly value: unknown }[]) {
  const blocks: string[] = []
  const skipped: string[] = []
  let size = 0
  for (const { key, value } of entries) {
    const raw = typeof value === "string" ? value : JSON.stringify(value, null, 2)
    const text = UNSAFE_INTERNAL_SIGNATURE.test(raw) ? stripUnsafeInternalLines(raw) : raw
    if (!text.trim()) continue
    const block = `<context key="${key}">\n${text}\n</context>`
    const bytes = Buffer.byteLength(block) + (blocks.length ? 2 : 0)
    if (size + bytes > MAX_INSTRUCTION_BYTES) {
      skipped.push(key)
      continue
    }
    size += bytes
    blocks.push(block)
  }
  return { text: blocks.join("\n\n"), skipped }
}
