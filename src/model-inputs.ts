interface Catalog {
  get(provider: string): {
    models: ReadonlyMap<string, { capabilities: { input: readonly string[] } }>
  } | undefined
}

// Use first-party definitions, not a reseller's transport-specific capabilities.
export function modelInputs(catalog: Catalog, id: string): string[] {
  for (const provider of ["google", "anthropic", "openai"]) {
    const model = catalog.get(provider)?.models.get(id)
    if (!model) continue
    return ["text", "image", "audio"].filter(kind =>
      model.capabilities.input.some(input => input === kind || input.startsWith(`${kind}/`)),
    )
  }
  return ["text", "image"]
}
