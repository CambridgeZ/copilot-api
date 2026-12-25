import { builtinProviderModelRegistry } from "~/lib/builtin-provider-models"
import type { ModelConfig, ResolvedProviderConfig } from "~/lib/config"
import { resolveSupportedReasoningEffort } from "~/lib/reasoning-effort"
import type {
  ChatCompletionChunk,
  ChatCompletionResponse,
  ChatCompletionsPayload,
  GoogleExtraContent,
  Message,
} from "~/lib/types/chat-completions"

export const GOOGLE_AI_STUDIO_BASE_URL =
  "https://generativelanguage.googleapis.com/v1beta/openai"

const GOOGLE_AI_STUDIO_HOST = "generativelanguage.googleapis.com"
const GOOGLE_DIRECT_ENDPOINT_PATH_PATTERN =
  /(?:^|\/)v1(?:beta|alpha)?\/openai(?:\/(?:chat\/completions|responses))?$/iu
const DEFAULT_GOOGLE_REASONING_EFFORTS = ["minimal", "low", "medium", "high"]

export interface GoogleAIStudioStreamState {
  pendingThoughtSignature?: string
  emittedThoughtSignature: boolean
}

export const createGoogleAIStudioStreamState =
  (): GoogleAIStudioStreamState => ({
    emittedThoughtSignature: false,
  })

export const isGoogleAIStudioDirectEndpointUrl = (baseUrl: string): boolean => {
  try {
    const pathname = new URL(baseUrl).pathname.replace(/\/+$/u, "")
    return GOOGLE_DIRECT_ENDPOINT_PATH_PATTERN.test(pathname)
  } catch {
    return false
  }
}

export const isGoogleAIStudioProvider = (
  providerConfig: Pick<ResolvedProviderConfig, "name" | "baseUrl">,
): boolean => {
  if (providerConfig.name === "google") {
    return true
  }

  try {
    if (
      new URL(providerConfig.baseUrl).hostname.toLowerCase()
      === GOOGLE_AI_STUDIO_HOST
    ) {
      return true
    }
  } catch {
    // Fall through to path check.
  }

  return isGoogleAIStudioDirectEndpointUrl(providerConfig.baseUrl)
}

export const normalizeGoogleAIStudioModelId = (modelId: string): string =>
  modelId.trim().replace(/^models\//u, "")

export const normalizeGoogleAIStudioModelRecord = (
  record: Record<string, unknown>,
): Record<string, unknown> => {
  const id = record.id
  const name = record.name
  const normalizedId =
    typeof id === "string" ? normalizeGoogleAIStudioModelId(id) : undefined
  const normalizedName =
    typeof name === "string" && name.startsWith("models/") ?
      normalizeGoogleAIStudioModelId(name)
    : undefined

  const idChanged = normalizedId !== undefined && normalizedId !== id
  const nameChanged = normalizedName !== undefined && normalizedName !== name
  if (!idChanged && !nameChanged) {
    return record
  }

  return {
    ...record,
    ...(idChanged && { id: normalizedId }),
    ...(nameChanged && { name: normalizedName }),
  }
}

const isPlainRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value)

const hasGoogleThinkingConfig = (payload: ChatCompletionsPayload): boolean => {
  const extraBody = payload.extra_body
  if (!isPlainRecord(extraBody)) {
    return false
  }

  const google = extraBody.google
  if (!isPlainRecord(google)) {
    return false
  }

  return (
    Object.hasOwn(google, "thinking_config")
    && google.thinking_config !== undefined
  )
}

const attachThoughtSignature = (
  target: { extra_content?: GoogleExtraContent },
  thoughtSignature: string,
): void => {
  if (target.extra_content?.google?.thought_signature) {
    return
  }

  target.extra_content = {
    ...target.extra_content,
    google: {
      ...target.extra_content?.google,
      thought_signature: thoughtSignature,
    },
  }
}

const normalizeGoogleAssistantMessage = (message: Message): void => {
  if (message.role !== "assistant") {
    return
  }

  if (
    typeof message.reasoning_opaque === "string"
    && message.reasoning_opaque.length > 0
  ) {
    const firstToolCall = message.tool_calls?.[0]
    if (firstToolCall) {
      attachThoughtSignature(firstToolCall, message.reasoning_opaque)
    } else {
      attachThoughtSignature(message, message.reasoning_opaque)
    }
  }

  delete message.reasoning_content
  delete message.reasoning_text
  delete message.reasoning
  delete message.reasoning_opaque
}

export const prepareGoogleAIStudioChatPayload = (
  payload: ChatCompletionsPayload,
  options: {
    modelConfig?: ModelConfig
    providerConfig: ResolvedProviderConfig
  },
): void => {
  if (!isGoogleAIStudioProvider(options.providerConfig)) {
    return
  }

  payload.model = normalizeGoogleAIStudioModelId(payload.model)

  delete payload.prompt_cache_key
  delete payload.top_k
  delete payload.user
  delete payload.parallel_tool_calls
  delete payload.thinking_budget

  if (Array.isArray(payload.tools)) {
    for (const tool of payload.tools) {
      delete tool.function.strict
    }
  }

  for (const message of payload.messages) {
    normalizeGoogleAssistantMessage(message)
  }

  if (hasGoogleThinkingConfig(payload)) {
    delete payload.reasoning_effort
    return
  }

  if (typeof payload.reasoning_effort === "string") {
    const configuredEfforts = options.modelConfig?.reasoningEfforts
    const supportedEfforts =
      configuredEfforts && configuredEfforts.length > 0 ?
        configuredEfforts
      : (builtinProviderModelRegistry.getModelConfig(
          options.providerConfig.name,
          payload.model,
        )?.reasoningEfforts
        ?? builtinProviderModelRegistry.getModelConfig("google", payload.model)
          ?.reasoningEfforts
        ?? DEFAULT_GOOGLE_REASONING_EFFORTS)
    const resolvedEffort = resolveSupportedReasoningEffort(
      payload.reasoning_effort,
      supportedEfforts,
    )
    if (resolvedEffort) {
      payload.reasoning_effort = resolvedEffort
    }
  }
}

interface ThoughtSignatureSource {
  extra_content?: GoogleExtraContent
  tool_calls?: Array<{ extra_content?: GoogleExtraContent }>
}

const extractGoogleThoughtSignature = (
  source: ThoughtSignatureSource | undefined,
): string | undefined => {
  if (!source) {
    return undefined
  }

  if (source.tool_calls) {
    for (const toolCall of source.tool_calls) {
      const signature = toolCall.extra_content?.google?.thought_signature
      if (signature) {
        return signature
      }
    }
  }

  const signature = source.extra_content?.google?.thought_signature
  return signature || undefined
}

export const normalizeGoogleAIStudioResponse = (
  response: ChatCompletionResponse,
): void => {
  for (const choice of response.choices) {
    if (choice.message.reasoning_opaque) {
      continue
    }

    const signature = extractGoogleThoughtSignature(choice.message)
    if (signature) {
      choice.message.reasoning_opaque = signature
    }
  }
}

export const normalizeGoogleAIStudioStreamChunk = (
  chunk: ChatCompletionChunk,
  state: GoogleAIStudioStreamState,
): void => {
  const choice = chunk.choices[0]
  if (!choice) {
    return
  }

  const signature = extractGoogleThoughtSignature(choice.delta)
  if (signature && !state.emittedThoughtSignature) {
    state.pendingThoughtSignature = signature
  }

  if (!state.emittedThoughtSignature && state.pendingThoughtSignature) {
    const startsToolCall =
      choice.delta.tool_calls?.some((tc) => Boolean(tc.id && tc.function?.name))
      ?? false
    if (startsToolCall || Boolean(choice.finish_reason)) {
      choice.delta.reasoning_opaque ??= state.pendingThoughtSignature
      state.emittedThoughtSignature = true
      state.pendingThoughtSignature = undefined
    }
  }
}
