import { afterEach, beforeEach, describe, expect, mock, test } from "bun:test"
import { Hono } from "hono"

import type { ResolvedProviderConfig } from "~/lib/config"
import {
  GOOGLE_AI_STUDIO_BASE_URL,
  createGoogleAIStudioStreamState,
  isGoogleAIStudioDirectEndpointUrl,
  isGoogleAIStudioProvider,
  normalizeGoogleAIStudioModelId,
  normalizeGoogleAIStudioModelRecord,
  normalizeGoogleAIStudioResponse,
  normalizeGoogleAIStudioStreamChunk,
  prepareGoogleAIStudioChatPayload,
} from "~/lib/google-ai-studio"
import type {
  ChatCompletionChunk,
  ChatCompletionResponse,
  ChatCompletionsPayload,
} from "~/lib/types/chat-completions"

const actualConfigModule = await import("~/lib/config")
const actualTokenUsageModule = await import("~/lib/token-usage")

let providerConfig: ResolvedProviderConfig | null = null
let enabledProviders: Array<string> = []

await mock.module("~/lib/config", () => ({
  ...actualConfigModule,
  getProviderConfig: (provider: string) =>
    providerConfig?.name === provider ? providerConfig : null,
  listEnabledProviders: () => enabledProviders,
}))

await mock.module("~/lib/token-usage", () => ({
  ...actualTokenUsageModule,
  createProviderTokenUsageRecorder: () => () => {},
}))

const { completionRoutes } = await import("~/routes/chat-completions/route")
const { state } = await import("~/lib/state")
const { modelRoutes } = await import("~/routes/models/route")
const { providerMessageRoutes } = await import(
  "~/routes/provider/messages/route"
)
const { providerModelRoutes } = await import("~/routes/provider/models/route")

const originalFetch = globalThis.fetch
let originalStateModels: typeof state.models

const createGoogleConfig = (
  overrides: Partial<ResolvedProviderConfig> = {},
): ResolvedProviderConfig => ({
  apiKey: "google-test-key",
  authType: "authorization",
  baseUrl: GOOGLE_AI_STUDIO_BASE_URL,
  name: "google",
  pricingCurrency: "USD",
  type: "openai-compatible",
  ...overrides,
})

const createSseStreamResponse = (chunks: Array<Record<string, unknown>>) =>
  new Response(
    new ReadableStream<Uint8Array>({
      start(controller) {
        const encoder = new TextEncoder()
        for (const chunk of chunks) {
          controller.enqueue(
            encoder.encode(`data: ${JSON.stringify(chunk)}\n\n`),
          )
        }
        controller.enqueue(encoder.encode("data: [DONE]\n\n"))
        controller.close()
      },
    }),
    {
      headers: { "content-type": "text/event-stream; charset=utf-8" },
    },
  )

const parseSseData = (text: string): Array<Record<string, unknown>> =>
  text
    .split("\n")
    .filter((line) => line.startsWith("data: ") && line !== "data: [DONE]")
    .map(
      (line) =>
        JSON.parse(line.slice("data: ".length)) as Record<string, unknown>,
    )

const parseRequestBody = (body: RequestInit["body"]): Record<string, unknown> =>
  JSON.parse(typeof body === "string" ? body : "{}") as Record<string, unknown>

const createApp = () => {
  const app = new Hono()
  app.route("/v1/chat/completions", completionRoutes)
  app.route("/v1/models", modelRoutes)
  app.route("/:provider/v1/messages", providerMessageRoutes)
  app.route("/:provider/v1/models", providerModelRoutes)
  return app
}

beforeEach(() => {
  originalStateModels = state.models
  state.models = undefined
  providerConfig = createGoogleConfig()
  enabledProviders = ["google"]
})

afterEach(() => {
  globalThis.fetch = originalFetch
  state.models = originalStateModels
  providerConfig = null
  enabledProviders = []
})

describe("Google AI Studio helpers", () => {
  test("detects direct OpenAI-compatible Gemini endpoint URLs", () => {
    expect(isGoogleAIStudioDirectEndpointUrl(GOOGLE_AI_STUDIO_BASE_URL)).toBe(
      true,
    )
    expect(
      isGoogleAIStudioDirectEndpointUrl(
        "https://proxy.example.com/v1beta/openai/",
      ),
    ).toBe(true)
    expect(
      isGoogleAIStudioDirectEndpointUrl(
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
      ),
    ).toBe(true)
    expect(
      isGoogleAIStudioDirectEndpointUrl(
        "https://dashscope.aliyuncs.com/compatible-mode",
      ),
    ).toBe(false)
    expect(isGoogleAIStudioDirectEndpointUrl("https://api.example.com")).toBe(
      false,
    )
    expect(isGoogleAIStudioDirectEndpointUrl("not-a-url")).toBe(false)
  })

  test("identifies Google AI Studio providers by name, host, or path", () => {
    expect(
      isGoogleAIStudioProvider({
        baseUrl: "https://custom-proxy.example.com",
        name: "google",
      }),
    ).toBe(true)
    expect(
      isGoogleAIStudioProvider({
        baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
        name: "my-gemini",
      }),
    ).toBe(true)
    expect(
      isGoogleAIStudioProvider({
        baseUrl: "https://proxy.example.com/v1beta/openai",
        name: "proxy-gemini",
      }),
    ).toBe(true)
    expect(
      isGoogleAIStudioProvider({
        baseUrl: "not-a-url",
        name: "custom",
      }),
    ).toBe(false)
    expect(
      isGoogleAIStudioProvider({
        baseUrl: "https://api.deepseek.com",
        name: "deepseek",
      }),
    ).toBe(false)
  })

  test("normalizes models/ prefix on IDs and model records", () => {
    expect(normalizeGoogleAIStudioModelId(" models/gemini-4-hydrogen ")).toBe(
      "gemini-4-hydrogen",
    )
    expect(normalizeGoogleAIStudioModelId("gemini-3.8-flash")).toBe(
      "gemini-3.8-flash",
    )

    const unchanged = { id: "gemini-3.8-flash", name: "Gemini 3.8 Flash" }
    expect(normalizeGoogleAIStudioModelRecord(unchanged)).toBe(unchanged)

    expect(
      normalizeGoogleAIStudioModelRecord({
        id: "models/gemini-4-hydrogen",
        name: "models/gemini-4-hydrogen",
        object: "model",
      }),
    ).toEqual({
      id: "gemini-4-hydrogen",
      name: "gemini-4-hydrogen",
      object: "model",
    })
  })

  test("sanitizes unsupported fields, clamps reasoning_effort, and bridges thought signatures", () => {
    const nonGooglePayload: ChatCompletionsPayload = {
      messages: [{ content: "hi", role: "user" }],
      model: "models/qwen",
      prompt_cache_key: "keep-me",
    }
    prepareGoogleAIStudioChatPayload(nonGooglePayload, {
      providerConfig: createGoogleConfig({
        baseUrl: "https://dashscope.aliyuncs.com/compatible-mode",
        name: "dashscope",
      }),
    })
    expect(nonGooglePayload.prompt_cache_key).toBe("keep-me")
    expect(nonGooglePayload.model).toBe("models/qwen")

    const payload: ChatCompletionsPayload = {
      messages: [
        { content: "Check weather", role: "user" },
        {
          content: "",
          reasoning: "legacy",
          reasoning_content: "thinking",
          reasoning_opaque: "sig-tool-1",
          reasoning_text: "text",
          role: "assistant",
          tool_calls: [
            {
              function: { arguments: "{}", name: "get_weather" },
              id: "call_1",
              type: "function",
            },
          ],
        },
        {
          content: "Final text",
          reasoning_content: "more thinking",
          reasoning_opaque: "sig-text-1",
          role: "assistant",
        },
        {
          content: "Preserve existing signature",
          extra_content: {
            google: { thought_signature: "sig-existing" },
          },
          reasoning_opaque: "sig-should-not-overwrite",
          role: "assistant",
        },
      ],
      model: "models/gemini-4-hydrogen",
      parallel_tool_calls: true,
      prompt_cache_key: "cache-key",
      reasoning_effort: "max",
      thinking_budget: 4096,
      tools: [
        {
          function: {
            name: "get_weather",
            parameters: { properties: {}, type: "object" },
            strict: true,
          },
          type: "function",
        },
      ],
      top_k: 40,
      user: "user-1",
    }

    prepareGoogleAIStudioChatPayload(payload, {
      providerConfig: createGoogleConfig(),
    })

    expect(payload.model).toBe("gemini-4-hydrogen")
    expect(payload.prompt_cache_key).toBeUndefined()
    expect(payload.top_k).toBeUndefined()
    expect(payload.user).toBeUndefined()
    expect(payload.parallel_tool_calls).toBeUndefined()
    expect(payload.thinking_budget).toBeUndefined()
    expect(payload.tools?.[0]?.function.strict).toBeUndefined()
    expect(payload.reasoning_effort).toBe("xhigh")

    expect(payload.messages[1]?.tool_calls?.[0]?.extra_content).toEqual({
      google: { thought_signature: "sig-tool-1" },
    })
    expect(payload.messages[1]?.reasoning_opaque).toBeUndefined()
    expect(payload.messages[1]?.reasoning_content).toBeUndefined()
    expect(payload.messages[1]?.reasoning_text).toBeUndefined()
    expect(payload.messages[1]?.reasoning).toBeUndefined()

    expect(payload.messages[2]?.extra_content).toEqual({
      google: { thought_signature: "sig-text-1" },
    })
    expect(payload.messages[3]?.extra_content).toEqual({
      google: { thought_signature: "sig-existing" },
    })
  })

  test("clamps reasoning_effort for gemini-3.8-flash, unknown models, and drops when thinking_config is set", () => {
    const flashPayload: ChatCompletionsPayload = {
      messages: [{ content: "hi", role: "user" }],
      model: "gemini-3.8-flash",
      reasoning_effort: "minimal",
    }
    prepareGoogleAIStudioChatPayload(flashPayload, {
      providerConfig: createGoogleConfig(),
    })
    expect(flashPayload.reasoning_effort).toBe("low")

    const flashMaxPayload: ChatCompletionsPayload = {
      messages: [{ content: "hi", role: "user" }],
      model: "gemini-3.8-flash",
      reasoning_effort: "max",
    }
    prepareGoogleAIStudioChatPayload(flashMaxPayload, {
      providerConfig: createGoogleConfig(),
    })
    expect(flashMaxPayload.reasoning_effort).toBe("high")

    const unknownPayload: ChatCompletionsPayload = {
      messages: [{ content: "hi", role: "user" }],
      model: "gemini-custom-preview",
      reasoning_effort: "max",
    }
    prepareGoogleAIStudioChatPayload(unknownPayload, {
      providerConfig: createGoogleConfig(),
    })
    expect(unknownPayload.reasoning_effort).toBe("high")

    const configuredPayload: ChatCompletionsPayload = {
      messages: [{ content: "hi", role: "user" }],
      model: "gemini-custom-preview",
      reasoning_effort: "high",
    }
    prepareGoogleAIStudioChatPayload(configuredPayload, {
      modelConfig: { reasoningEfforts: ["low", "medium"] },
      providerConfig: createGoogleConfig(),
    })
    expect(configuredPayload.reasoning_effort).toBe("medium")

    const thinkingConfigPayload: ChatCompletionsPayload = {
      extra_body: {
        google: { thinking_config: { thinking_level: "high" } },
      },
      messages: [{ content: "hi", role: "user" }],
      model: "gemini-4-hydrogen",
      reasoning_effort: "low",
    }
    prepareGoogleAIStudioChatPayload(thinkingConfigPayload, {
      providerConfig: createGoogleConfig(),
    })
    expect(thinkingConfigPayload.reasoning_effort).toBeUndefined()
  })

  test("extracts thought signatures from non-streaming responses and streaming chunks", () => {
    const response: ChatCompletionResponse = {
      choices: [
        {
          finish_reason: "tool_calls",
          index: 0,
          logprobs: null,
          message: {
            content: null,
            role: "assistant",
            tool_calls: [
              {
                extra_content: {
                  google: { thought_signature: "sig-from-tool" },
                },
                function: { arguments: "{}", name: "ping" },
                id: "call_1",
                type: "function",
              },
            ],
          },
        },
        {
          finish_reason: "stop",
          index: 1,
          logprobs: null,
          message: {
            content: "ok",
            extra_content: {
              google: { thought_signature: "sig-from-msg" },
            },
            role: "assistant",
          },
        },
        {
          finish_reason: "stop",
          index: 2,
          logprobs: null,
          message: {
            content: "ok",
            extra_content: {
              google: { thought_signature: "sig-ignored" },
            },
            reasoning_opaque: "existing-opaque",
            role: "assistant",
          },
        },
      ],
      created: 0,
      id: "resp-1",
      model: "gemini-4-hydrogen",
      object: "chat.completion",
    }
    normalizeGoogleAIStudioResponse(response)
    expect(response.choices[0]?.message.reasoning_opaque).toBe("sig-from-tool")
    expect(response.choices[1]?.message.reasoning_opaque).toBe("sig-from-msg")
    expect(response.choices[2]?.message.reasoning_opaque).toBe(
      "existing-opaque",
    )

    const streamState = createGoogleAIStudioStreamState()
    const emptyChunk: ChatCompletionChunk = {
      choices: [],
      created: 0,
      id: "chunk-0",
      model: "gemini-4-hydrogen",
      object: "chat.completion.chunk",
    }
    normalizeGoogleAIStudioStreamChunk(emptyChunk, streamState)
    expect(streamState.emittedThoughtSignature).toBe(false)

    const continuationChunk: ChatCompletionChunk = {
      choices: [
        {
          delta: {
            tool_calls: [
              {
                extra_content: { google: { thought_signature: "sig-cont" } },
                function: { arguments: '{"a":1}' },
                index: 0,
              },
            ],
          },
          finish_reason: null,
          index: 0,
          logprobs: null,
        },
      ],
      created: 0,
      id: "chunk-1",
      model: "gemini-4-hydrogen",
      object: "chat.completion.chunk",
    }
    normalizeGoogleAIStudioStreamChunk(continuationChunk, streamState)
    expect(continuationChunk.choices[0]?.delta.reasoning_opaque).toBeUndefined()
    expect(streamState.pendingThoughtSignature).toBe("sig-cont")

    const finishChunk: ChatCompletionChunk = {
      choices: [
        {
          delta: {},
          finish_reason: "tool_calls",
          index: 0,
          logprobs: null,
        },
      ],
      created: 0,
      id: "chunk-2",
      model: "gemini-4-hydrogen",
      object: "chat.completion.chunk",
    }
    normalizeGoogleAIStudioStreamChunk(finishChunk, streamState)
    expect(finishChunk.choices[0]?.delta.reasoning_opaque).toBe("sig-cont")
    expect(streamState.emittedThoughtSignature).toBe(true)
  })
})

describe("Google AI Studio routes", () => {
  test("POST /google/v1/messages round-trips thought signatures without /v1/ prefix", async () => {
    const capturedRequests: Array<{
      body: Record<string, unknown>
      url: string
    }> = []

    globalThis.fetch = mock(
      (url: string | URL | Request, init?: RequestInit) => {
        const requestUrl =
          typeof url === "string" ? url
          : url instanceof URL ? url.toString()
          : url.url
        capturedRequests.push({
          body: parseRequestBody(init?.body),
          url: requestUrl,
        })

        return Promise.resolve(
          Response.json({
            choices: [
              {
                finish_reason: "tool_calls",
                index: 0,
                logprobs: null,
                message: {
                  content: null,
                  role: "assistant",
                  tool_calls: [
                    {
                      extra_content: {
                        google: { thought_signature: "sig-turn-1" },
                      },
                      function: {
                        arguments: '{"city":"Tokyo"}',
                        name: "get_weather",
                      },
                      id: "call_tokyo",
                      type: "function",
                    },
                  ],
                },
              },
            ],
            created: 0,
            id: "chatcmpl-g1",
            model: "gemini-4-hydrogen",
            object: "chat.completion",
            usage: {
              completion_tokens: 12,
              prompt_tokens: 20,
              total_tokens: 32,
            },
          }),
        )
      },
    ) as unknown as typeof fetch

    const app = createApp()

    const firstRes = await app.request("/google/v1/messages", {
      body: JSON.stringify({
        max_tokens: 1024,
        messages: [{ content: "Weather in Tokyo?", role: "user" }],
        model: "models/gemini-4-hydrogen",
        output_config: { effort: "max" },
        tools: [
          {
            input_schema: { properties: {}, type: "object" },
            name: "get_weather",
            strict: true,
          },
        ],
        top_k: 32,
      }),
      headers: { "content-type": "application/json" },
      method: "POST",
    })

    expect(firstRes.status).toBe(200)
    const firstJson = (await firstRes.json()) as {
      content: Array<Record<string, unknown>>
    }
    expect(firstJson.content).toContainEqual({
      signature: "sig-turn-1",
      thinking: "",
      type: "thinking",
    })

    expect(capturedRequests[0]?.url).toBe(
      "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    )
    expect(capturedRequests[0]?.body.model).toBe("gemini-4-hydrogen")
    expect(capturedRequests[0]?.body.reasoning_effort).toBe("xhigh")
    expect(capturedRequests[0]?.body.top_k).toBeUndefined()
    expect(capturedRequests[0]?.body.parallel_tool_calls).toBeUndefined()

    const secondRes = await app.request("/google/v1/messages", {
      body: JSON.stringify({
        max_tokens: 1024,
        messages: [
          { content: "Weather in Tokyo?", role: "user" },
          { content: firstJson.content, role: "assistant" },
          {
            content: [
              {
                content: "Sunny 22C",
                tool_use_id: "call_tokyo",
                type: "tool_result",
              },
            ],
            role: "user",
          },
        ],
        model: "gemini-4-hydrogen",
      }),
      headers: { "content-type": "application/json" },
      method: "POST",
    })

    expect(secondRes.status).toBe(200)
    const secondMessages = capturedRequests[1]?.body.messages as Array<{
      reasoning_opaque?: string
      role: string
      tool_calls?: Array<{ extra_content?: unknown }>
    }>
    const assistantMsg = secondMessages.find((msg) => msg.role === "assistant")
    expect(assistantMsg?.reasoning_opaque).toBeUndefined()
    expect(assistantMsg?.tool_calls?.[0]?.extra_content).toEqual({
      google: { thought_signature: "sig-turn-1" },
    })
  })

  test("POST /google/v1/messages streaming emits signature_delta once for start and continuation chunks", async () => {
    const app = createApp()

    globalThis.fetch = mock(() =>
      Promise.resolve(
        createSseStreamResponse([
          {
            choices: [
              {
                delta: {
                  role: "assistant",
                  tool_calls: [
                    {
                      extra_content: {
                        google: { thought_signature: "sig-stream-start" },
                      },
                      function: { arguments: "", name: "lookup" },
                      id: "call_1",
                      index: 0,
                      type: "function",
                    },
                  ],
                },
                finish_reason: null,
                index: 0,
                logprobs: null,
              },
            ],
            created: 0,
            id: "chatcmpl-s1",
            model: "gemini-4-hydrogen",
            object: "chat.completion.chunk",
          },
          {
            choices: [
              {
                delta: {
                  tool_calls: [
                    {
                      function: { arguments: '{"q":"hi"}' },
                      index: 0,
                    },
                  ],
                },
                finish_reason: "tool_calls",
                index: 0,
                logprobs: null,
              },
            ],
            created: 0,
            id: "chatcmpl-s1",
            model: "gemini-4-hydrogen",
            object: "chat.completion.chunk",
            usage: {
              completion_tokens: 5,
              prompt_tokens: 10,
              total_tokens: 15,
            },
          },
        ]),
      ),
    ) as unknown as typeof fetch

    const startRes = await app.request("/google/v1/messages", {
      body: JSON.stringify({
        max_tokens: 512,
        messages: [{ content: "hi", role: "user" }],
        model: "gemini-4-hydrogen",
        stream: true,
      }),
      headers: { "content-type": "application/json" },
      method: "POST",
    })
    const startEvents = parseSseData(await startRes.text())
    const startSignatures = startEvents.filter(
      (event) =>
        event.type === "content_block_delta"
        && (event.delta as { type?: string }).type === "signature_delta",
    )
    expect(startSignatures).toHaveLength(1)
    expect(
      (startSignatures[0]?.delta as { signature?: string }).signature,
    ).toBe("sig-stream-start")
    const startToolUseIndex = startEvents.findIndex(
      (event) =>
        event.type === "content_block_start"
        && (event.content_block as { type?: string }).type === "tool_use",
    )
    expect(startEvents.indexOf(startSignatures[0])).toBeLessThan(
      startToolUseIndex,
    )

    globalThis.fetch = mock(() =>
      Promise.resolve(
        createSseStreamResponse([
          {
            choices: [
              {
                delta: {
                  role: "assistant",
                  tool_calls: [
                    {
                      function: { arguments: "", name: "lookup" },
                      id: "call_2",
                      index: 0,
                      type: "function",
                    },
                  ],
                },
                finish_reason: null,
                index: 0,
                logprobs: null,
              },
            ],
            created: 0,
            id: "chatcmpl-s2",
            model: "gemini-4-hydrogen",
            object: "chat.completion.chunk",
          },
          {
            choices: [
              {
                delta: {
                  tool_calls: [
                    {
                      extra_content: {
                        google: { thought_signature: "sig-stream-cont" },
                      },
                      function: { arguments: '{"q":"bye"}' },
                      index: 0,
                    },
                  ],
                },
                finish_reason: "tool_calls",
                index: 0,
                logprobs: null,
              },
            ],
            created: 0,
            id: "chatcmpl-s2",
            model: "gemini-4-hydrogen",
            object: "chat.completion.chunk",
            usage: {
              completion_tokens: 5,
              prompt_tokens: 10,
              total_tokens: 15,
            },
          },
        ]),
      ),
    ) as unknown as typeof fetch

    const contRes = await app.request("/google/v1/messages", {
      body: JSON.stringify({
        max_tokens: 512,
        messages: [{ content: "bye", role: "user" }],
        model: "gemini-4-hydrogen",
        stream: true,
      }),
      headers: { "content-type": "application/json" },
      method: "POST",
    })
    const contEvents = parseSseData(await contRes.text())
    const contSignatures = contEvents.filter(
      (event) =>
        event.type === "content_block_delta"
        && (event.delta as { type?: string }).type === "signature_delta",
    )
    expect(contSignatures).toHaveLength(1)
    expect((contSignatures[0]?.delta as { signature?: string }).signature).toBe(
      "sig-stream-cont",
    )
    const toolStopIndex = contEvents.findIndex(
      (event) => event.type === "content_block_stop" && event.index === 0,
    )
    expect(contEvents.indexOf(contSignatures[0])).toBeGreaterThan(toolStopIndex)
  })

  test("POST /v1/chat/completions routes google/* alias directly and sanitizes payload", async () => {
    let capturedUrl = ""
    let capturedBody: Record<string, unknown> = {}

    globalThis.fetch = mock(
      (url: string | URL | Request, init?: RequestInit) => {
        capturedUrl =
          typeof url === "string" ? url
          : url instanceof URL ? url.toString()
          : url.url
        capturedBody = parseRequestBody(init?.body)
        return Promise.resolve(
          Response.json({
            choices: [
              {
                finish_reason: "stop",
                index: 0,
                logprobs: null,
                message: { content: "hello", role: "assistant" },
              },
            ],
            created: 0,
            id: "chatcmpl-direct",
            model: "gemini-3.8-flash",
            object: "chat.completion",
            usage: { completion_tokens: 2, prompt_tokens: 4, total_tokens: 6 },
          }),
        )
      },
    ) as unknown as typeof fetch

    const app = createApp()
    const res = await app.request("/v1/chat/completions", {
      body: JSON.stringify({
        messages: [{ content: "hi", role: "user" }],
        model: "google/models/gemini-3.8-flash",
        parallel_tool_calls: true,
        prompt_cache_key: "drop-me",
        reasoning_effort: "max",
        top_k: 20,
      }),
      headers: { "content-type": "application/json" },
      method: "POST",
    })

    expect(res.status).toBe(200)
    expect(capturedUrl).toBe(
      "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    )
    expect(capturedBody.model).toBe("gemini-3.8-flash")
    expect(capturedBody.reasoning_effort).toBe("high")
    expect(capturedBody.prompt_cache_key).toBeUndefined()
    expect(capturedBody.top_k).toBeUndefined()
    expect(capturedBody.parallel_tool_calls).toBeUndefined()
  })

  test("GET /v1/models and GET /google/v1/models normalize models/ prefix and handle fallbacks", async () => {
    const app = createApp()

    globalThis.fetch = mock((url: string | URL | Request) => {
      const requestUrl =
        typeof url === "string" ? url
        : url instanceof URL ? url.toString()
        : url.url
      expect(requestUrl).toBe(
        "https://generativelanguage.googleapis.com/v1beta/openai/models",
      )
      return Promise.resolve(
        new Response(
          JSON.stringify({
            data: [
              {
                id: "models/gemini-4-hydrogen",
                name: "models/gemini-4-hydrogen",
                object: "model",
              },
              {
                id: "models/gemini-3.8-flash",
                object: "model",
              },
            ],
            object: "list",
          }),
          {
            headers: {
              "content-length": "999",
              "content-type": "application/json",
            },
          },
        ),
      )
    }) as unknown as typeof fetch

    const aggRes = await app.request("/v1/models")
    expect(aggRes.status).toBe(200)
    const aggJson = (await aggRes.json()) as {
      data: Array<{ id: string }>
    }
    expect(aggJson.data.map((model) => model.id)).toEqual([
      "google/gemini-4-hydrogen",
      "google/gemini-3.8-flash",
    ])

    const providerRes = await app.request("/google/v1/models")
    expect(providerRes.status).toBe(200)
    expect(providerRes.headers.get("content-length")).toBeNull()
    const providerJson = (await providerRes.json()) as {
      data: Array<{ id: string; name?: string; object: string }>
    }
    expect(providerJson.data).toEqual([
      {
        id: "gemini-4-hydrogen",
        name: "gemini-4-hydrogen",
        object: "model",
      },
      {
        id: "gemini-3.8-flash",
        object: "model",
      },
    ])

    globalThis.fetch = mock(() =>
      Promise.resolve(new Response("not-json", { status: 200 })),
    ) as unknown as typeof fetch
    const rawFallbackRes = await app.request("/google/v1/models")
    expect(rawFallbackRes.status).toBe(200)
    expect(await rawFallbackRes.text()).toBe("not-json")

    globalThis.fetch = mock(() =>
      Promise.resolve(new Response("boom", { status: 502 })),
    ) as unknown as typeof fetch
    const builtinFallbackRes = await app.request("/v1/models")
    expect(builtinFallbackRes.status).toBe(200)
    const builtinFallbackJson = (await builtinFallbackRes.json()) as {
      data: Array<{ id: string }>
    }
    expect(builtinFallbackJson.data.map((model) => model.id)).toContain(
      "google/gemini-4-hydrogen",
    )
  })
})
