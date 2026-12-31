import { Provider } from "@/provider/provider"
import { Log } from "@/util/log"
import { Context, Effect, Layer, Record } from "effect"
import * as Stream from "effect/Stream"
import { streamText, type ModelMessage, type Tool } from "ai"
import { ProviderTransform } from "@/provider/transform"
import type { Agent } from "@/agent/agent"
import type { MessageV2 } from "./message-v2"
import { Plugin } from "@/plugin"
import { SystemPrompt } from "./system"
import { Permission } from "@/permission"

export namespace LLM {
  const log = Log.create({ service: "llm" })
  export const OUTPUT_TOKEN_MAX = ProviderTransform.OUTPUT_TOKEN_MAX
  type Result = Awaited<ReturnType<typeof streamText>>

  export type StreamInput = {
    user: MessageV2.User
    sessionID: string
    parentSessionID?: string
    model: Provider.Model
    agent: Agent.Info
    permission?: Permission.Ruleset
    system: string[]
    messages: ModelMessage[]
    small?: boolean
    tools: Record<string, Tool>
    retries?: number
    toolChoice?: "auto" | "required" | "none"
  }

  export type StreamRequest = StreamInput & {
    abort: AbortSignal
  }

  export type Event = Result["fullStream"] extends AsyncIterable<infer T> ? T : never

  export interface Interface {
    readonly stream: (input: StreamInput) => Stream.Stream<Event, unknown>
  }

  export class Service extends Context.Service<Service, Interface>()("@opencode/LLM") {}

  export const layer: Layer.Layer<Service, never, Provider.Service | Plugin.Service> = Layer.effect(
    Service,
    Effect.gen(function* () {
      const provider = yield* Provider.Service
      const plugin = yield* Plugin.Service

      const run = Effect.fn("LLM.run")(function* (input: StreamRequest) {
        const l = log
          .clone()
          .tag("providerID", input.model.providerID)
          .tag("modelID", input.model.id)
          .tag("sessionID", input.sessionID)
          .tag("small", (input.small ?? false).toString())
          .tag("agent", input.agent.name)
          .tag("mode", input.agent.mode)
        l.info("stream", {
          modelID: input.model.id,
          providerID: input.model.providerID,
        })

        const language = yield* provider.getLanguage(input.model)
        const item = yield* provider.getProvider(input.model.providerID)
        const system: string[] = []
        system.push(
          [
            // use agent prompt otherwise provider prompt
            ...(input.agent.prompt ? [input.agent.prompt] : SystemPrompt.provider(input.model)),
            // any custom prompt passed into this call
            ...input.system,
            // any custom prompt from last user message
            ...(input.user.system ? [input.user.system] : []),
          ]
            .filter((x) => x)
            .join("\n"),
        )

        const header = system[0]
        yield* plugin.trigger(
          "experimental.chat.system.transform",
          { sessionID: input.sessionID, model: input.model },
          { system },
        )
        // rejoin to maintain 2-part structure for caching if header unchanged
        if (system.length > 2 && system[0] === header) {
          const rest = system.slice(1)
          system.length = 0
          system.push(header, rest.join("\n"))
        }

        const messages: ModelMessage[] = [
          ...system.map((content): ModelMessage => ({ role: "system", content })),
          ...input.messages,
        ]

        const params = yield* plugin.trigger(
          "chat.params",
          {
            sessionID: input.sessionID,
            agent: input.agent.name,
            model: input.model,
            provider: item,
            message: input.user,
          },
          {
            temperature: input.agent.temperature,
            maxOutputTokens: ProviderTransform.maxOutputTokens(input.model),
          },
        )

        const tools = resolveTools(input)
        return streamText({
          onError(error) {
            l.error("stream error", {
              error,
            })
          },
          temperature: params.temperature,
          activeTools: Object.keys(tools).filter((x) => x !== "invalid"),
          tools,
          toolChoice: input.toolChoice,
          maxOutputTokens: params.maxOutputTokens,
          abortSignal: input.abort,
          maxRetries: input.retries ?? 0,
          messages,
          model: language,
        })
      })

      const stream: Interface["stream"] = (input) =>
        Stream.scoped(
          Stream.unwrap(
            Effect.gen(function* () {
              const ctrl = yield* Effect.acquireRelease(
                Effect.sync(() => new AbortController()),
                (ctrl) => Effect.sync(() => ctrl.abort()),
              )

              const result = yield* run({ ...input, abort: ctrl.signal })

              return Stream.fromAsyncIterable(result.fullStream, (e) => (e instanceof Error ? e : new Error(String(e))))
            }),
          ),
        )

      return Service.of({ stream })
    }),
  )

  export const defaultLayer = Layer.suspend(() =>
    layer.pipe(Layer.provide(Provider.defaultLayer), Layer.provide(Plugin.defaultLayer)),
  )

  function resolveTools(input: Pick<StreamInput, "tools" | "agent" | "permission" | "user">) {
    const disabled = Permission.disabled(
      Object.keys(input.tools),
      Permission.merge(input.agent.permission, input.permission ?? []),
    )
    return Record.filter(input.tools, (_, k) => input.user.tools?.[k] !== false && !disabled.has(k))
  }
}
