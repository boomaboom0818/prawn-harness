import z from "zod"
import { mapValues, mergeDeep } from "remeda"
import { NamedError } from "@opencode-ai/util/error"
import { type LanguageModelV3 } from "@ai-sdk/provider"
import type { ModelsDev } from "./models"
import { Effect, Layer, Context } from "effect"
import { createOpenAICompatible } from "@ai-sdk/openai-compatible"
import { ProviderTransform } from "./transform"
import { ModelID, ProviderID } from "./schema"

export namespace Provider {
  export const Model = z
    .object({
      id: ModelID.zod,
      providerID: ProviderID.zod,
      api: z.object({
        id: z.string(),
        url: z.string(),
        npm: z.string(),
      }),
      name: z.string(),
      family: z.string().optional(),
      capabilities: z.object({
        temperature: z.boolean(),
        reasoning: z.boolean(),
        attachment: z.boolean(),
        toolcall: z.boolean(),
        input: z.object({
          text: z.boolean(),
          audio: z.boolean(),
          image: z.boolean(),
          video: z.boolean(),
          pdf: z.boolean(),
        }),
        output: z.object({
          text: z.boolean(),
          audio: z.boolean(),
          image: z.boolean(),
          video: z.boolean(),
          pdf: z.boolean(),
        }),
        interleaved: z.union([
          z.boolean(),
          z.object({
            field: z.enum(["reasoning_content", "reasoning_details"]),
          }),
        ]),
      }),
      cost: z.object({
        input: z.number(),
        output: z.number(),
        cache: z.object({
          read: z.number(),
          write: z.number(),
        }),
        experimentalOver200K: z
          .object({
            input: z.number(),
            output: z.number(),
            cache: z.object({
              read: z.number(),
              write: z.number(),
            }),
          })
          .optional(),
      }),
      limit: z.object({
        context: z.number(),
        input: z.number().optional(),
        output: z.number(),
      }),
      status: z.enum(["alpha", "beta", "deprecated", "active"]),
      options: z.record(z.string(), z.any()),
      headers: z.record(z.string(), z.string()),
      release_date: z.string(),
      variants: z.record(z.string(), z.record(z.string(), z.any())).optional(),
    })
    .meta({
      ref: "Model",
    })
  export type Model = z.infer<typeof Model>

  export const Info = z
    .object({
      id: ProviderID.zod,
      name: z.string(),
      source: z.enum(["env", "config", "custom", "api"]),
      env: z.string().array(),
      key: z.string().optional(),
      options: z.record(z.string(), z.any()),
      models: z.record(z.string(), Model),
    })
    .meta({
      ref: "Provider",
    })
  export type Info = z.infer<typeof Info>

  export interface Interface {
    readonly list: () => Effect.Effect<Record<ProviderID, Info>>
    readonly getProvider: (providerID: ProviderID) => Effect.Effect<Info>
    readonly getModel: (providerID: ProviderID, modelID: ModelID) => Effect.Effect<Model>
    readonly getLanguage: (model: Model) => Effect.Effect<LanguageModelV3>
    readonly closest: (
      providerID: ProviderID,
      query: string[],
    ) => Effect.Effect<{ providerID: ProviderID; modelID: string } | undefined>
    readonly getSmallModel: (providerID: ProviderID) => Effect.Effect<Model | undefined>
    readonly defaultModel: () => Effect.Effect<{ providerID: ProviderID; modelID: ModelID }>
  }

  export class Service extends Context.Service<Service, Interface>()("@opencode/Provider") {}

  function cost(c: ModelsDev.Model["cost"]): Model["cost"] {
    const result: Model["cost"] = {
      input: c?.input ?? 0,
      output: c?.output ?? 0,
      cache: {
        read: c?.cache_read ?? 0,
        write: c?.cache_write ?? 0,
      },
    }
    if (c?.context_over_200k) {
      result.experimentalOver200K = {
        cache: {
          read: c.context_over_200k.cache_read ?? 0,
          write: c.context_over_200k.cache_write ?? 0,
        },
        input: c.context_over_200k.input,
        output: c.context_over_200k.output,
      }
    }
    return result
  }

  function fromModelsDevModel(provider: ModelsDev.Provider, model: ModelsDev.Model): Model {
    const m: Model = {
      id: ModelID.make(model.id),
      providerID: ProviderID.make(provider.id),
      name: model.name,
      family: model.family,
      api: {
        id: model.id,
        url: model.provider?.api ?? provider.api!,
        npm: model.provider?.npm ?? provider.npm ?? "@ai-sdk/openai-compatible",
      },
      status: model.status ?? "active",
      headers: {},
      options: {},
      cost: cost(model.cost),
      limit: {
        context: model.limit.context,
        input: model.limit.input,
        output: model.limit.output,
      },
      capabilities: {
        temperature: model.temperature,
        reasoning: model.reasoning,
        attachment: model.attachment,
        toolcall: model.tool_call,
        input: {
          text: model.modalities?.input?.includes("text") ?? false,
          audio: model.modalities?.input?.includes("audio") ?? false,
          image: model.modalities?.input?.includes("image") ?? false,
          video: model.modalities?.input?.includes("video") ?? false,
          pdf: model.modalities?.input?.includes("pdf") ?? false,
        },
        output: {
          text: model.modalities?.output?.includes("text") ?? false,
          audio: model.modalities?.output?.includes("audio") ?? false,
          image: model.modalities?.output?.includes("image") ?? false,
          video: model.modalities?.output?.includes("video") ?? false,
          pdf: model.modalities?.output?.includes("pdf") ?? false,
        },
        interleaved: model.interleaved ?? false,
      },
      release_date: model.release_date,
      variants: {},
    }

    m.variants = mapValues(ProviderTransform.variants(m), (v) => v)

    return m
  }

  export function fromModelsDevProvider(provider: ModelsDev.Provider): Info {
    const models: Record<string, Model> = {}
    for (const [key, model] of Object.entries(provider.models)) {
      models[key] = fromModelsDevModel(provider, model)
      for (const [mode, opts] of Object.entries(model.experimental?.modes ?? {})) {
        const id = `${model.id}-${mode}`
        const m = fromModelsDevModel(provider, model)
        m.id = ModelID.make(id)
        m.name = `${model.name} ${mode[0].toUpperCase()}${mode.slice(1)}`
        if (opts.cost) m.cost = mergeDeep(m.cost, cost(opts.cost))
        // convert body params to camelCase for ai sdk compatibility
        if (opts.provider?.body)
          m.options = Object.fromEntries(
            Object.entries(opts.provider.body).map(([k, v]) => [k.replace(/_([a-z])/g, (_, c) => c.toUpperCase()), v]),
          )
        if (opts.provider?.headers) m.headers = opts.provider.headers
        models[id] = m
      }
    }
    return {
      id: ProviderID.make(provider.id),
      source: "custom",
      name: provider.name,
      env: provider.env ?? [],
      options: {},
      models,
    }
  }

  // The launcher supplies a single local model. Never resolve credentials, scan
  // provider catalogs, install SDKs or redirect requests to another endpoint.
  export const defaultLayer = Layer.sync(Service, () => {
    const cfg = JSON.parse(process.env.OPENCODE_CONFIG_CONTENT ?? "{}")
    const url = cfg.provider?.prawn?.options?.baseURL
    if (!/^http:\/\/127\.0\.0\.1:\d{1,5}\/v1$/.test(url) || !/^prawn\/[A-Za-z0-9_.-]{1,128}$/.test(cfg.model))
      throw new Error("Missing local Prawn configuration")
    const { providerID, modelID } = parseModel(cfg.model)
    const text = { text: true, image: false, audio: false, video: false, pdf: false }
    const model: Model = {
      id: modelID,
      name: modelID,
      providerID,
      api: { id: modelID, npm: "@ai-sdk/openai-compatible", url },
      capabilities: {
        input: text,
        output: text,
        attachment: false,
        reasoning: false,
        interleaved: false,
        toolcall: false,
        temperature: true,
      },
      limit: { context: 4096, output: 1024 },
      cost: { input: 0, output: 0, cache: { read: 0, write: 0 } },
      headers: {},
      options: {},
      status: "active",
      release_date: "",
    }
    const info: Info = {
      id: providerID,
      name: "Prawn",
      source: "config",
      env: [],
      options: {},
      models: { [modelID]: model },
    }
    const sdk = createOpenAICompatible({
      name: "prawn",
      baseURL: url,
      apiKey: "local",
      fetch: Object.assign(
        (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) =>
          fetch(input, { ...init, redirect: "error" }),
        { preconnect: fetch.preconnect },
      ),
    })
    const reject = () => Effect.die(new Error("Unknown Prawn model"))
    return Service.of({
      list: () => Effect.succeed({ [providerID]: info }),
      getProvider: (id) => (id === providerID ? Effect.succeed(info) : reject()),
      getModel: (id, key) => (id === providerID && key === modelID ? Effect.succeed(model) : reject()),
      getLanguage: (item) =>
        item.id === modelID && item.providerID === providerID ? Effect.succeed(sdk.languageModel(modelID)) : reject(),
      closest: () => Effect.succeed(undefined),
      getSmallModel: () => Effect.succeed(undefined),
      defaultModel: () => Effect.succeed({ providerID, modelID }),
    })
  })

  export function sort<T extends { id: string }>(models: T[]) {
    return models
  }

  export function parseModel(model: string) {
    const [providerID, ...rest] = model.split("/")
    return {
      providerID: ProviderID.make(providerID),
      modelID: ModelID.make(rest.join("/")),
    }
  }

  export const ModelNotFoundError = NamedError.create(
    "ProviderModelNotFoundError",
    z.object({
      providerID: ProviderID.zod,
      modelID: ModelID.zod,
      suggestions: z.array(z.string()).optional(),
    }),
  )

  export const InitError = NamedError.create(
    "ProviderInitError",
    z.object({
      providerID: ProviderID.zod,
    }),
  )
}
