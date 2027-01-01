import z from "zod"
import { NamedError } from "@opencode-ai/util/error"
import { type LanguageModelV3 } from "@ai-sdk/provider"
import { Effect, Layer, Context } from "effect"
import { createOpenAICompatible } from "@ai-sdk/openai-compatible"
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

  // The launcher supplies a single local model. Never resolve credentials, scan
  // provider catalogs, install SDKs or redirect requests to another endpoint.
  export const defaultLayer = Layer.sync(Service, () => {
    const cfg = JSON.parse(process.env.OPENCODE_CONFIG_CONTENT ?? "{}")
    const port = process.env.PRAWN_MODEL_PORT ?? ""
    if (!/^[1-9]\d{0,4}$/.test(port) || Number(port) > 65535 || cfg.model !== "prawn/prawn2b")
      throw new Error("Missing local Prawn configuration")
    const url = "http://127.0.0.1:" + port + "/v1"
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
        toolcall: true,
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
      apiKey: process.env.PRAWN_INTERNAL_KEY || "local",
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
