import type { Provider } from "./provider"
import type { JSONSchema7 } from "@ai-sdk/provider"
import type { JSONSchema } from "zod/v4/core"

export namespace ProviderTransform {
  export const OUTPUT_TOKEN_MAX = 1024
  export function maxOutputTokens(model: Provider.Model) {
    return Math.min(OUTPUT_TOKEN_MAX, model.limit.output)
  }
  export function schema(_model: Provider.Model, schema: JSONSchema.BaseSchema | JSONSchema7): JSONSchema7 {
    return schema as JSONSchema7
  }
}
