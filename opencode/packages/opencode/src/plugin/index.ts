import type { Hooks } from "@opencode-ai/plugin"
import { Effect, Layer, Context } from "effect"

export namespace Plugin {
  type TriggerName = {
    [K in keyof Hooks]-?: NonNullable<Hooks[K]> extends (input: any, output: any) => Promise<void> ? K : never
  }[keyof Hooks]

  export interface Interface {
    readonly trigger: <
      Name extends TriggerName,
      Input = Parameters<Required<Hooks>[Name]>[0],
      Output = Parameters<Required<Hooks>[Name]>[1],
    >(
      name: Name,
      input: Input,
      output: Output,
    ) => Effect.Effect<Output>
    readonly list: () => Effect.Effect<Hooks[]>
    readonly init: () => Effect.Effect<void>
  }

  export class Service extends Context.Service<Service, Interface>()("@opencode/Plugin") {}

  // Keep the OpenCode hook contract without loading third-party code.
  export const layer = Layer.succeed(
    Service,
    Service.of({
      trigger: (_, __, output) => Effect.succeed(output),
      list: () => Effect.succeed([]),
      init: () => Effect.void,
    }),
  )
  export const defaultLayer = layer
}
