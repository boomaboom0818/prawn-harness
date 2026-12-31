import { EffectLogger } from "./effect/logger"
import "./server/projectors"
import { Effect, Layer, ManagedRuntime } from "effect"
import { attach, memoMap } from "./effect/run-service"
import { Instance } from "./project/instance"
import { Provider } from "./provider/provider"
import { Session } from "./session"
import { SessionPrompt } from "./session/prompt"

export async function chat(model: string, text: string) {
  return Instance.provide({
    directory: process.cwd(),
    async fn() {
      const runtime = ManagedRuntime.make(
        Layer.mergeAll(EffectLogger.layer, Session.defaultLayer, SessionPrompt.defaultLayer),
        { memoMap },
      )
      try {
        const answer = await runtime.runPromise(
          attach(
            Effect.gen(function* () {
              const sessions = yield* Session.Service
              const prompts = yield* SessionPrompt.Service
              const session = yield* sessions.create({ title: "Study chat" })
              return yield* prompts.prompt({
                sessionID: session.id,
                model: Provider.parseModel(model),
                agent: "student",
                parts: [{ type: "text", text }],
              })
            }),
          ),
        )
        if (answer.info.role !== "assistant" || answer.info.error || answer.parts.some((p) => p.type === "tool"))
          throw new Error("Unexpected response")
        return answer.parts.flatMap((p) => (p.type === "text" ? [p.text] : [])).join("\n")
      } finally {
        await runtime.dispose()
        await Instance.dispose()
      }
    },
  })
}
