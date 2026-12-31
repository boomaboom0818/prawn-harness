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
        const history = await runtime.runPromise(
          attach(
            Effect.gen(function* () {
              const sessions = yield* Session.Service
              const prompts = yield* SessionPrompt.Service
              const session = yield* sessions.create({ title: "Study chat" })
              yield* prompts.prompt({
                sessionID: session.id,
                model: Provider.parseModel(model),
                agent: "student",
                parts: [{ type: "text", text }],
              })
              return yield* sessions.messages({ sessionID: session.id })
            }),
          ),
        )
        const usage = {input:0, output:0, tools:0, failed:0, complete:true}
        for (const {info, parts} of history) {
          if (info.role !== "assistant") continue
          if (info.error) throw Error("Local inference failed")
          usage.input += info.tokens.input + info.tokens.cache.read + info.tokens.cache.write
          usage.output += info.tokens.output + info.tokens.reasoning
          usage.complete &&= info.tokens.total !== undefined || info.tokens.input + info.tokens.output > 0
          for (const part of parts) {
            if (part.type !== "tool") continue
            if (part.state.status === "completed") usage.tools++
            else usage.failed++
          }
        }
        const last = history.at(-1)
        if (last?.info.role !== "assistant" || last.parts.some((p) => p.type === "tool"))
          throw Error("Incomplete model response")
        return {answer: last.parts.flatMap((p) => p.type === "text" ? [p.text] : []).join("\n"), usage}
      } finally {
        await runtime.dispose()
        await Instance.dispose()
      }
    },
  })
}
