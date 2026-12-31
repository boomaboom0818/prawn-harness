import { tool, type Tool } from "ai"
import z from "zod"
import { connect } from "./mcp"

let lookup: ReturnType<typeof connect> | undefined
let remaining = 4

function reserve() {
  if (--remaining < 0) throw Error("Tool budget exhausted")
}

export function studentTools() {
  if (remaining <= 0) return {}
  const tools: Record<string, Tool> = {
    calculate: tool({
      inputSchema: z.strictObject({a:z.number(), op:z.enum(["+","-","*","/"]), b:z.number()}),
      async execute({a,op,b}) {
        reserve()
        const result = op==="+" ? a+b : op==="-" ? a-b : op==="*" ? a*b : a/b
        if (!Number.isFinite(result)) throw Error("Invalid calculation")
        return {title:"Calculator",output:String(result),metadata:{}}
      },
    }),
  }
  const value = process.env.PRAWN_MCP_PORT
  if (value) tools.course_lookup = tool({
    inputSchema: z.strictObject({course:z.string().regex(/^[a-zA-Z0-9 -]{1,64}$/)}),
    async execute({course}) {
      reserve()
      lookup ??= connect(value)
      return {title:"Course lookup",output:await (await lookup)(course),metadata:{}}
    },
  })
  return tools
}
