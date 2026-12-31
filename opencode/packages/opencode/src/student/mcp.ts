import { post, port } from "./http"

// Optional local MCP connection. Only a preapproved read-only course lookup
// is exposed. Never pass server-supplied schemas or instructions to the model.
export async function connect(value: string) {
  const target = port(value)
  const version = "2025-06-18"
  let id = 0
  const headers: Record<string, string> = { Accept: "application/json, text/event-stream" }
  async function rpc(method: string, params: object) {
    const request = {jsonrpc: "2.0", method, params, id: ++id}
    const {body, headers: response} = await post(target, "/mcp", request, headers)
    if (body?.id !== id || body.jsonrpc !== "2.0" || !body.result || body.error) throw Error("Invalid MCP response")
    if (method === "initialize") {
      const session = response.get("Mcp-Session-Id")
      if (session) headers["Mcp-Session-Id"] = session
    }
    return body.result
  }
  const hello = await rpc("initialize", {protocolVersion: version, capabilities: {}, clientInfo: {name:"Prawn", version:"1"}})
  if (hello.protocolVersion !== version || !hello.capabilities?.tools) throw Error("Incompatible MCP server")
  headers["MCP-Protocol-Version"] = version
  await post(target, "/mcp", {jsonrpc:"2.0", method:"notifications/initialized"}, headers)
  const list = await rpc("tools/list", {})
  if (!list.tools?.some((tool: {name:string}) => tool.name === "course_lookup")) throw Error("Missing course lookup")
  return async (course: string) => {
    const result = await rpc("tools/call", {name:"course_lookup", arguments:{course}})
    const content = result.content?.[0]
    if (result.isError || content?.type !== "text" || typeof content.text !== "string") throw Error("Course lookup failed")
    return content.text.slice(0, 2048)
  }
}
