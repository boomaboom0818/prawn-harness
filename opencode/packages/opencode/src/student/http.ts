export function port(value: string | undefined) {
  if (!value || !/^[1-9]\d{0,4}$/.test(value) || Number(value) > 65535) throw Error("Invalid local port")
  return Number(value)
}

export async function post(port: number, path: string, data: unknown, headers = {}) {
  const response = await fetch("http://127.0.0.1:" + port + path, {
    method: "POST", redirect: "error",
    headers: { "Content-Type": "application/json", ...headers },
    body: JSON.stringify(data), signal: AbortSignal.timeout(path === "/mcp" ? 5000 : 90000),
  })
  if (!response.ok) throw Error("Local service failed")
  if (response.status === 202) return { headers: response.headers, body: null }
  const reader = response.body?.getReader()
  if (!reader) throw Error("Empty response")
  const decoder = new TextDecoder()
  let text = ""
  let size = 0
  while (true) {
    const part = await reader.read()
    if (part.done) break
    size += part.value.byteLength
    if (size > 262144) {
      await reader.cancel()
      throw Error("Response exceeds limit")
    }
    text += decoder.decode(part.value, { stream: true })
  }
  return { headers: response.headers, body: JSON.parse(text + decoder.decode()) }
}
