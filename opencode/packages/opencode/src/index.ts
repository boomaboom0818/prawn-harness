// Only the private desktop adapter may start this build. Validate before importing
// OpenCode modules, which can initialize storage on import.
const args = process.argv.slice(2)
if (args.length === 1 && args[0] === "--prawn-version") {
  console.log("prawn-opencode-1.4.4-1")
  process.exit(0)
}

const root = process.cwd()
const keys = ["HOME", "USERPROFILE", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"]
const model = args[7]
if (
  args.length !== 10 ||
  args.slice(0, 7).join(" ") !== "run --standalone --format json --agent student --model" ||
  model !== "prawn/prawn2b" ||
  args[8] !== "--title" ||
  args[9] !== "Study chat" ||
  !keys.every((key) => process.env[key] === root) ||
  !process.env.OPENCODE_CONFIG_CONTENT
)
  process.exit(2)

const cfg = JSON.parse(process.env.OPENCODE_CONFIG_CONTENT)
if (
  cfg.model !== model ||
  cfg.enabled_providers?.length !== 1 ||
  cfg.enabled_providers[0] !== "prawn" ||
  cfg.provider !== undefined ||
  !/^[1-9]\d{0,4}$/.test(process.env.PRAWN_MODEL_PORT ?? "") ||
  Number(process.env.PRAWN_MODEL_PORT) > 65535 ||
  cfg.permission?.["*"] !== "deny"
)
  process.exit(2)

process.env.OPENCODE_PURE = "1"
const text = await Bun.stdin.text()
if (!text.trim()) process.exit(2)
const { chat } = await import("./prawn")
const { answer, usage } = await chat(model, text)
console.log(JSON.stringify({ type: "text", part: { text: answer }, usage }))
process.exit(0)
