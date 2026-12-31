import { readdir } from "node:fs/promises"
import path from "node:path"
import { createSolidTransformPlugin } from "@opentui/solid/bun-plugin"

process.chdir(path.resolve(import.meta.dir, ".."))
const folders = (await readdir("migration")).filter(name => /^\d{14}/.test(name)).sort()
const migrations = await Promise.all(folders.map(async name => {
  const iso = name.slice(0,14).replace(/^(....)(..)(..)(..)(..)(..)$/, "$1-$2-$3T$4:$5:$6Z")
  return {name, timestamp: Date.parse(iso), sql: await Bun.file("migration/"+name+"/migration.sql").text()}
}))
const mac = process.argv.includes("--mac")
const out = path.resolve("../../../runtime", mac ? "mac-arm64/opencode" : "opencode.exe")
await Bun.build({
  entrypoints: ["./src/index.ts"], minify:true, conditions:["browser"], external:["node-gyp"],
  plugins:[createSolidTransformPlugin()],
  compile:{target:mac ? "bun-darwin-arm64" : "bun-windows-x64", outfile:out,
           autoloadBunfig:false,autoloadDotenv:false,autoloadTsconfig:false,autoloadPackageJson:false},
  define:{ OPENCODE_VERSION: "'1.4.4'", OPENCODE_CHANNEL:"'prawn'", OPENCODE_MIGRATIONS:JSON.stringify(migrations)}
})
console.log(out)
