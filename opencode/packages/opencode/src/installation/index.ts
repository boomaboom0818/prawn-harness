import { CHANNEL as channel, VERSION as version } from "./meta"

export namespace Installation {
  export const VERSION = version
  export const CHANNEL = channel

  export function isPreview() {
    return CHANNEL !== "latest"
  }

  export function isLocal() {
    return CHANNEL === "local"
  }

}
