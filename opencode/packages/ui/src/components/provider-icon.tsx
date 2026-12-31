import type { JSX } from "solid-js"
export type ProviderIconProps = JSX.SVGElementTags["svg"] & { id: string }
export function ProviderIcon(props: ProviderIconProps) {
  return <svg class={props.class} viewBox="0 0 16 16" aria-label="Prawn"><circle cx="8" cy="8" r="6" fill="currentColor" /></svg>
}
