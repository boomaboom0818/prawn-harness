import type { ComponentProps } from "solid-js"
export const Mark = (props: {class?: string}) => <span class={props.class}>P</span>
export const Splash = (props: Pick<ComponentProps<"svg">,"ref"|"class">) => <svg {...props} viewBox="0 0 100 40"><text y="30" fill="currentColor">Prawn</text></svg>
export const Logo = (props: {class?:string}) => <span class={props.class}>Prawn</span>
