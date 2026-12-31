# Vendored OpenCode

The canonical source is [opencode](../opencode/) in prawn-harness. It includes [OpenCode v1.4.4](https://github.com/anomalyco/opencode/tree/bddf83008360aa6633a4890a89c1b184a0169af3), its [MIT license](../opencode/LICENSE), and local student-chat changes. No separate remote or submodule is required.

The student entry accepts only prawn/prawn2b on loopback. The model port is supplied by the desktop process. Remote provider discovery, provider keys, catalog downloads, billing, the upstream updater and third-party plugin loading are unavailable in student chat.

The calculator is enabled by default for model sessions. Set PRAWN_MCP_PORT only for a trusted local course service exposing course_lookup over JSON HTTP at /mcp. The client negotiates MCP 2025-06-18 and restricts tool arguments to course codes. The session reports token counts and separates completed tool calls from failed or denied attempts.

The TUI, GitHub integration, LSP, worktrees, subagents, remote server, IDE extensions, sync and plugin infrastructure remain in source. The desktop entry does not expose all these features. Upstream extension manifests are development references and are not Prawn release installers.

Run `bun install --filter opencode --frozen-lockfile --ignore-scripts` in opencode, then `bun typecheck` in packages/opencode. From the harness root run `python -m fork.smoke` to exercise chat, tools, MCP and usage against temporary loopback fixtures.
