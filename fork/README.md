# Vendored OpenCode

The canonical source is [opencode](../opencode/) in prawn-harness. It includes [OpenCode v1.4.4](https://github.com/anomalyco/opencode/tree/bddf83008360aa6633a4890a89c1b184a0169af3), its [MIT license](../opencode/LICENSE), and local student-chat changes. No separate remote or submodule is required.

The desktop entry accepts only the isolated student chat invocation and a version probe. It runs OpenCode session services directly with one local provider. Plugin loading, remote provider discovery, title generation and tool enumeration are disabled for this path. Upstream applications and tests are included as source and are outside the student entry point.

Use Bun 1.3.11 in the opencode directory. Run `bun install --filter opencode --ignore-scripts --no-save`, then `bun typecheck` in packages/opencode. From the harness root run `python -m fork.smoke` to test the vendored source with a temporary profile and loopback fixture.
