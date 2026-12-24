# rusty-pi

A Rust port of [pi](https://github.com/earendil-works/pi), the small, hackable coding agent for the terminal.

**This is a work in progress.** The libraries underneath are done and tested. The agent you can actually run is being built right now, one [issue](https://github.com/mhashem/rusty-pi/issues) at a time.

## What's here so far

| Crate | What it does |
|---|---|
| `pi-ai` | Talks to LLM providers and streams their answers. Knows about 1,300 models. |
| `pi-agent` | The loop: ask the model, run the tools it wants, repeat. |
| `pi-tui` | Terminal widgets: a text editor, a picker, Markdown, and a renderer that only redraws what changed. |

You need Rust 1.89 or newer.

```bash
cargo test --workspace
```

## Credit

The design comes from [pi](https://github.com/earendil-works/pi) by Earendil Inc. and its contributors. If you want the full-featured, supported version, use theirs. Both projects are MIT licensed; see [LICENSE](LICENSE).
