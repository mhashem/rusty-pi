# rusty-pi

A coding agent that lives in your terminal. You tell it what you want, it reads your code, edits files and runs commands until the job is done.

It's a Rust port of [pi](https://github.com/earendil-works/pi). You get one binary of about 14 MB and don't need Node.

> [!NOTE]
> This is young. The tests run against scripted model servers, not the real ones, so the first person to try a given provider may find something. If that's you, please [open an issue](https://github.com/mhashem/rusty-pi/issues).

## Install

You need Rust 1.89 or newer, on Linux or macOS.

```bash
cargo install --git https://github.com/mhashem/rusty-pi pi-coding-agent
```

## First run

Set an API key and start it inside a project:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
cd my-project
rusty-pi
```

Or skip the `export` and type `/login` once it's running. OpenAI, Gemini, OpenRouter, DeepSeek, Groq, xAI and about 25 others work the same way.

Then just talk to it:

```
Why does the login test fail? Fix it and run it again.
```

**It doesn't ask before it runs a command or changes a file.** That's how pi works too. Use git, and use a container if you don't trust what you're pointing it at.

## Everyday use

| | |
|---|---|
| `@` | Find a file and mention it |
| `!npm test` | Run a command yourself and let the model see the output. `!!` keeps it private |
| Enter while it works | Steer it. Your message arrives after the current step |
| Alt+Enter while it works | Queue something for when it's done |
| Esc | Stop |
| Ctrl+L, Shift+Tab | Change the model, change how much it thinks |
| Ctrl+G | Write a long message in your own editor |
| `/tree` | Go back to an earlier point and try something else. Nothing is lost |
| `/resume` | Pick up an old session |
| `/help` | Everything else |

It works without the interface as well:

```bash
rusty-pi -p "What does this project do?"
git diff | rusty-pi -p "Write a commit message"
rusty-pi --tools read,grep,find,ls -p "Review src/ and don't touch anything"
rusty-pi --mode json -p "..."   # every event as a line of JSON
rusty-pi --mode rpc             # drive it from another program
```

`rusty-pi --help` has all the flags.

## Make it yours

Your own files go in `~/.rusty-pi`. A project can bring the same things in a `.pi` folder, which is only used after you say you trust it.

| File | What it's for |
|---|---|
| `AGENTS.md` | Things the agent should always know. In a project it sits next to your code, not in `.pi`. `CLAUDE.md` works too |
| `prompts/review.md` | A prompt you can call with `/review`. `$1` and `$@` are what you type after it |
| `skills/<name>/SKILL.md` | Instructions the agent reads when a task needs them |
| `settings.json` | Defaults, such as `defaultModel`, `defaultThinkingLevel` or `theme` (`dark` or `light`) |
| `keybindings.json` | Your keys. Only in `~/.rusty-pi` |
| `models.json` | Your own models. Only in `~/.rusty-pi` |

For example, this `models.json` adds a model that runs on your machine with Ollama:

```json
{
  "providers": {
    "ollama": {
      "baseUrl": "http://localhost:11434/v1",
      "api": "openai-completions",
      "apiKey": "ollama",
      "models": [{ "id": "qwen3-coder", "contextWindow": 32768 }]
    }
  }
}
```

```bash
rusty-pi --model ollama/qwen3-coder
```

## Coming from pi

Sessions, `models.json`, prompt templates, skills, JSON events and the RPC protocol use pi's formats. A session started in one can be continued in the other: `rusty-pi --session path/to/session.jsonl`.

What's missing:

- Extensions and packages. They're TypeScript and would need a JavaScript runtime
- Signing in with a Claude, ChatGPT or Copilot subscription. You need an API key
- Amazon Bedrock, Google Vertex, Azure and Mistral's own API
- MCP servers, HTML export, sharing and custom themes
- Windows

If you need any of those, use pi. It's the original, and it does more.

## The code

Four crates, each built on the ones above it:

| Crate | What it does |
|---|---|
| `pi-ai` | Talks to the providers and streams their answers |
| `pi-agent` | The loop: ask the model, run the tools it wants, repeat |
| `pi-tui` | The editor, lists, Markdown and drawing |
| `pi-coding-agent` | The program: tools, sessions, commands |

```bash
cargo test --workspace
```

No API key needed for that. To release, push a tag like `v0.1.0`; GitHub builds the Linux and macOS binaries.

## Credit

The design is [Earendil's](https://github.com/earendil-works/pi), and so is much of the thinking behind it. This port isn't affiliated with them. Both projects are MIT licensed; see [LICENSE](LICENSE).
