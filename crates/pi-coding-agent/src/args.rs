//! Command line arguments. The names are pi's, so scripts and habits carry over.

use std::path::PathBuf;

use pi_ai::ThinkingLevel;

pub const HELP: &str = "\
rusty-pi - a coding agent for the terminal

Usage: rusty-pi [options] [@files...] [messages...]

Modes
  (default)                   Interactive
  -p, --print                 Answer and exit. Also used when input is piped in
  --mode <text|json|rpc>      text: print the answer. json: print every event as a line of JSON.
                              rpc: read commands from stdin, for use by other programs

Model
  --model <name>              Id, provider/id or part of a name, optionally with :<thinking>
  --provider <name>           Only look for --model at this provider
  --thinking <level>          off, minimal, low, medium, high, xhigh or max
  --models <a,b,...>          Models that Ctrl+P cycles through. * matches anything
  --list-models [search]      Show models that can be used, and exit
  --api-key <key>             Use this key and don't save it

Session
  -c, --continue              Continue the last session in this folder
  -r, --resume                Pick a session to continue
  --session <file|id>         Open a session. The start of an id is enough
  --session-id <id>           Open the session with this id, or create it
  --fork <file|id>            Continue from a copy of a session
  --session-dir <folder>      Where sessions are saved
  --no-session                Don't save anything
  -n, --name <name>           Name the session

Tools
  -t, --tools <a,b,...>       Use only these tools. +name and -name change the default set
  -xt, --exclude-tools <...>  Leave out these tools
  -nt, --no-tools             No tools at all
                              Available: read, bash, edit, write, grep, find, ls

Prompt and resources
  --system-prompt <text>      Replace the built-in instructions. May be a file
  --append-system-prompt <text>
                              Add to the instructions. May be a file, can be repeated
  --skill <path>              Load a skill file or folder, can be repeated
  --prompt-template <path>    Load a prompt template file or folder, can be repeated
  -ns, --no-skills            Don't look for skills
  -np, --no-prompt-templates  Don't look for prompt templates
  -nc, --no-context-files     Don't read AGENTS.md and CLAUDE.md
  -a, --approve               Trust this folder's .pi settings, skills and prompts for this run
  -na, --no-approve           Ignore them for this run

Other
  --agent-dir <folder>        Config folder. Default: $RUSTY_PI_DIR or ~/.rusty-pi
  -h, --help                  Show this help
  -v, --version               Show the version
  --                          Everything after this is a message

Examples
  rusty-pi
  rusty-pi -p \"What does this project do?\"
  rusty-pi --model sonnet:high @notes.md \"Implement this\"
  rusty-pi --tools read,grep,find,ls -p \"Review src/\"
  git diff | rusty-pi -p \"Write a commit message\"
";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Text,
    Json,
    Rpc,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Args {
    pub help: bool,
    pub version: bool,
    pub print: bool,
    pub mode: Option<Mode>,
    pub model: Option<String>,
    pub provider: Option<String>,
    pub thinking: Option<ThinkingLevel>,
    pub models: Vec<String>,
    /// `Some("")` lists all of them.
    pub list_models: Option<String>,
    pub api_key: Option<String>,
    pub continue_last: bool,
    pub resume: bool,
    pub session: Option<String>,
    pub session_id: Option<String>,
    pub fork: Option<String>,
    pub session_dir: Option<PathBuf>,
    pub no_session: bool,
    pub name: Option<String>,
    pub tools: Vec<String>,
    pub exclude_tools: Vec<String>,
    pub no_tools: bool,
    pub system_prompt: Option<String>,
    pub append_system_prompt: Vec<String>,
    pub skills: Vec<PathBuf>,
    pub templates: Vec<PathBuf>,
    pub no_skills: bool,
    pub no_templates: bool,
    pub no_context_files: bool,
    pub trust: Option<bool>,
    pub agent_dir: Option<PathBuf>,
    pub files: Vec<String>,
    pub messages: Vec<String>,
}

/// pi has these, rusty-pi does not. Saying so is kinder than "unknown option".
const NOT_SUPPORTED: [&str; 11] = [
    "--extension",
    "-e",
    "--no-extensions",
    "-ne",
    "--no-mcp",
    "--theme",
    "--use-theme",
    "--no-themes",
    "--export",
    "--tui-mode",
    "--no-builtin-tools",
];

fn list(text: &str) -> Vec<String> {
    text.split(',').map(str::trim).filter(|item| !item.is_empty()).map(Into::into).collect()
}

impl Args {
    pub fn parse(arguments: impl IntoIterator<Item = String>) -> Result<Self, String> {
        let mut args = Self::default();
        let mut rest = arguments.into_iter().peekable();
        while let Some(argument) = rest.next() {
            // Long options also take their value after an equals sign.
            let (flag, mut inline) = match argument.split_once('=') {
                Some((flag, value)) if flag.starts_with("--") => (flag.to_owned(), Some(value.to_owned())),
                _ => (argument.clone(), None),
            };
            let mut value = || {
                let value = inline.take().or_else(|| rest.next());
                value.ok_or_else(|| format!("{flag} needs a value"))
            };
            match flag.as_str() {
                "--" => {
                    args.messages.extend(rest);
                    break;
                }
                "-h" | "--help" => args.help = true,
                "-v" | "--version" => args.version = true,
                "-p" | "--print" => args.print = true,
                "--mode" => {
                    args.mode = Some(match value()?.as_str() {
                        "text" => Mode::Text,
                        "json" => Mode::Json,
                        "rpc" => Mode::Rpc,
                        other => return Err(format!("--mode is text, json or rpc, not \"{other}\"")),
                    });
                }
                "--model" => args.model = Some(value()?),
                "--provider" => args.provider = Some(value()?),
                "--thinking" => {
                    let level = value()?;
                    let known = level.parse().map_err(|()| {
                        let levels = ThinkingLevel::ALL.map(ThinkingLevel::as_str).join(", ");
                        format!("\"{level}\" is not a thinking level. Use one of: {levels}")
                    });
                    args.thinking = Some(known?);
                }
                "--models" => args.models = list(&value()?),
                "--list-models" => {
                    let search = inline.or_else(|| rest.next_if(|next| !next.starts_with(['-', '@'])));
                    args.list_models = Some(search.unwrap_or_default());
                }
                "--api-key" => args.api_key = Some(value()?),
                "-c" | "--continue" => args.continue_last = true,
                "-r" | "--resume" => args.resume = true,
                "--session" => args.session = Some(value()?),
                "--session-id" => args.session_id = Some(value()?),
                "--fork" => args.fork = Some(value()?),
                "--session-dir" => args.session_dir = Some(value()?.into()),
                "--no-session" => args.no_session = true,
                "-n" | "--name" => args.name = Some(value()?),
                "-t" | "--tools" => args.tools = list(&value()?),
                "-xt" | "--exclude-tools" => args.exclude_tools = list(&value()?),
                "-nt" | "--no-tools" => args.no_tools = true,
                "--system-prompt" => args.system_prompt = Some(value()?),
                "--append-system-prompt" => args.append_system_prompt.push(value()?),
                "--skill" => args.skills.push(value()?.into()),
                "--prompt-template" => args.templates.push(value()?.into()),
                "-ns" | "--no-skills" => args.no_skills = true,
                "-np" | "--no-prompt-templates" => args.no_templates = true,
                "-nc" | "--no-context-files" => args.no_context_files = true,
                "-a" | "--approve" => args.trust = Some(true),
                "-na" | "--no-approve" => args.trust = Some(false),
                "--agent-dir" => args.agent_dir = Some(value()?.into()),
                // Accepted without effect: rusty-pi makes no requests at startup.
                "--offline" | "--verbose" => {}
                other if NOT_SUPPORTED.contains(&other) => {
                    return Err(format!("{other} is an option of pi that rusty-pi does not support"));
                }
                other if other.starts_with('-') && other.len() > 1 => {
                    return Err(format!("Unknown option {other}. Run with --help for a list."));
                }
                _ => match argument.strip_prefix('@') {
                    Some(file) if !file.is_empty() => args.files.push(file.to_owned()),
                    _ => args.messages.push(argument),
                },
            }
        }
        let chosen = [
            args.continue_last,
            args.resume,
            args.session.is_some(),
            args.session_id.is_some(),
            args.fork.is_some(),
        ];
        if chosen.iter().filter(|chosen| **chosen).count() > 1 {
            return Err("Use only one of --continue, --resume, --session, --session-id and --fork".into());
        }
        Ok(args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Result<Args, String> {
        Args::parse(line.split_whitespace().map(Into::into))
    }

    #[test]
    fn reads_flags_files_and_messages() {
        let args = parse("-p --model=opus:high -nt @a.md hello --list-models -- -x @y").unwrap();
        assert!(args.print && args.no_tools);
        assert_eq!(args.model.as_deref(), Some("opus:high"));
        assert_eq!(args.files, ["a.md"]);
        assert_eq!(args.messages, ["hello", "-x", "@y"]);
        assert_eq!(args.list_models.as_deref(), Some(""));
        assert_eq!(parse("--list-models claude").unwrap().list_models.as_deref(), Some("claude"));
        assert_eq!(parse("-t read,+grep").unwrap().tools, ["read", "+grep"]);
    }

    #[test]
    fn explains_mistakes() {
        assert!(parse("--nope").unwrap_err().contains("--help"));
        assert!(parse("-e x").unwrap_err().contains("does not support"));
        assert!(parse("--model").unwrap_err().contains("needs a value"));
        assert!(parse("--thinking lots").unwrap_err().contains("medium"));
        assert!(parse("-c --fork x").unwrap_err().contains("only one"));
    }
}
