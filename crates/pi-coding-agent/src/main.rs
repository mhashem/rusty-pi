use std::io::{IsTerminal, Read};
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use pi_coding_agent::args::{Args, HELP, Mode};
use pi_coding_agent::modes;
use pi_coding_agent::paths::AgentDir;
use pi_coding_agent::registry::Registry;
use pi_coding_agent::setup::{Answer, Environment, Setup, prompts};
use pi_tui::{Terminal, fuzzy_filter};

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(code) => ExitCode::from(code as u8),
        Err(error) => {
            eprintln!("Error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<i32> {
    let args = Args::parse(std::env::args().skip(1)).map_err(anyhow::Error::msg)?;
    if args.help {
        print!("{HELP}");
        return Ok(0);
    }
    if args.version {
        println!("rusty-pi {}", env!("CARGO_PKG_VERSION"));
        return Ok(0);
    }
    if let Some(search) = &args.list_models {
        return list_models(&args, search);
    }
    let piped = read_piped_input(&args)?;
    let interactive = !args.print && args.mode.is_none() && Terminal::is_available();
    if args.resume && !interactive {
        bail!("--resume needs the interactive mode. Use --continue or --session here.");
    }
    let environment = Environment::new(&args, |folder| {
        if interactive {
            return modes::interactive::ask_for_trust(folder);
        }
        eprintln!(
            "Ignoring the settings, skills and prompts in {}/.pi because the folder is not trusted. Use --approve to load them.",
            folder.display()
        );
        Answer { trusted: false, remember: false }
    })?;
    let setup = Setup::new(&args, environment)?;
    for warning in &setup.warnings {
        eprintln!("Warning: {warning}");
    }
    if args.mode == Some(Mode::Rpc) {
        if !args.files.is_empty() || !args.messages.is_empty() {
            bail!("RPC mode takes prompts as commands on stdin, not as arguments");
        }
        return modes::rpc::run(setup).await;
    }
    let prompts = prompts(&args, piped)?;
    if interactive {
        return modes::interactive::run(setup, prompts, args.resume).await;
    }
    if prompts.is_empty() {
        bail!("There is no prompt. Use rusty-pi -p \"...\"");
    }
    modes::print::run(&setup.session, prompts, args.mode == Some(Mode::Json)).await
}

/// Input that was piped in becomes part of the prompt. In RPC mode it carries the commands.
fn read_piped_input(args: &Args) -> Result<Option<String>> {
    if args.mode == Some(Mode::Rpc) || std::io::stdin().is_terminal() {
        return Ok(None);
    }
    let mut bytes = Vec::new();
    std::io::stdin().read_to_end(&mut bytes).context("Could not read the piped input")?;
    Ok(Some(String::from_utf8_lossy(&bytes).into_owned()))
}

fn list_models(args: &Args, search: &str) -> Result<i32> {
    let dir = args.agent_dir.clone().map_or_else(AgentDir::from_env, AgentDir::new);
    let registry = Registry::load(&dir)?;
    let available = registry.available();
    if available.is_empty() {
        bail!(
            "No models can be used yet. Set an API key such as ANTHROPIC_API_KEY, or add a provider to {}",
            dir.join("models.json").display()
        );
    }
    let models = fuzzy_filter(search, &available, |model| format!("{} {}", model.reference(), model.name));
    let width = models.iter().map(|model| model.reference().len()).max().unwrap_or(0);
    for model in models {
        let thinking = if model.reasoning { "thinking" } else { "" };
        let images = if model.accepts_images() { "images" } else { "" };
        let line = format!(
            "{:width$}  {:>6}k  {thinking:8}  {images}",
            model.reference(),
            model.context_window / 1000
        );
        println!("{}", line.trim_end());
    }
    Ok(0)
}
