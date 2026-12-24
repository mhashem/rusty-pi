//! The system prompt.

use std::path::Path;

use pi_ai::Model;

use crate::resources::{Resources, Skill};
use crate::tools::prompt_notes;

const INTRODUCTION: &str = "You are a coding agent working in the user's terminal. You read and change files and run commands with the tools you are given, until the user's task is done.";

/// Advice that holds whatever the tools are.
const GENERAL: [&str; 3] = [
    "Keep answers short and to the point",
    "Name the files you talk about by their path",
    "Check your changes when there is a quick way to do so",
];

pub struct PromptInput<'a> {
    /// Replaces the built-in instructions.
    pub custom: Option<&'a str>,
    /// Added after the instructions.
    pub append: &'a [String],
    pub tools: &'a [String],
    pub model: Option<&'a Model>,
    pub cwd: &'a Path,
    pub resources: &'a Resources,
}

pub fn build(input: &PromptInput<'_>) -> String {
    let resources = input.resources;
    let mut parts = Vec::new();
    match input.custom.or(resources.system.as_deref()) {
        Some(custom) => parts.push(custom.trim().to_owned()),
        None => {
            parts.push(INTRODUCTION.to_owned());
            parts.push(tagged("tools", &tool_list(input.tools)));
            parts.push(tagged("rules", &rules(input.tools)));
        }
    }
    parts.extend(resources.append_system.iter().chain(input.append).map(|text| text.trim().to_owned()));
    if !resources.context_files.is_empty() {
        let files = resources.context_files.iter().map(|file| {
            format!(
                "<instructions path=\"{}\">\n{}\n</instructions>",
                escape(&file.path.display().to_string()),
                file.content.trim()
            )
        });
        let files = files.collect::<Vec<_>>().join("\n\n");
        let note = "The user and this project ask you to follow these instructions. Where they disagree, the later one counts.";
        parts.push(tagged("project_context", &format!("{note}\n\n{files}")));
    }
    // Skills are files, so they are useless without a way to read them.
    let reader = ["read", "bash"].into_iter().find(|name| input.tools.iter().any(|tool| tool == name));
    let skills: Vec<&Skill> = resources.skills.iter().filter(|skill| !skill.manual).collect();
    if let Some(reader) = reader
        && !skills.is_empty()
    {
        parts.push(tagged("skills", &skill_list(&skills, reader)));
    }
    if let Some(model) = input.model {
        parts.push(tagged("model", &format!("You are {} ({}).", model.name, model.reference())));
    }
    parts.push(tagged("cwd", &input.cwd.display().to_string()));
    parts.retain(|part| !part.is_empty());
    parts.join("\n\n")
}

fn tagged(name: &str, content: &str) -> String {
    format!("<{name}>\n{content}\n</{name}>")
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn tool_list(tools: &[String]) -> String {
    let lines: Vec<String> =
        tools.iter().filter_map(|name| Some(format!("- {name}: {}", prompt_notes(name)?.0))).collect();
    if lines.is_empty() { "You have no tools in this session.".into() } else { lines.join("\n") }
}

fn rules(tools: &[String]) -> String {
    let has = |name: &str| tools.iter().any(|tool| tool == name);
    let mut rules: Vec<&str> = Vec::new();
    if has("bash") && !has("grep") && !has("find") {
        rules.push("Use bash to list, find and search files");
    }
    let advice = tools.iter().filter_map(|name| prompt_notes(name)).flat_map(|(_, advice)| advice);
    for rule in advice.chain(&GENERAL) {
        if !rules.contains(rule) {
            rules.push(rule);
        }
    }
    rules.iter().map(|rule| format!("- {rule}")).collect::<Vec<_>>().join("\n")
}

fn skill_list(skills: &[&Skill], reader: &str) -> String {
    let mut text = format!(
        "Each skill is a file with instructions for one kind of task. When a task fits a description, load the file with {reader} first. Paths inside a skill are relative to its folder.\n"
    );
    for skill in skills {
        text.push_str(&format!(
            "\n<skill>\n<name>{}</name>\n<description>{}</description>\n<location>{}</location>\n</skill>",
            skill.name,
            escape(&skill.description),
            escape(&skill.path.display().to_string()),
        ));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::ContextFile;

    fn prompt(tools: &[&str], custom: Option<&str>) -> String {
        let skill = |name: &str, manual| Skill {
            name: name.into(),
            description: "a < b".into(),
            path: "/s/SKILL.md".into(),
            manual,
        };
        let resources = Resources {
            context_files: vec![ContextFile { path: "/w/AGENTS.md".into(), content: "Use tabs.\n".into() }],
            skills: vec![skill("shown", false), skill("hidden", true)],
            ..Default::default()
        };
        let tools: Vec<String> = tools.iter().map(|name| name.to_string()).collect();
        let append = ["Speak like a pirate.".to_owned()];
        let input = PromptInput {
            custom,
            append: &append,
            tools: &tools,
            model: None,
            cwd: Path::new("/w"),
            resources: &resources,
        };
        build(&input)
    }

    #[test]
    fn describes_tools_context_and_skills() {
        let text = prompt(&["read", "bash"], None);
        for expected in [
            "- read: ",
            "Use bash to list",
            "Speak like a pirate.",
            "Use tabs.\n</instructions>",
            "a &lt; b",
            "<cwd>\n/w\n</cwd>",
        ] {
            assert!(text.contains(expected), "{expected} is missing in\n{text}");
        }
        assert!(!text.contains("hidden") && !text.contains("- edit"));
    }

    #[test]
    fn a_custom_prompt_replaces_the_instructions_only() {
        let text = prompt(&["ls"], Some("Be kind."));
        assert!(text.starts_with("Be kind.\n\nSpeak like a pirate."));
        assert!(text.contains("Use tabs.") && !text.contains("<tools>"));
        assert!(!text.contains("<skills>"), "nothing can read the skill files");
    }
}
