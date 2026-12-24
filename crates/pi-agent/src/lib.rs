//! The agent loop: ask the model, run the tools it asks for, repeat.
//!
//! [`run_loop`] is the stateless core. [`Agent`] adds the conversation, message queues and
//! cancellation that an application needs.

mod agent;
mod agent_loop;
mod message;
mod tool;

pub use agent::{Agent, AgentError, QueueMode};
pub use agent_loop::{AgentEvent, Hooks, LoopConfig, NextTurn, NoHooks, run_loop};
pub use message::{AgentMessage, BashExecution, BranchSummary, CompactionSummary, CustomMessage, to_llm};
pub use tool::{ExecutionMode, Tool, ToolContext, ToolOutput};
