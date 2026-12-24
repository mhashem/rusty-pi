//! One streaming interface over several LLM APIs.
//!
//! [`Client`] picks the wire protocol from [`Model::api`] and turns the provider's stream into
//! [`AssistantEvent`]s. Everything above this crate works with the [`Provider`] trait, so tests can
//! swap in [`faux::FauxProvider`].

mod api;
pub mod env;
pub mod errors;
pub mod estimate;
pub mod faux;
mod http;
pub mod json;
pub mod models;
mod sse;
mod stream;
mod transform;
pub mod types;
pub mod validate;

pub use models::{Catalog, Model, ThinkingLevel};
pub use stream::{Client, EventStream, Provider};
pub use tokio_util::sync::CancellationToken;
pub use types::*;
