//! POST a JSON body and read the reply as server-sent events, retrying before the stream starts.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::{Duration, SystemTime};

use futures::StreamExt;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde_json::Value;

use crate::errors::ProviderError;
use crate::models::Model;
use crate::sse::{SseDecoder, SseEvent};
use crate::types::StreamOptions;

const USER_AGENT: &str = concat!("rusty-pi/", env!("CARGO_PKG_VERSION"));

fn client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .connect_timeout(Duration::from_secs(30))
            // Time between two reads, not the whole response: long answers are fine, dead sockets
            // are not.
            .read_timeout(Duration::from_secs(600))
            .build()
            .expect("the TLS backend initialises")
    })
}

pub(crate) struct Request<'a> {
    pub model: &'a Model,
    /// Appended to the model's base URL.
    pub path: String,
    /// Headers the wire protocol needs, before the model's and the caller's.
    pub headers: Vec<(&'static str, String)>,
    pub body: Value,
}

pub(crate) struct SseStream {
    response: reqwest::Response,
    decoder: SseDecoder,
    ready: std::collections::VecDeque<SseEvent>,
    finished: bool,
    signal: tokio_util::sync::CancellationToken,
}

impl SseStream {
    pub async fn next(&mut self) -> Result<Option<SseEvent>, ProviderError> {
        loop {
            if let Some(event) = self.ready.pop_front() {
                return Ok(Some(event));
            }
            if self.finished {
                return Ok(None);
            }
            let chunk = tokio::select! {
                biased;
                () = self.signal.cancelled() => return Err(ProviderError::aborted()),
                chunk = self.response.chunk() => chunk.map_err(ProviderError::network)?,
            };
            match chunk {
                Some(bytes) => self.ready.extend(self.decoder.push(&bytes)),
                None => {
                    self.finished = true;
                    self.ready.extend(self.decoder.finish());
                }
            }
        }
    }
}

pub(crate) async fn post_sse(
    request: Request<'_>,
    options: &StreamOptions,
) -> Result<SseStream, ProviderError> {
    let url =
        format!("{}{}", expand_placeholders(&request.model.base_url)?.trim_end_matches('/'), request.path);
    let headers = merge_headers(&request, options)?;
    let body = serde_json::to_vec(&request.body).map_err(|error| ProviderError::other(error.to_string()))?;
    let mut attempt = 0;
    loop {
        let send = client().post(&url).headers(headers.clone()).body(body.clone()).send();
        let result = tokio::select! {
            biased;
            () = options.signal.cancelled() => return Err(ProviderError::aborted()),
            result = send => result,
        };
        let (error, retry_after) = match result {
            Ok(response) if response.status().is_success() => {
                return Ok(SseStream {
                    response,
                    decoder: SseDecoder::default(),
                    ready: Default::default(),
                    finished: false,
                    signal: options.signal.clone(),
                });
            }
            Ok(response) => {
                let retry_after = retry_after(response.headers());
                let status = response.status().as_u16();
                (ProviderError::http(status, &read_error_body(response).await), retry_after)
            }
            Err(error) => (ProviderError::network(error), None),
        };
        let delay = retry_after.unwrap_or(Duration::from_millis(500 << attempt.min(5)));
        if attempt >= options.max_retries || !error.worth_resending() {
            return Err(error);
        }
        if delay > options.max_retry_delay {
            let note = format!(" (retry delay of {}s requested)", delay.as_secs());
            return Err(ProviderError { message: error.message.clone() + &note, ..error });
        }
        attempt += 1;
        tokio::select! {
            () = options.signal.cancelled() => return Err(ProviderError::aborted()),
            () = tokio::time::sleep(delay) => {}
        }
    }
}

/// Error bodies can be whole HTML pages. A few kilobytes are enough to explain a failure.
async fn read_error_body(response: reqwest::Response) -> String {
    const LIMIT: usize = 8 * 1024;
    let mut body = Vec::new();
    let mut chunks = response.bytes_stream();
    while let Some(Ok(chunk)) = chunks.next().await {
        body.extend_from_slice(&chunk);
        if body.len() >= LIMIT {
            body.truncate(LIMIT);
            break;
        }
    }
    String::from_utf8_lossy(&body).trim().to_owned()
}

fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    let number = |name: &str| headers.get(name)?.to_str().ok()?.trim().parse::<f64>().ok();
    let millis =
        number("retry-after-ms").or_else(|| number("retry-after").map(|seconds| seconds * 1000.0))?;
    (millis >= 0.0 && millis.is_finite()).then(|| Duration::from_millis(millis as u64))
}

fn merge_headers(request: &Request<'_>, options: &StreamOptions) -> Result<HeaderMap, ProviderError> {
    let mut merged: HashMap<String, Option<String>> = HashMap::new();
    merged.insert("content-type".into(), Some("application/json".into()));
    merged.insert("accept".into(), Some("text/event-stream".into()));
    for (name, value) in &request.headers {
        merged.insert(name.to_string(), Some(value.clone()));
    }
    if let Some(session) = &options.session_id
        && request.model.provider.starts_with("opencode")
    {
        merged.insert("x-opencode-session".into(), Some(session.clone()));
    }
    for (name, value) in &request.model.headers {
        merged.insert(name.to_lowercase(), Some(value.clone()));
    }
    for (name, value) in &options.headers {
        merged.insert(name.to_lowercase(), value.clone());
    }
    let mut headers = HeaderMap::new();
    for (name, value) in merged {
        let Some(value) = value else { continue };
        let invalid = || ProviderError::other(format!("Header \"{name}\" is not valid"));
        let mut value = HeaderValue::from_str(&value).map_err(|_| invalid())?;
        value.set_sensitive(true);
        headers.insert(HeaderName::from_bytes(name.as_bytes()).map_err(|_| invalid())?, value);
    }
    Ok(headers)
}

/// Fills `{CLOUDFLARE_ACCOUNT_ID}`-style placeholders in catalog URLs from the environment.
fn expand_placeholders(url: &str) -> Result<String, ProviderError> {
    let mut expanded = String::new();
    let mut rest = url;
    while let Some((before, after)) = rest.split_once('{') {
        let Some((name, tail)) = after.split_once('}') else { break };
        let value = std::env::var(name)
            .map_err(|_| ProviderError::other(format!("Set {name} to use this provider")))?;
        expanded.push_str(before);
        expanded.push_str(&value);
        rest = tail;
    }
    Ok(expanded + rest)
}

/// Milliseconds are not needed here, only something unique per process and call.
pub(crate) fn unique_suffix() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |time| time.as_nanos());
    format!("{nanos:x}{:x}", COUNTER.fetch_add(1, Ordering::Relaxed))
}
