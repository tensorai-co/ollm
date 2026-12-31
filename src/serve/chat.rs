//! `POST /v1/chat/completions`

use std::{
    convert::Infallible,
    hash::{BuildHasher, RandomState},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    extract::{State, rejection::JsonRejection},
    response::{
        IntoResponse, Response,
        sse::{Event as Sse, KeepAlive},
    },
};
use llm::{Event, Finish, Message, ReplyStream, Role, Summary, TextRequest};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{Server, error::ApiError};

/// What `ollm` understands. Everything else ends up in `rest`.
#[derive(Deserialize)]
pub struct Body {
    model: String,
    messages: Vec<Incoming>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    /// Not from OpenAI, but the same in vLLM and llama.cpp. -1 means all, too.
    top_k: Option<i64>,
    /// The same in vLLM
    repetition_penalty: Option<f32>,
    seed: Option<i64>,
    stop: Option<Stop>,
    /// Values for the chat template, as in vLLM and llama.cpp
    chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Deserialize)]
struct StreamOptions {
    include_usage: Option<bool>,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct Incoming {
    role: String,
    content: Option<Content>,
    /// What the model thought before, under both names that are in use
    #[serde(alias = "reasoning")]
    reasoning_content: Option<String>,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Map<String, Value>>),
}

/// Whether a setting that `ollm` does not have changes nothing with this value.
fn is_harmless(name: &str, value: &Value) -> bool {
    match name {
        _ if value.is_null() => true,
        // Only notes for the server
        "user" | "metadata" | "safety_identifier" | "prompt_cache_key" => true,
        "n" => value == 1,
        "frequency_penalty" | "presence_penalty" | "top_logprobs" | "min_p" => {
            value.as_f64() == Some(0.0)
        }
        "logprobs" | "store" => value == false,
        "logit_bias" => value.as_object().is_some_and(Map::is_empty),
        "tools" => value.as_array().is_some_and(Vec::is_empty),
        // Without tools, these say nothing.
        "tool_choice" => value == "none" || value == "auto",
        "parallel_tool_calls" => true,
        "response_format" => value["type"] == "text",
        "modalities" => *value == json!(["text"]),
        "service_tier" => value == "auto" || value == "default",
        _ => false,
    }
}

fn check(rest: &Map<String, Value>, place: &str) -> Result<(), ApiError> {
    match rest.iter().find(|(name, value)| !is_harmless(name, value)) {
        Some((name, _)) => Err(ApiError::unsupported(format!("{place}{name}"))),
        None => Ok(()),
    }
}

impl Incoming {
    fn message(self, index: usize) -> Result<Message, ApiError> {
        let place = format!("messages[{index}].");
        check(&self.rest, &place).or_else(|error| {
            // An empty list is no call.
            let calls = self.rest.get("tool_calls").and_then(Value::as_array);
            let only = self
                .rest
                .iter()
                .all(|(name, value)| is_harmless(name, value) || name == "tool_calls");
            if only && calls.is_some_and(Vec::is_empty) {
                Ok(())
            } else {
                Err(error)
            }
        })?;
        let role = match &*self.role {
            "system" | "developer" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            _ => return Err(ApiError::unsupported(format!("{place}role"))),
        };
        let text = match self.content {
            Some(Content::Text(text)) => text,
            Some(Content::Parts(parts)) => {
                let mut texts = Vec::new();
                for part in parts {
                    match part.get("text").and_then(Value::as_str) {
                        Some(text) if part["type"] == "text" => texts.push(text.to_owned()),
                        _ => return Err(ApiError::unsupported(format!("{place}content"))),
                    }
                }
                texts.join("\n")
            }
            None if role == Role::Assistant => String::new(),
            None => return Err(ApiError::invalid(format!("{place}content is missing"))),
        };
        let mut message = Message::new(role, text);
        message.reasoning = self.reasoning_content.filter(|_| role == Role::Assistant);
        Ok(message)
    }
}

impl Body {
    /// Checks everything and makes the request.
    fn request(self, server: &Server) -> Result<TextRequest, ApiError> {
        if !server.is_named(&self.model) {
            return Err(ApiError::unknown_model(&self.model, &server.name));
        }
        check(&self.rest, "")?;
        if let Some(options) = &self.stream_options
            && let Some(name) = options.rest.keys().next()
        {
            return Err(ApiError::unsupported(format!("stream_options.{name}")));
        }
        if self.messages.is_empty() {
            return Err(ApiError::invalid("`messages` is empty"));
        }
        let messages = self.messages.into_iter().enumerate();
        let messages: Result<Vec<_>, _> = messages.map(|(i, m)| m.message(i)).collect();

        let mut request = server.model()?.chat(messages?);
        if let Some(count) = self.max_completion_tokens.or(self.max_tokens) {
            if count == 0 {
                return Err(ApiError::invalid("the most tokens cannot be 0"));
            }
            request = request.max_tokens(count);
        }
        if let Some(temperature) = self.temperature {
            request = request.temperature(temperature);
        }
        if let Some(share) = self.top_p {
            request = request.top_p(share);
        }
        if let Some(count) = self.top_k {
            let count = usize::try_from(count.max(0));
            request = request.top_k(count.unwrap_or(0));
        }
        if let Some(penalty) = self.repetition_penalty {
            request = request.repetition_penalty(penalty);
        }
        if let Some(seed) = self.seed {
            request = request.seed(seed as u64);
        }
        match self.stop {
            Some(Stop::One(word)) => request = request.stop([word]),
            Some(Stop::Many(words)) => request = request.stop(words),
            None => {}
        }
        for (name, value) in self.chat_template_kwargs.into_iter().flatten() {
            request = request.template_value(name, value);
        }
        Ok(request)
    }
}

/// What is the same in all parts of an answer
struct Head {
    id: String,
    created: u64,
    model: String,
}

impl Head {
    fn new(server: &Server) -> Self {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        // Each `RandomState` has new random keys.
        let random = RandomState::new().hash_one(());
        Self {
            id: format!("chatcmpl-{random:016x}"),
            created: now.unwrap_or_default().as_secs(),
            model: server.name.clone(),
        }
    }

    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        json!({
            "id": self.id, "object": "chat.completion.chunk", "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}],
        })
    }
}

fn reason(summary: &Summary) -> &'static str {
    match summary.finish {
        Finish::Length => "length",
        _ => "stop",
    }
}

fn usage(summary: &Summary) -> Value {
    json!({
        "prompt_tokens": summary.prompt_tokens, "completion_tokens": summary.tokens,
        "total_tokens": summary.prompt_tokens + summary.tokens,
    })
}

pub async fn complete(
    State(server): State<Arc<Server>>,
    body: Result<Json<Body>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(body) = body.map_err(|error| ApiError::invalid(error.body_text()))?;
    let is_stream = body.stream.unwrap_or(false);
    let options = body.stream_options.as_ref();
    let with_usage = options.and_then(|options| options.include_usage) == Some(true);
    if options.is_some() && !is_stream {
        return Err(ApiError::invalid("`stream_options` needs `stream`"));
    }
    let request = body.request(&server)?;
    let head = Head::new(&server);
    // Long texts take a while to become tokens, and others should not wait for that.
    let events = tokio::task::spawn_blocking(|| request.stream()).await;
    let events = events.map_err(|_| ApiError::unavailable("the request failed"))??;
    if is_stream {
        return Ok(stream(head, events, with_usage));
    }
    whole(head, events).await.map(IntoResponse::into_response)
}

async fn whole(head: Head, mut events: ReplyStream) -> Result<Json<Value>, ApiError> {
    let (mut text, mut reasoning) = (String::new(), None::<String>);
    while let Some(event) = events.recv().await {
        match event? {
            Event::Text(more) => text += &more,
            Event::Reasoning(more) => *reasoning.get_or_insert_default() += &more,
            Event::Done(summary) => {
                let mut message = json!({"role": "assistant", "content": text, "refusal": null});
                if let Some(reasoning) = reasoning {
                    message["reasoning_content"] = reasoning.into();
                }
                return Ok(Json(json!({
                    "id": head.id, "object": "chat.completion", "created": head.created,
                    "model": head.model,
                    "choices": [{
                        "index": 0, "message": message, "logprobs": null,
                        "finish_reason": reason(&summary),
                    }],
                    "usage": usage(&summary),
                })));
            }
            _ => {}
        }
    }
    Err(ApiError::unavailable("the answer ended too early"))
}

/// Sends each piece as soon as it is there. If the client leaves, the stream is dropped,
/// and this cancels the request.
fn stream(head: Head, events: ReplyStream, with_usage: bool) -> Response {
    enum Next {
        Start,
        Events,
        Usage(Summary),
        Done,
        End,
    }
    let send = |value: Value| Ok::<_, Infallible>(Sse::default().data(value.to_string()));
    let parts = futures_util::stream::unfold(
        (head, events, Next::Start),
        move |(head, mut events, next)| async move {
            let (part, next) = match next {
                Next::Start => {
                    let delta = json!({"role": "assistant", "content": ""});
                    (send(head.chunk(delta, None)), Next::Events)
                }
                Next::Events => loop {
                    match events.recv().await {
                        Some(Ok(Event::Text(text))) => {
                            let delta = json!({ "content": text });
                            break (send(head.chunk(delta, None)), Next::Events);
                        }
                        Some(Ok(Event::Reasoning(text))) => {
                            let delta = json!({ "reasoning_content": text });
                            break (send(head.chunk(delta, None)), Next::Events);
                        }
                        Some(Ok(Event::Done(summary))) => {
                            let last = head.chunk(json!({}), Some(reason(&summary)));
                            let next = if with_usage {
                                Next::Usage(summary)
                            } else {
                                Next::Done
                            };
                            break (send(last), next);
                        }
                        Some(Ok(_)) => {}
                        Some(Err(error)) => {
                            break (send(ApiError::from(error).body()), Next::End);
                        }
                        None => return None,
                    }
                },
                Next::Usage(summary) => {
                    let mut last = head.chunk(json!({}), None);
                    last["choices"] = json!([]);
                    last["usage"] = usage(&summary);
                    (send(last), Next::Done)
                }
                Next::Done => (Ok(Sse::default().data("[DONE]")), Next::End),
                Next::End => return None,
            };
            Some((part, (head, events, next)))
        },
    );
    let stream = axum::response::Sse::new(parts).keep_alive(KeepAlive::default());
    stream.into_response()
}
