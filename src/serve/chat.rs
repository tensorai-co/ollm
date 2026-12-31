//! `POST /v1/chat/completions`

use std::{convert::Infallible, sync::Arc};

use axum::{
    Extension, Json,
    extract::{State, rejection::JsonRejection},
    response::{
        IntoResponse, Response,
        sse::{Event as Sse, KeepAlive},
    },
};
use llm::{Event, Finish, Message, Role, Summary, TextRequest, Tool, ToolCall, ToolChoice};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{
    Server,
    access::Caller,
    common::{Pictures, Sampling, add_text, check, effort, join_instructions, new_id, role},
    error::ApiError,
    slot::{Answer, Lease, Running},
};
use crate::{keys::Scope, now};

/// What `ollm` understands. Everything else ends up in `rest`.
#[derive(Deserialize)]
pub struct Body {
    model: String,
    messages: Vec<Incoming>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    stop: Option<Stop>,
    reasoning_effort: Option<String>,
    tools: Option<Vec<IncomingTool>>,
    tool_choice: Option<Choice>,
    parallel_tool_calls: Option<bool>,
    response_format: Option<ResponseFormat>,
    /// Values for the chat template, as in vLLM and llama.cpp
    chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(flatten)]
    sampling: Sampling,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

/// The schema is always kept to, so `strict` makes no difference.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { json_schema: NamedSchema },
}

#[derive(Deserialize)]
struct NamedSchema {
    schema: Value,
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
    tool_calls: Option<Vec<IncomingCall>>,
    /// For the result of a call
    tool_call_id: Option<String>,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Deserialize)]
struct Part {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
    image_url: Option<ImageAddress>,
}

#[derive(Deserialize)]
struct ImageAddress {
    url: String,
    detail: Option<String>,
}

/// A function that the app has
#[derive(Deserialize)]
struct IncomingTool {
    #[serde(rename = "type")]
    kind: String,
    function: Option<Function>,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Deserialize)]
struct Function {
    name: String,
    description: Option<String>,
    parameters: Option<Value>,
    strict: Option<bool>,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

/// A call from an earlier answer
#[derive(Deserialize)]
struct IncomingCall {
    id: String,
    function: CalledFunction,
}

#[derive(Deserialize)]
struct CalledFunction {
    name: String,
    /// JSON as text
    arguments: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Choice {
    Word(String),
    Tool { function: NamedFunction },
}

#[derive(Deserialize)]
struct NamedFunction {
    name: String,
}

impl Incoming {
    fn message(self, index: usize, pictures: &mut Pictures) -> Result<Message, ApiError> {
        let place = format!("messages[{index}].");
        // The name of a function is known from its call.
        let is_name = |name: &str| self.role == "tool" && name == "name";
        let rest = self.rest.into_iter().filter(|(name, _)| !is_name(name));
        check(&rest.collect(), &place)?;
        let role = role(&self.role, &place)?;
        let mut message = Message::new(role, "");
        match self.content {
            Some(Content::Text(text)) => add_text(&mut message.content, "\n", &text),
            Some(Content::Parts(parts)) => {
                for (number, part) in parts.into_iter().enumerate() {
                    let place = format!("{place}content[{number}]");
                    match (&*part.kind, part.text, part.image_url) {
                        ("text", Some(text), _) => add_text(&mut message.content, "\n", &text),
                        ("image_url", _, Some(ImageAddress { url, detail })) => {
                            let image = pictures.open(&url, detail.as_deref(), &place)?;
                            message.content.push(llm::Content::Image(image));
                        }
                        ("text" | "image_url", ..) => {
                            let missing = format!("{place}.{} is missing", part.kind);
                            return Err(ApiError::invalid(missing).at(place));
                        }
                        _ => return Err(ApiError::unsupported(format!("{place}.type"))),
                    }
                }
            }
            None if role == Role::Assistant => {}
            None => return Err(ApiError::invalid(format!("{place}content is missing"))),
        }
        message.reasoning = self.reasoning_content.filter(|_| role == Role::Assistant);
        let calls = self.tool_calls.unwrap_or_default();
        if role != Role::Assistant && !calls.is_empty() {
            return Err(ApiError::unsupported(format!("{place}tool_calls")));
        }
        let calls = calls
            .into_iter()
            .map(|call| ToolCall::new(call.id, call.function.name, call.function.arguments));
        message.tool_calls = calls.collect();
        if role == Role::Tool && self.tool_call_id.is_none() {
            return Err(ApiError::invalid(format!("{place}tool_call_id is missing")));
        }
        message.tool_call_id = self.tool_call_id.filter(|_| role == Role::Tool);
        Ok(message)
    }
}

impl IncomingTool {
    fn tool(self, index: usize) -> Result<Tool, ApiError> {
        let place = format!("tools[{index}].");
        if self.kind != "function" {
            return Err(ApiError::unsupported(format!("{place}type")));
        }
        check(&self.rest, &place)?;
        let missing = || ApiError::invalid(format!("{place}function is missing"));
        let function = self.function.ok_or_else(missing)?;
        check(&function.rest, &format!("{place}function."))?;
        let mut tool = Tool::new(function.name);
        if let Some(text) = function.description {
            tool = tool.description(text);
        }
        if let Some(schema) = function.parameters.filter(|schema| !schema.is_null()) {
            tool = tool.parameters(schema);
        }
        Ok(tool.strict(function.strict == Some(true)))
    }
}

impl Body {
    /// Checks everything and makes the request.
    fn request(self, running: &Running) -> Result<TextRequest, ApiError> {
        check(&self.rest, "")?;
        if let Some(options) = &self.stream_options
            && let Some(name) = options.rest.keys().next()
        {
            return Err(ApiError::unsupported(format!("stream_options.{name}")));
        }
        if self.messages.is_empty() {
            return Err(ApiError::invalid("`messages` is empty"));
        }
        let mut pictures = Pictures::default();
        let messages = self.messages.into_iter().enumerate();
        let messages = messages.map(|(i, message)| message.message(i, &mut pictures));
        let messages: Vec<_> = messages.collect::<Result<_, _>>()?;

        let mut request = self
            .sampling
            .apply(running.model.chat(join_instructions(messages)));
        if let Some(count) = self.max_completion_tokens.or(self.max_tokens) {
            if count == 0 {
                return Err(ApiError::invalid("the most tokens cannot be 0"));
            }
            request = request.max_tokens(count);
        }
        match self.stop {
            Some(Stop::One(word)) => request = request.stop([word]),
            Some(Stop::Many(words)) => request = request.stop(words),
            None => {}
        }
        if let Some(name) = self.reasoning_effort {
            request = request.reasoning_effort(effort(&name, "reasoning_effort")?);
        }
        let tools = self.tools.into_iter().flatten().enumerate();
        let tools: Result<Vec<_>, _> = tools.map(|(i, tool)| tool.tool(i)).collect();
        request = request.tools(tools?);
        if let Some(choice) = self.tool_choice {
            request = request.tool_choice(match choice {
                Choice::Word(word) if word == "auto" => ToolChoice::Auto,
                Choice::Word(word) if word == "none" => ToolChoice::None,
                Choice::Word(word) if word == "required" => ToolChoice::Required,
                Choice::Word(_) => return Err(ApiError::unsupported("tool_choice")),
                Choice::Tool { function } => ToolChoice::Tool(function.name),
            });
        }
        if let Some(is_allowed) = self.parallel_tool_calls {
            request = request.parallel_tool_calls(is_allowed);
        }
        match self.response_format {
            Some(ResponseFormat::JsonSchema { json_schema }) => {
                request = request.json_schema(json_schema.schema);
            }
            Some(ResponseFormat::JsonObject) => {
                request = request.json_schema(json!({"type": "object"}));
            }
            Some(ResponseFormat::Text) | None => {}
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
    fn new(running: &Running) -> Self {
        Self {
            id: new_id("chatcmpl-"),
            created: now(),
            model: running.name.clone(),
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

fn reason(summary: &Summary, has_calls: bool) -> &'static str {
    match summary.finish {
        Finish::Length => "length",
        _ if has_calls => "tool_calls",
        _ => "stop",
    }
}

/// A call as in OpenAI's API
fn call(call: ToolCall) -> Value {
    json!({
        "id": call.id, "type": "function",
        "function": {"name": call.name, "arguments": call.arguments},
    })
}

fn usage(summary: &Summary) -> Value {
    json!({
        "prompt_tokens": summary.prompt_tokens, "completion_tokens": summary.tokens,
        "total_tokens": summary.prompt_tokens + summary.tokens,
        "completion_tokens_details": {"reasoning_tokens": summary.reasoning_tokens},
    })
}

pub async fn complete(
    State(server): State<Arc<Server>>,
    Extension(caller): Extension<Caller>,
    body: Result<Json<Body>, JsonRejection>,
) -> Result<Response, ApiError> {
    caller.need(Scope::ModelsUse)?;
    let Json(body) = body.map_err(|error| ApiError::invalid(error.body_text()))?;
    let is_stream = body.stream.unwrap_or(false);
    let options = body.stream_options.as_ref();
    let with_usage = options.and_then(|options| options.include_usage) == Some(true);
    if options.is_some() && !is_stream {
        return Err(ApiError::invalid("`stream_options` needs `stream`"));
    }
    let lease = server.slot.take(&body.model).await?;
    let head = Head::new(&lease);
    let (events, ()) = start(lease, move |running| Ok((body.request(running)?, ()))).await?;
    if is_stream {
        return Ok(stream(head, events, with_usage));
    }
    whole(head, events).await.map(IntoResponse::into_response)
}

/// Pictures, and long texts, take a while to become tokens. Others should not wait for that.
pub async fn start<T: Send + 'static>(
    lease: Lease,
    request: impl FnOnce(&Running) -> Result<(TextRequest, T), ApiError> + Send + 'static,
) -> Result<(Answer, T), ApiError> {
    let start = move || {
        let (request, other) = request(&lease)?;
        Ok((Answer::new(request.stream()?, lease), other))
    };
    let events = tokio::task::spawn_blocking(start).await;
    events.map_err(|_| ApiError::broken())?
}

async fn whole(head: Head, mut events: Answer) -> Result<Json<Value>, ApiError> {
    let (mut text, mut reasoning) = (String::new(), None::<String>);
    let mut calls = Vec::new();
    while let Some(event) = events.recv().await {
        match event? {
            Event::Text(more) => text += &more,
            Event::Reasoning(more) => *reasoning.get_or_insert_default() += &more,
            Event::ToolCall(found) => calls.push(call(found)),
            Event::Done(summary) => {
                let has_calls = !calls.is_empty();
                let mut message = json!({"role": "assistant", "content": text, "refusal": null});
                if has_calls {
                    if text.is_empty() {
                        message["content"] = Value::Null;
                    }
                    message["tool_calls"] = calls.into();
                }
                if let Some(reasoning) = reasoning {
                    message["reasoning_content"] = reasoning.into();
                }
                return Ok(Json(json!({
                    "id": head.id, "object": "chat.completion", "created": head.created,
                    "model": head.model,
                    "choices": [{
                        "index": 0, "message": message, "logprobs": null,
                        "finish_reason": reason(&summary, has_calls),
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
fn stream(head: Head, events: Answer, with_usage: bool) -> Response {
    enum Next {
        Start,
        /// How many calls there were
        Events(usize),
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
                    (send(head.chunk(delta, None)), Next::Events(0))
                }
                Next::Events(count) => loop {
                    match events.recv().await {
                        Some(Ok(Event::Text(text))) => {
                            let delta = json!({ "content": text });
                            break (send(head.chunk(delta, None)), Next::Events(count));
                        }
                        Some(Ok(Event::Reasoning(text))) => {
                            let delta = json!({ "reasoning_content": text });
                            break (send(head.chunk(delta, None)), Next::Events(count));
                        }
                        Some(Ok(Event::ToolCall(found))) => {
                            let mut found = call(found);
                            found["index"] = count.into();
                            let delta = json!({ "tool_calls": [found] });
                            break (send(head.chunk(delta, None)), Next::Events(count + 1));
                        }
                        Some(Ok(Event::Done(summary))) => {
                            let reason = reason(&summary, count > 0);
                            let last = head.chunk(json!({}), Some(reason));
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
