//! `POST /v1/responses`, the newer form of OpenAI's API. Nothing is stored here, so each
//! request has the whole chat.

use std::{
    collections::{HashMap, VecDeque},
    convert::Infallible,
    mem,
    sync::Arc,
};

use axum::{
    Extension, Json,
    extract::{State, rejection::JsonRejection},
    response::{
        IntoResponse, Response,
        sse::{Event as Sse, KeepAlive},
    },
};
use base64::{Engine, engine::general_purpose::STANDARD};
use llm::{
    Content, Event, Finish, Message, Role, Summary, TextRequest, Tool, ToolCall, ToolChoice,
};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Map, Value, json};

use super::{
    Server,
    access::Caller,
    chat::start,
    common::{Pictures, Sampling, add_text, check, effort, join_instructions, new_id, role},
    error::ApiError,
    slot::{Answer, Running},
};
use crate::{keys::Scope, now};

/// Marks reasoning in `encrypted_content`. It is not secret, but some apps only send this
/// field back.
const REASONING: &str = "ollm:";

/// What `ollm` understands. Everything else ends up in `rest`.
#[derive(Deserialize)]
pub struct Body {
    model: String,
    input: Input,
    instructions: Option<String>,
    stream: Option<bool>,
    stream_options: Option<Map<String, Value>>,
    max_output_tokens: Option<usize>,
    reasoning: Option<Reasoning>,
    include: Option<Vec<String>>,
    tools: Option<Vec<Map<String, Value>>>,
    tool_choice: Option<Choice>,
    parallel_tool_calls: Option<bool>,
    text: Option<TextSettings>,
    metadata: Option<Value>,
    /// As in the other API
    chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(flatten)]
    sampling: Sampling,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    Text(String),
    Items(Vec<Map<String, Value>>),
}

#[derive(Deserialize)]
struct Reasoning {
    effort: Option<String>,
    /// The reasoning is always there as it is, so there is no need for a summary.
    summary: Option<String>,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Deserialize)]
struct TextSettings {
    format: Option<Format>,
    verbosity: Option<String>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Format {
    Text,
    JsonObject,
    JsonSchema { schema: Value },
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Choice {
    Word(String),
    Tool {
        #[serde(rename = "type")]
        kind: String,
        name: Option<String>,
        namespace: Option<String>,
    },
}

#[derive(Deserialize)]
struct IncomingMessage {
    role: String,
    content: Parts,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Parts {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Deserialize)]
struct Part {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
    image_url: Option<String>,
    detail: Option<String>,
}

#[derive(Deserialize)]
struct IncomingReasoning {
    content: Option<Vec<Part>>,
    encrypted_content: Option<String>,
}

#[derive(Deserialize)]
struct IncomingCall {
    call_id: String,
    name: String,
    namespace: Option<String>,
    arguments: String,
}

#[derive(Deserialize)]
struct IncomingOutput {
    call_id: String,
    output: Parts,
}

#[derive(Deserialize)]
struct Function {
    name: String,
    description: Option<String>,
    parameters: Option<Value>,
    strict: Option<bool>,
}

/// Functions that belong together
#[derive(Deserialize)]
struct Group {
    name: String,
    description: Option<String>,
    tools: Vec<Map<String, Value>>,
}

/// The group and the name of the functions whose name for the model has both
type Grouped = HashMap<String, (String, String)>;

fn full_name(group: Option<&str>, name: &str) -> String {
    match group {
        Some(group) => format!("{group}__{name}"),
        None => name.into(),
    }
}

fn read<T: DeserializeOwned>(object: Map<String, Value>, place: &str) -> Result<T, ApiError> {
    serde_json::from_value(Value::Object(object))
        .map_err(|error| ApiError::invalid(format!("{place}: {error}")).at(place))
}

fn kind(object: &Map<String, Value>) -> Option<&str> {
    object.get("type").and_then(Value::as_str)
}

impl Parts {
    fn content(self, place: &str, pictures: &mut Pictures) -> Result<Vec<Content>, ApiError> {
        let mut content = Vec::new();
        let parts = match self {
            Self::Text(text) => {
                add_text(&mut content, "\n", &text);
                return Ok(content);
            }
            Self::Parts(parts) => parts,
        };
        for (number, part) in parts.into_iter().enumerate() {
            let place = format!("{place}[{number}]");
            match (&*part.kind, part.text, part.image_url) {
                ("input_text" | "output_text", Some(text), _) => {
                    add_text(&mut content, "\n", &text);
                }
                ("input_image", _, Some(address)) => {
                    let image = pictures.open(&address, part.detail.as_deref(), &place)?;
                    content.push(Content::Image(image));
                }
                ("input_text" | "output_text", ..) => {
                    return Err(ApiError::invalid(format!("{place}.text is missing")).at(place));
                }
                ("input_image", ..) => {
                    let missing = format!("{place}.image_url is missing");
                    return Err(ApiError::invalid(missing).at(place));
                }
                _ => return Err(ApiError::unsupported(format!("{place}.type"))),
            }
        }
        Ok(content)
    }
}

/// Turns the items into messages. Reasoning, text and calls of the model are items of their own
/// here, but together they are one message for a chat template.
#[derive(Default)]
struct Chat {
    messages: Vec<Message>,
    pictures: Pictures,
}

impl Chat {
    /// The last message if it is from this role, or else a new one.
    fn last(&mut self, role: Role) -> &mut Message {
        if self.messages.last().is_none_or(|last| last.role != role) {
            self.messages.push(Message::new(role, ""));
        }
        let end = self.messages.len() - 1;
        &mut self.messages[end]
    }

    fn add(&mut self, item: Map<String, Value>, index: usize) -> Result<(), ApiError> {
        let place = format!("input[{index}]");
        match kind(&item) {
            Some("message") => self.add_message(read(item, &place)?, &place),
            None if item.contains_key("role") => self.add_message(read(item, &place)?, &place),
            Some("reasoning") => {
                let item: IncomingReasoning = read(item, &place)?;
                let parts = item.content.into_iter().flatten();
                let mut text: String = parts.filter_map(|part| part.text).collect();
                if text.is_empty() {
                    let kept = item.encrypted_content.as_deref();
                    let kept = kept.and_then(|kept| kept.strip_prefix(REASONING));
                    let kept = kept.and_then(|kept| STANDARD.decode(kept).ok());
                    text = kept
                        .and_then(|kept| String::from_utf8(kept).ok())
                        .unwrap_or_default();
                }
                if !text.is_empty() {
                    let message = self.last(Role::Assistant);
                    message.reasoning.get_or_insert_default().push_str(&text);
                }
                Ok(())
            }
            Some("function_call") => {
                let call: IncomingCall = read(item, &place)?;
                let name = full_name(call.namespace.as_deref(), &call.name);
                let call = ToolCall::new(call.call_id, name, call.arguments);
                self.last(Role::Assistant).tool_calls.push(call);
                Ok(())
            }
            Some("function_call_output") => {
                let item: IncomingOutput = read(item, &place)?;
                let mut message = Message::tool(item.call_id, "");
                let place = format!("{place}.output");
                message.content = item.output.content(&place, &mut self.pictures)?;
                self.messages.push(message);
                Ok(())
            }
            _ => Err(ApiError::unsupported(format!("{place}.type"))),
        }
    }

    fn add_message(&mut self, message: IncomingMessage, place: &str) -> Result<(), ApiError> {
        let role = role(&message.role, &format!("{place}."))?;
        if role == Role::Tool {
            return Err(ApiError::unsupported(format!("{place}.role")));
        }
        let place = format!("{place}.content");
        let content = message.content.content(&place, &mut self.pictures)?;
        let last = self.last(role);
        for part in content {
            match part {
                Content::Text(text) => add_text(&mut last.content, "\n\n", &text),
                other => last.content.push(other),
            }
        }
        Ok(())
    }
}

/// Reads the functions, also those in groups.
fn tools(all: Vec<Map<String, Value>>) -> Result<(Vec<Tool>, Grouped), ApiError> {
    let (mut tools, mut grouped) = (Vec::new(), Grouped::new());
    for (index, tool) in all.into_iter().enumerate() {
        let place = format!("tools[{index}]");
        match kind(&tool) {
            Some("function") => tools.push(function(read(tool, &place)?, None)),
            Some("namespace") => {
                let group: Group = read(tool, &place)?;
                for (index, tool) in group.tools.into_iter().enumerate() {
                    let place = format!("{place}.tools[{index}]");
                    if kind(&tool) != Some("function") {
                        return Err(ApiError::unsupported(format!("{place}.type")));
                    }
                    let tool: Function = read(tool, &place)?;
                    let names = (group.name.clone(), tool.name.clone());
                    let about = group.description.as_deref();
                    let tool = function(tool, Some((&group.name, about)));
                    grouped.insert(tool.name.clone(), names);
                    tools.push(tool);
                }
            }
            Some("web_search" | "web_search_preview") => {
                let message = "ollm cannot search the web. In Codex, `web_search = \"disabled\"` \
                               in config.toml turns this off";
                return Err(ApiError::unsupported(format!("{place}.type")).because(message));
            }
            _ => return Err(ApiError::unsupported(format!("{place}.type"))),
        }
    }
    Ok((tools, grouped))
}

/// `group` is the name and the description of the group.
fn function(function: Function, group: Option<(&str, Option<&str>)>) -> Tool {
    let mut tool = Tool::new(full_name(group.map(|(name, _)| name), &function.name));
    let about = group.and_then(|(_, about)| about).map(str::to_owned);
    let texts: Vec<_> = about.into_iter().chain(function.description).collect();
    if !texts.is_empty() {
        tool = tool.description(texts.join("\n"));
    }
    if let Some(schema) = function.parameters.filter(|schema| !schema.is_null()) {
        tool = tool.parameters(schema);
    }
    tool.strict(function.strict == Some(true))
}

impl Body {
    /// Checks everything and makes the request.
    fn request(self, running: &Running) -> Result<(TextRequest, Grouped), ApiError> {
        if self
            .rest
            .get("previous_response_id")
            .is_some_and(|id| !id.is_null())
        {
            let message = "ollm does not store responses. Send the whole chat as `input`";
            return Err(ApiError::unsupported("previous_response_id").because(message));
        }
        check(&self.rest, "")?;
        let options = self.stream_options.into_iter().flatten();
        let mut options = options.filter(|(name, value)| {
            // It would only make the events longer.
            !(value.is_null() || name == "include_obfuscation" && *value == false)
        });
        if let Some((name, _)) = options.next() {
            return Err(ApiError::unsupported(format!("stream_options.{name}")));
        }
        let mut include = self.include.iter().flatten();
        if include.any(|name| name != "reasoning.encrypted_content") {
            return Err(ApiError::unsupported("include"));
        }

        let mut chat = Chat::default();
        match self.input {
            Input::Text(text) => chat.messages.push(Message::user(text)),
            Input::Items(items) => {
                for (index, item) in items.into_iter().enumerate() {
                    chat.add(item, index)?;
                }
            }
        }
        if chat.messages.is_empty() {
            return Err(ApiError::invalid("`input` is empty").at("input"));
        }
        let first = self.instructions.filter(|text| !text.is_empty());
        let messages = first.map(Message::system).into_iter().chain(chat.messages);
        let messages = join_instructions(messages.collect());

        let mut request = self.sampling.apply(running.model.chat(messages));
        if let Some(count) = self.max_output_tokens {
            if count == 0 {
                return Err(
                    ApiError::invalid("the most tokens cannot be 0").at("max_output_tokens")
                );
            }
            request = request.max_tokens(count);
        }
        if let Some(reasoning) = self.reasoning {
            check(&reasoning.rest, "reasoning.")?;
            if !matches!(reasoning.summary.as_deref(), None | Some("auto" | "none")) {
                return Err(ApiError::unsupported("reasoning.summary"));
            }
            if let Some(name) = reasoning.effort {
                request = request.reasoning_effort(effort(&name, "reasoning.effort")?);
            }
        }
        let (tools, grouped) = tools(self.tools.unwrap_or_default())?;
        request = request.tools(tools);
        if let Some(choice) = self.tool_choice {
            request = request.tool_choice(match choice {
                Choice::Word(word) if word == "auto" => ToolChoice::Auto,
                Choice::Word(word) if word == "none" => ToolChoice::None,
                Choice::Word(word) if word == "required" => ToolChoice::Required,
                Choice::Tool {
                    kind,
                    name: Some(name),
                    namespace,
                } if kind == "function" => ToolChoice::Tool(full_name(namespace.as_deref(), &name)),
                _ => return Err(ApiError::unsupported("tool_choice")),
            });
        }
        if let Some(is_allowed) = self.parallel_tool_calls {
            request = request.parallel_tool_calls(is_allowed);
        }
        if let Some(text) = self.text {
            if !matches!(text.verbosity.as_deref(), None | Some("medium")) {
                return Err(ApiError::unsupported("text.verbosity"));
            }
            match text.format {
                Some(Format::JsonSchema { schema }) => request = request.json_schema(schema),
                Some(Format::JsonObject) => {
                    request = request.json_schema(json!({"type": "object"}));
                }
                Some(Format::Text) | None => {}
            }
        }
        for (name, value) in self.chat_template_kwargs.into_iter().flatten() {
            request = request.template_value(name, value);
        }
        Ok((request, grouped))
    }
}

/// An item that is being written
struct Open {
    is_reasoning: bool,
    id: String,
    text: String,
}

/// Turns what the model writes into items, and into the events about them.
struct Writer {
    /// The response, without what is only known at the end
    response: Value,
    grouped: Grouped,
    /// Whether the app wants reasoning in `encrypted_content`, too
    keeps_reasoning: bool,
    items: Vec<Value>,
    open: Option<Open>,
    /// Those that wait to be sent
    events: VecDeque<Value>,
    count: u64,
}

impl Writer {
    /// Repeats the settings, as OpenAI does.
    fn new(running: &Running, body: &Body, sent: &Map<String, Value>) -> Self {
        let or = |name: &str, other: Value| match sent.get(name) {
            Some(value) if !value.is_null() => value.clone(),
            _ => other,
        };
        let null = Value::Null;
        let response = json!({
            "id": new_id("resp_"), "object": "response", "created_at": now(),
            "status": "in_progress", "background": false, "completed_at": null, "error": null,
            "incomplete_details": null, "instructions": body.instructions,
            "max_output_tokens": body.max_output_tokens,
            "metadata": body.metadata.clone().unwrap_or_else(|| json!({})),
            "model": running.name, "output": [],
            "parallel_tool_calls": body.parallel_tool_calls.unwrap_or(true),
            "previous_response_id": null,
            "reasoning": or("reasoning", json!({"effort": null, "summary": null})),
            "store": false, "temperature": or("temperature", null.clone()),
            "text": or("text", json!({"format": {"type": "text"}})),
            "tool_choice": or("tool_choice", "auto".into()), "tools": or("tools", json!([])),
            "top_p": or("top_p", null), "truncation": "disabled", "usage": null,
        });
        let mut wanted = body.include.iter().flatten();
        Self {
            response,
            grouped: Grouped::new(),
            keeps_reasoning: wanted.any(|name| name == "reasoning.encrypted_content"),
            items: Vec::new(),
            open: None,
            events: VecDeque::new(),
            count: 0,
        }
    }

    fn send(&mut self, kind: &str, mut event: Value) {
        event["type"] = kind.into();
        event["sequence_number"] = self.count.into();
        self.count += 1;
        self.events.push_back(event);
    }

    fn send_response(&mut self, kind: &str) {
        let response = self.response.clone();
        self.send(kind, json!({ "response": response }));
    }

    /// Sends an event about the only part of the item that is open.
    fn send_part(&mut self, kind: &str, id: &str, mut event: Value) {
        event["item_id"] = id.into();
        event["output_index"] = self.items.len().into();
        event["content_index"] = 0.into();
        self.send(kind, event);
    }

    fn part(is_reasoning: bool, text: &str) -> Value {
        if is_reasoning {
            return json!({"type": "reasoning_text", "text": text});
        }
        json!({"type": "output_text", "text": text, "annotations": [], "logprobs": []})
    }

    fn item(&self, open: &Open, status: &str) -> Value {
        let parts = match &*open.text {
            "" => json!([]),
            text => json!([Self::part(open.is_reasoning, text)]),
        };
        if !open.is_reasoning {
            return json!({
                "id": open.id, "type": "message", "status": status, "role": "assistant",
                "content": parts,
            });
        }
        let kept = self.keeps_reasoning && !open.text.is_empty();
        let kept = kept.then(|| format!("{REASONING}{}", STANDARD.encode(&open.text)));
        json!({
            "id": open.id, "type": "reasoning", "status": status, "summary": [],
            "content": parts, "encrypted_content": kept,
        })
    }

    fn add(&mut self, event: Event) {
        match event {
            Event::Text(text) => self.write(false, &text),
            Event::Reasoning(text) => self.write(true, &text),
            Event::ToolCall(call) => self.call(call),
            Event::Done(summary) => self.finish(&summary),
            _ => {}
        }
    }

    fn write(&mut self, is_reasoning: bool, text: &str) {
        if self
            .open
            .as_ref()
            .is_some_and(|open| open.is_reasoning != is_reasoning)
        {
            self.close("completed");
        }
        let mut open = self.open.take().unwrap_or_else(|| {
            let open = Open {
                is_reasoning,
                id: new_id(if is_reasoning { "rs_" } else { "msg_" }),
                text: String::new(),
            };
            let item = self.item(&open, "in_progress");
            let index = self.items.len();
            let event = json!({"output_index": index, "item": item});
            self.send("response.output_item.added", event);
            let part = json!({"part": Self::part(is_reasoning, "")});
            self.send_part("response.content_part.added", &open.id, part);
            open
        });
        open.text += text;
        let id = open.id.clone();
        self.open = Some(open);
        if is_reasoning {
            self.send_part(
                "response.reasoning_text.delta",
                &id,
                json!({ "delta": text }),
            );
        } else {
            let event = json!({"delta": text, "logprobs": []});
            self.send_part("response.output_text.delta", &id, event);
        }
    }

    fn close(&mut self, status: &str) {
        let Some(open) = self.open.take() else {
            return;
        };
        let (id, text) = (&*open.id, &*open.text);
        if open.is_reasoning {
            self.send_part("response.reasoning_text.done", id, json!({ "text": text }));
        } else {
            let event = json!({"text": text, "logprobs": []});
            self.send_part("response.output_text.done", id, event);
        }
        let part = json!({"part": Self::part(open.is_reasoning, text)});
        self.send_part("response.content_part.done", id, part);
        let item = self.item(&open, status);
        self.done(item);
    }

    /// The item is complete.
    fn done(&mut self, item: Value) {
        let index = self.items.len();
        let event = json!({"output_index": index, "item": item});
        self.send("response.output_item.done", event);
        self.items.push(item);
    }

    fn call(&mut self, call: ToolCall) {
        self.close("completed");
        let (id, index) = (new_id("fc_"), self.items.len());
        let mut item = json!({
            "id": id, "type": "function_call", "status": "in_progress", "call_id": call.id,
            "name": call.name, "arguments": "",
        });
        if let Some((group, name)) = self.grouped.get(&call.name) {
            item["namespace"] = (&**group).into();
            item["name"] = (&**name).into();
        }
        let event = json!({"output_index": index, "item": item});
        self.send("response.output_item.added", event);
        let arguments = call.arguments;
        let event = json!({"item_id": id, "output_index": index, "delta": arguments});
        self.send("response.function_call_arguments.delta", event);
        let event = json!({
            "item_id": id, "output_index": index, "name": item["name"], "arguments": arguments,
        });
        self.send("response.function_call_arguments.done", event);
        item["arguments"] = arguments.into();
        item["status"] = "completed".into();
        self.done(item);
    }

    fn finish(&mut self, summary: &Summary) {
        let is_cut = summary.finish == Finish::Length;
        let status = if is_cut { "incomplete" } else { "completed" };
        self.close(status);
        if is_cut {
            self.response["incomplete_details"] = json!({"reason": "max_output_tokens"});
        }
        self.response["status"] = status.into();
        self.response["completed_at"] = if is_cut { Value::Null } else { now().into() };
        self.response["output"] = mem::take(&mut self.items).into();
        self.response["usage"] = json!({
            "input_tokens": summary.prompt_tokens,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": summary.tokens,
            "output_tokens_details": {"reasoning_tokens": summary.reasoning_tokens},
            "total_tokens": summary.prompt_tokens + summary.tokens,
        });
        self.send_response(&format!("response.{status}"));
    }

    fn fail(&mut self, error: ApiError) {
        self.close("incomplete");
        self.response["status"] = "failed".into();
        self.response["output"] = mem::take(&mut self.items).into();
        let message = error.body()["error"]["message"].take();
        self.response["error"] = json!({"code": "server_error", "message": message});
        self.send_response("response.failed");
    }
}

pub async fn create(
    State(server): State<Arc<Server>>,
    Extension(caller): Extension<Caller>,
    body: Result<Json<Map<String, Value>>, JsonRejection>,
) -> Result<Response, ApiError> {
    caller.need(Scope::ModelsUse)?;
    let Json(sent) = body.map_err(|error| ApiError::invalid(error.body_text()))?;
    let settings = [
        "reasoning",
        "temperature",
        "text",
        "tool_choice",
        "tools",
        "top_p",
    ];
    let kept = settings
        .iter()
        .filter_map(|&name| Some((name.into(), sent.get(name)?.clone())));
    let kept: Map<_, _> = kept.collect();
    let body: Body = serde_json::from_value(Value::Object(sent))
        .map_err(|error| ApiError::invalid(error.to_string()))?;
    let is_stream = body.stream.unwrap_or(false);
    let lease = server.slot.take(&body.model).await?;
    let mut writer = Writer::new(&lease, &body, &kept);
    let (mut events, grouped) = start(lease, move |running| body.request(running)).await?;
    writer.grouped = grouped;
    if is_stream {
        return Ok(stream(writer, events));
    }
    while let Some(event) = events.recv().await {
        let event = event?;
        let is_last = matches!(event, Event::Done(_));
        writer.add(event);
        writer.events.clear();
        if is_last {
            return Ok(Json(writer.response).into_response());
        }
    }
    Err(ApiError::unavailable("the answer ended too early"))
}

/// Sends each event as soon as it is there. If the client leaves, the stream is dropped, and
/// this cancels the request.
fn stream(mut writer: Writer, events: Answer) -> Response {
    writer.send_response("response.created");
    writer.send_response("response.in_progress");
    let parts = futures_util::stream::unfold(
        (writer, Some(events)),
        |(mut writer, mut events)| async move {
            loop {
                if let Some(event) = writer.events.pop_front() {
                    let kind = event["type"].as_str().unwrap_or_default();
                    let sent = Sse::default().event(kind).data(event.to_string());
                    return Some((Ok::<_, Infallible>(sent), (writer, events)));
                }
                match events.as_mut()?.recv().await {
                    Some(Ok(event)) => writer.add(event),
                    Some(Err(error)) => {
                        writer.fail(error.into());
                        events = None;
                    }
                    None => return None,
                }
            }
        },
    );
    let stream = axum::response::Sse::new(parts).keep_alive(KeepAlive::default());
    stream.into_response()
}
