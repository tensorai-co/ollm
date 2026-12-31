//! What both forms of requests share.

use std::{
    hash::{BuildHasher, RandomState},
    time::{SystemTime, UNIX_EPOCH},
};

use base64::{Engine, engine::general_purpose::STANDARD};
use llm::{Content, Image, Message, ReasoningEffort, Role, TextRequest};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::error::ApiError;

/// The most pixels of all pictures in a request. Small files can unpack into gigabytes.
const MOST_PIXELS: usize = 200_000_000;

/// How to choose the next token
#[derive(Deserialize)]
pub struct Sampling {
    temperature: Option<f32>,
    top_p: Option<f32>,
    /// Not from OpenAI, but the same in vLLM and llama.cpp. -1 means all, too.
    top_k: Option<i64>,
    /// The same in vLLM
    repetition_penalty: Option<f32>,
    seed: Option<i64>,
}

impl Sampling {
    pub fn apply(self, mut request: TextRequest) -> TextRequest {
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
        request
    }
}

/// Whether a setting that `ollm` does not have changes nothing with this value.
fn is_harmless(name: &str, value: &Value) -> bool {
    match name {
        _ if value.is_null() => true,
        // Only notes for the server
        "user" | "metadata" | "safety_identifier" | "prompt_cache_key" | "client_metadata" => true,
        "n" => value == 1,
        "frequency_penalty" | "presence_penalty" | "top_logprobs" | "min_p" => {
            value.as_f64() == Some(0.0)
        }
        "logprobs" | "store" | "background" => value == false,
        "logit_bias" => value.as_object().is_some_and(Map::is_empty),
        "modalities" => *value == json!(["text"]),
        "service_tier" => value == "auto" || value == "default",
        "truncation" => value == "disabled",
        _ => false,
    }
}

/// Fails if there is a setting that would change something.
pub fn check(rest: &Map<String, Value>, place: &str) -> Result<(), ApiError> {
    match rest.iter().find(|(name, value)| !is_harmless(name, value)) {
        Some((name, _)) => Err(ApiError::unsupported(format!("{place}{name}"))),
        None => Ok(()),
    }
}

/// The names of OpenAI
pub fn effort(name: &str, param: &str) -> Result<ReasoningEffort, ApiError> {
    Ok(match name {
        "none" => ReasoningEffort::None,
        "minimal" => ReasoningEffort::Minimal,
        "low" => ReasoningEffort::Low,
        "medium" => ReasoningEffort::Medium,
        "high" => ReasoningEffort::High,
        "xhigh" => ReasoningEffort::XHigh,
        _ => return Err(ApiError::unsupported(param)),
    })
}

pub fn role(name: &str, place: &str) -> Result<Role, ApiError> {
    Ok(match name {
        "system" | "developer" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        _ => return Err(ApiError::unsupported(format!("{place}role"))),
    })
}

/// Opens the pictures of a request.
#[derive(Default)]
pub struct Pictures {
    pixels: usize,
}

impl Pictures {
    /// Opens a picture from a `data:` address. Others are not fetched, because a stranger could
    /// use that to reach the network of the server.
    pub fn open(
        &mut self,
        address: &str,
        detail: Option<&str>,
        place: &str,
    ) -> Result<Image, ApiError> {
        let wrong = |message: String| Err(ApiError::invalid(message).at(place));
        // Small copies are not made.
        if !matches!(detail, None | Some("auto" | "high" | "original")) {
            return Err(ApiError::unsupported(format!("{place}.detail")));
        }
        let Some((kind, data)) = address
            .strip_prefix("data:")
            .and_then(|rest| rest.split_once(";base64,"))
        else {
            return wrong(
                "ollm does not fetch pictures from an address. Send the picture itself, \
                 as `data:image/png;base64,...`"
                    .into(),
            );
        };
        if !kind.starts_with("image/") {
            return wrong(format!("`{kind}` is not a picture"));
        }
        let Ok(bytes) = STANDARD.decode(data) else {
            return wrong("the picture is not valid base64".into());
        };
        let image = match Image::from_bytes(&bytes) {
            Ok(image) => image,
            Err(error) => return wrong(crate::describe(&error)),
        };
        self.pixels += image.width() * image.height();
        if self.pixels > MOST_PIXELS {
            let most = MOST_PIXELS / 1_000_000;
            return wrong(format!(
                "all pictures together have more than {most} million pixels"
            ));
        }
        Ok(image)
    }
}

/// Adds text. If the last part is text, too, the gap comes between them.
pub fn add_text(content: &mut Vec<Content>, gap: &str, text: &str) {
    match content.last_mut() {
        _ if text.is_empty() => {}
        Some(Content::Text(before)) => {
            before.push_str(gap);
            before.push_str(text);
        }
        _ => content.push(Content::Text(text.into())),
    }
}

/// Makes one message out of the instructions at the start. Many chat templates accept only one.
pub fn join_instructions(messages: Vec<Message>) -> Vec<Message> {
    let mut joined: Vec<Message> = Vec::with_capacity(messages.len());
    for message in messages {
        match &mut joined[..] {
            [first] if first.role == Role::System && message.role == Role::System => {
                let text = first.text() + "\n\n" + &message.text();
                *first = Message::system(text);
            }
            _ => joined.push(message),
        }
    }
    joined
}

/// A new name for something, such as `resp_` with 16 digits
pub fn new_id(start: &str) -> String {
    // Each `RandomState` has new random keys.
    let random = RandomState::new().hash_one(());
    format!("{start}{random:016x}")
}

/// Seconds since 1970
pub fn now() -> u64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    now.unwrap_or_default().as_secs()
}
