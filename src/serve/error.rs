//! Errors in the form that OpenAI's libraries expect

use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use llm::{Capability, Error, Feature, Modality};
use serde_json::{Value, json};

#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    kind: &'static str,
    code: Option<&'static str>,
    /// The setting that is wrong
    param: Option<String>,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            kind,
            code: None,
            param: None,
            message: message.into(),
        }
    }

    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }

    pub fn unsupported(param: impl Into<String>) -> Self {
        let param = param.into();
        Self {
            code: Some("unsupported_parameter"),
            message: format!("ollm does not support `{param}`, or not with this value"),
            param: Some(param),
            ..Self::invalid("")
        }
    }

    /// The model that runs cannot do it, but others may.
    fn not_this_model(model: &str, feature: Feature) -> Self {
        let mut message = format!("{model} cannot {feature}");
        let (param, word) = match feature {
            Feature::Capability(Capability::Tools) => ("tools", Some("tools")),
            Feature::Capability(Capability::Reasoning) => ("reasoning_effort", Some("reasoning")),
            Feature::Capability(_) => ("response_format", None),
            Feature::Input(Modality::Image) => ("messages", Some("image")),
            Feature::NoReasoning => ("reasoning_effort", None),
            _ => ("messages", None),
        };
        if let Some(word) = word {
            message += &format!(". Models that can: `ollm list --capability {word}`");
        }
        Self {
            code: Some("unsupported_parameter"),
            param: Some(param.into()),
            ..Self::invalid(message)
        }
    }

    /// Says more about the reason.
    pub fn because(mut self, message: impl Into<String>) -> Self {
        self.message = message.into();
        self
    }

    /// Names the setting that is wrong.
    pub fn at(mut self, param: impl Into<String>) -> Self {
        self.param = Some(param.into());
        self
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, "invalid_request_error", message)
    }

    pub fn wrong_method() -> Self {
        let status = StatusCode::METHOD_NOT_ALLOWED;
        Self::new(
            status,
            "invalid_request_error",
            "wrong method for this address",
        )
    }

    pub fn unknown_model(name: &str, known: &str) -> Self {
        Self {
            code: Some("model_not_found"),
            param: Some("model".into()),
            ..Self::not_found(format!("`{name}` does not run here, only `{known}`"))
        }
    }

    pub fn wrong_key() -> Self {
        Self {
            code: Some("invalid_api_key"),
            ..Self::new(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "the API key is missing or wrong",
            )
        }
    }

    pub fn unavailable(message: &str) -> Self {
        Self::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", message)
    }

    pub fn body(&self) -> Value {
        json!({"error": {
            "message": self.message, "type": self.kind, "param": self.param, "code": self.code,
        }})
    }
}

impl From<Error> for ApiError {
    fn from(error: Error) -> Self {
        let message = crate::describe(&error);
        match error {
            // The chat template refuses some orders of messages.
            Error::Input(_) | Error::Template(_) => Self::invalid(message),
            Error::Unsupported { model, feature } => Self::not_this_model(&model, feature),
            _ => {
                eprintln!("error: {message}");
                let status = StatusCode::INTERNAL_SERVER_ERROR;
                Self::new(status, "server_error", message)
            }
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body())).into_response()
    }
}
