//! Errors in the form that OpenAI's libraries expect

use axum::{
    Json,
    http::{HeaderValue, StatusCode, header::RETRY_AFTER},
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
    /// After how many seconds it could work
    retry: Option<u16>,
}

impl ApiError {
    fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            kind,
            code: None,
            param: None,
            message: message.into(),
            retry: None,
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

    pub fn unknown_model(message: impl Into<String>) -> Self {
        Self {
            code: Some("model_not_found"),
            param: Some("model".into()),
            ..Self::not_found(message)
        }
    }

    pub fn wrong_key(message: impl Into<String>) -> Self {
        Self {
            code: Some("invalid_api_key"),
            ..Self::new(StatusCode::UNAUTHORIZED, "authentication_error", message)
        }
    }

    pub fn forbidden(message: impl Into<String>) -> Self {
        Self {
            code: Some("insufficient_permissions"),
            ..Self::new(StatusCode::FORBIDDEN, "invalid_request_error", message)
        }
    }

    pub fn too_large(message: String) -> Self {
        Self {
            code: Some("model_too_large"),
            ..Self::invalid(message)
        }
    }

    pub fn no_room(message: String) -> Self {
        Self {
            code: Some("insufficient_storage"),
            ..Self::invalid(message)
        }
    }

    pub fn in_use(message: String) -> Self {
        Self {
            code: Some("model_in_use"),
            ..Self::new(StatusCode::CONFLICT, "invalid_request_error", message)
        }
    }

    pub fn loading() -> Self {
        Self {
            code: Some("model_loading"),
            retry: Some(5),
            ..Self::unavailable("the model is still loading")
        }
    }

    pub fn load_failed(message: String) -> Self {
        Self {
            code: Some("load_failed"),
            ..Self::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", message)
        }
    }

    pub fn download_failed(message: String) -> Self {
        Self {
            code: Some("download_failed"),
            ..Self::load_failed(message)
        }
    }

    /// Something ended that never should.
    pub fn broken() -> Self {
        let status = StatusCode::INTERNAL_SERVER_ERROR;
        Self::new(status, "server_error", "the request failed")
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    /// For the `error` of a model
    pub fn problem(&self) -> Value {
        json!({"code": self.code, "message": self.message})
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
        let mut response = (self.status, Json(self.body())).into_response();
        if let Some(seconds) = self.retry {
            let seconds = HeaderValue::from(seconds);
            response.headers_mut().insert(RETRY_AFTER, seconds);
        }
        response
    }
}
