pub mod core;
pub mod mcp;
pub mod model;
mod png_io;
pub mod project;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(&'static str),
    #[error("expected revision does not match current project")]
    Conflict,
    #[error("no sprite in the project")]
    Empty,
    #[error("another process or job is using this resource")]
    Busy,
    #[error("generation cancelled")]
    Cancelled,
    #[error("generation deadline exceeded")]
    Timeout,
    #[error("model: {0}")]
    Model(String),
    #[error("filesystem: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("PNG encoding: {0}")]
    Png(#[from] png::EncodingError),
}

impl Error {
    pub fn code(&self) -> &'static str {
        match self {
            Self::Invalid(_) => "invalid",
            Self::Conflict => "conflict",
            Self::Empty => "empty",
            Self::Busy => "busy",
            Self::Cancelled => "cancelled",
            Self::Timeout => "timeout",
            Self::Model(_) => "model",
            Self::Io(_) => "io",
            Self::Json(_) => "json",
            Self::Png(_) => "png",
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;
