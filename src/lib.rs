//! Solid Simulator library: stable Rust, stdlib only.
//!
//! Physics state is `f64` (spec: hybrid precision — `f64` for physics and
//! audio accumulation, `f32` reserved for later SIMD hot paths). Every
//! fallible operation returns [`Error`]; config values are validated
//! before use so expected failures surface as errors, not panics.

use std::fmt;

pub mod action;
pub mod cradle;

/// Fallible-operation error type for the whole crate.
#[derive(Debug)]
pub enum Error {
    /// Caller supplied an invalid configuration value.
    InvalidConfig(String),
    /// A sanity gate failed; the message joins every failed check.
    SanityFailed(String),
    /// Filesystem failure while emitting sidecars.
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidConfig(message) => write!(f, "invalid configuration: {message}"),
            Error::SanityFailed(message) => write!(f, "physics sanity gate failed: {message}"),
            Error::Io(error) => write!(f, "i/o error: {error}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(error) => Some(error),
            Error::InvalidConfig(_) | Error::SanityFailed(_) => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Error::Io(error)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
