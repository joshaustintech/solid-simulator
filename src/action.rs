//! One canonical concert grand piano action template (ADR-0004), cloned
//! per key in production; this spike exercises a single key.
//!
//! Hammer-velocity calibration is a rational synthesised formula fitted
//! to the validation targets listed in PLAN.md §2.4.13 (presented there
//! as technician measurements; per the spec's Further Notes, plan
//! numerals are treated as synthesised starting points, not verified
//! measured data): key velocity 0.3 → ≈1.1, 0.8 → ≈2.8, 1.5 → ≈4.5,
//! 2.0 → ≈5.5 m/s hammer velocity (pp, mf, ff, fff).
//!
//! Provenance: the geometric leverage product from published action
//! geometry (6.19 × 1.35 × 1.28 × 1.15 ≈ 12.3) is *not* the velocity
//! ratio — after let-off the hammer is thrown free, and felt compliance,
//! shank inertia and friction saturate the ratio as key velocity rises.
//! The synthesised saturating form below is fitted to the targets above
//! (worst relative error ≈ 2.6% at the fitted constants) and computed at
//! startup in scalar `f64`, with no binary table (spec provenance rule).

use crate::{Error, Result};

/// One published validation target (PLAN.md §2.4.13).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValidationTarget {
    /// Dynamic label: "pp", "mf", "ff", or "fff".
    pub dynamic: &'static str,
    /// Key-front velocity in m/s.
    pub key_velocity_m_s: f64,
    /// Target hammer velocity in m/s.
    pub target_hammer_velocity_m_s: f64,
}

/// Published validation targets (PLAN.md §2.4.13; see module provenance).
pub const VALIDATION_TARGETS: [ValidationTarget; 4] = [
    ValidationTarget {
        dynamic: "pp",
        key_velocity_m_s: 0.3,
        target_hammer_velocity_m_s: 1.1,
    },
    ValidationTarget {
        dynamic: "mf",
        key_velocity_m_s: 0.8,
        target_hammer_velocity_m_s: 2.8,
    },
    ValidationTarget {
        dynamic: "ff",
        key_velocity_m_s: 1.5,
        target_hammer_velocity_m_s: 4.5,
    },
    ValidationTarget {
        dynamic: "fff",
        key_velocity_m_s: 2.0,
        target_hammer_velocity_m_s: 5.5,
    },
];

/// Synthesised calibration constants for
/// `hammer_velocity = A·v / (1 + B·v)`, fitted to the targets above.
const CALIBRATION_A: f64 = 4.0;
const CALIBRATION_B: f64 = 0.21;

/// Maximum relative error accepted by the sanity gate at each target.
/// The spec names no number; 15% is this spike's chosen tolerance,
/// recorded in ticket 01 (fitted errors are ≈2.6% worst-case).
pub const CALIBRATION_TOLERANCE: f64 = 0.15;

/// Look up a validation target by dynamic label.
pub fn target_for_dynamic(dynamic: &str) -> Result<ValidationTarget> {
    VALIDATION_TARGETS
        .iter()
        .find(|target| target.dynamic == dynamic)
        .copied()
        .ok_or_else(|| Error::InvalidConfig(format!("unknown dynamic label {dynamic:?}")))
}

/// Hammer velocity (m/s) produced by a key-front velocity (m/s) under
/// the canonical action template.
pub fn hammer_velocity(key_velocity_m_s: f64) -> Result<f64> {
    if !key_velocity_m_s.is_finite() || key_velocity_m_s < 0.0 {
        return Err(Error::InvalidConfig(format!(
            "key_velocity_m_s must be finite and non-negative, got {key_velocity_m_s}"
        )));
    }
    Ok(CALIBRATION_A * key_velocity_m_s / (1.0 + CALIBRATION_B * key_velocity_m_s))
}

/// Inverse calibration (choreography direction, PLAN.md §2.4.13): the
/// key-front velocity required to achieve a desired hammer velocity.
/// Valid only below the saturating asymptote `A / B`.
pub fn key_velocity_for_hammer_velocity(hammer_velocity_m_s: f64) -> Result<f64> {
    if !hammer_velocity_m_s.is_finite() || hammer_velocity_m_s < 0.0 {
        return Err(Error::InvalidConfig(format!(
            "hammer_velocity_m_s must be finite and non-negative, got {hammer_velocity_m_s}"
        )));
    }
    let denominator = CALIBRATION_A - CALIBRATION_B * hammer_velocity_m_s;
    if denominator <= 0.0 {
        return Err(Error::InvalidConfig(format!(
            "hammer_velocity_m_s {hammer_velocity_m_s} is at or beyond the action asymptote"
        )));
    }
    Ok(hammer_velocity_m_s / denominator)
}
