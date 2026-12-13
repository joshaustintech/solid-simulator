//! Newton's Cradle at honest desk scale (ADR-0003).
//!
//! Five steel spheres on 300 mm bifilar suspensions, simulated as planar
//! pendulums at the spec's 240 Hz physics rate in `f64`. Nothing is fudged
//! to force a tempo: the impact interval is whatever
//! `π·sqrt(L/g) ≈ 0.55 s` the length and gravity dictate, and decay comes
//! from collision restitution plus synthesised air/pivot drag.
//!
//! Reference geometry from PLAN.md §6.3 (the plan is a data reference;
//! per the spec's Further Notes its numeric starting points are treated
//! as synthesised unless a published measurement is cited): 5 spheres of
//! 25 mm radius, 300 mm suspension. Restitution `e = 0.995` is the
//! starting point in PLAN.md's Newton's Cradle summary — synthesised,
//! not measured. The two drag coefficients below are likewise
//! synthesised; they are small corrections next to restitution, the
//! dominant loss.
//!
//! Integrator note: the production spec assigns the cradle to a 240 Hz
//! XPBD solver. This spike uses RK4 at the same 240 Hz rate (the XPBD
//! solver is explicitly out of scope for ticket 01) so impact timing
//! aligns with the production seam; swapping the integrator must not
//! move the impact times this gate promises.

use crate::{Error, Result};

/// Number of cradle spheres (measured, PLAN.md §6.3).
pub const BALL_COUNT: usize = 5;
/// Bifilar suspension length in metres (PLAN.md §6.3 reference geometry).
pub const SUSPENSION_LENGTH_M: f64 = 0.300;
/// Gravitational acceleration in m/s² (standard gravity, exact by definition).
pub const GRAVITY_M_S2: f64 = 9.806_65;
/// Physics rate in Hz (spec: 240 Hz XPBD owns the cradle; this spike uses
/// RK4 at the same rate so event times align with the production seam).
pub const PHYSICS_RATE_HZ: f64 = 240.0;
/// Steel-on-steel restitution coefficient (synthesised starting point,
/// PLAN.md Newton's Cradle summary; no published measurement cited).
pub const RESTITUTION: f64 = 0.995;
/// Synthesised linear (viscous/pivot) drag, 1/s.
const LINEAR_DRAG_PER_S: f64 = 0.005;
/// Synthesised quadratic (air) drag coefficient, dimensionless per radian.
const QUADRATIC_DRAG: f64 = 0.002;
/// Impacts slower than this are contact jitter, not note onsets. A
/// cradle that has decayed below this speed is effectively at rest;
/// the production choreography ends the piece long before that floor.
const IMPACT_SPEED_THRESHOLD_M_S: f64 = 0.01;

/// Configuration for one cradle run. All values validated in [`simulate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CradleConfig {
    /// Simulated duration in seconds.
    pub duration_seconds: f64,
    /// Release angle of the lifted (leftmost) ball, in degrees.
    pub release_angle_degrees: f64,
}

impl Default for CradleConfig {
    fn default() -> Self {
        Self {
            duration_seconds: 16.0,
            release_angle_degrees: 25.0,
        }
    }
}

/// One impact cluster: a moving ball striking the resting cluster, or the
/// returning outer ball striking it from the other side. A cluster resolves
/// within one physics step, so each cluster is exactly one note onset
/// (spec user story 4), never one row per pairwise ball contact.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactEvent {
    /// Time from release, in seconds (physics-step resolution).
    pub time_seconds: f64,
    /// Closing speed of the striking ball at contact, in m/s.
    pub impact_speed_m_s: f64,
}

/// Analytic small-angle half-period `π·sqrt(L/g)` in seconds.
pub fn analytic_half_period_seconds() -> f64 {
    std::f64::consts::PI * (SUSPENSION_LENGTH_M / GRAVITY_M_S2).sqrt()
}

/// Analytic finite-amplitude period `4·sqrt(L/g)·K(sin(θ₀/2))` in
/// seconds, via the arithmetic-geometric mean for the complete elliptic
/// integral `K`. The independent expectation simulated impact intervals
/// are gated against; reduces to `2π·sqrt(L/g)` as θ₀ → 0.
pub fn analytic_period_seconds(release_angle_degrees: f64) -> f64 {
    let k = (release_angle_degrees.to_radians() / 2.0).sin();
    let mut a = 1.0_f64;
    let mut b = (1.0 - k * k).sqrt();
    for _ in 0..32 {
        let next_a = (a + b) / 2.0;
        let next_b = (a * b).sqrt();
        a = next_a;
        b = next_b;
        if (a - b).abs() <= f64::EPSILON * a {
            break;
        }
    }
    let complete_elliptic_k = std::f64::consts::PI / (2.0 * a);
    4.0 * (SUSPENSION_LENGTH_M / GRAVITY_M_S2).sqrt() * complete_elliptic_k
}

/// Analytic speed of the released ball at the bottom of its swing,
/// `sqrt(2·g·L·(1−cos θ₀))` — the reference for normalised velocity.
pub fn analytic_release_speed(config: &CradleConfig) -> f64 {
    let theta0 = config.release_angle_degrees.to_radians();
    (2.0 * GRAVITY_M_S2 * SUSPENSION_LENGTH_M * (1.0 - theta0.cos())).sqrt()
}

#[derive(Debug, Clone, Copy)]
struct Ball {
    /// Swing angle from vertical, radians; positive toward the right.
    theta: f64,
    /// Angular velocity, rad/s.
    omega: f64,
}

impl Ball {
    fn tangential_velocity(&self) -> f64 {
        SUSPENSION_LENGTH_M * self.theta.cos() * self.omega
    }

    fn set_tangential_velocity(&mut self, velocity: f64) {
        let cos = self.theta.cos();
        if cos.abs() > f64::EPSILON {
            self.omega = velocity / (SUSPENSION_LENGTH_M * cos);
        }
    }
}

fn derivative(ball: Ball) -> Ball {
    Ball {
        theta: ball.omega,
        omega: -(GRAVITY_M_S2 / SUSPENSION_LENGTH_M) * ball.theta.sin()
            - LINEAR_DRAG_PER_S * ball.omega
            - QUADRATIC_DRAG * ball.omega * ball.omega.abs(),
    }
}

fn rk4_step(balls: &mut [Ball; BALL_COUNT], dt: f64) {
    let mut advanced = *balls;
    for slot in 0..BALL_COUNT {
        let start = balls[slot];
        let k1 = derivative(start);
        let k2 = derivative(Ball {
            theta: start.theta + 0.5 * dt * k1.theta,
            omega: start.omega + 0.5 * dt * k1.omega,
        });
        let k3 = derivative(Ball {
            theta: start.theta + 0.5 * dt * k2.theta,
            omega: start.omega + 0.5 * dt * k2.omega,
        });
        let k4 = derivative(Ball {
            theta: start.theta + dt * k3.theta,
            omega: start.omega + dt * k3.omega,
        });
        advanced[slot] = Ball {
            theta: start.theta + dt * (k1.theta + 2.0 * k2.theta + 2.0 * k3.theta + k4.theta) / 6.0,
            omega: start.omega + dt * (k1.omega + 2.0 * k2.omega + 2.0 * k3.omega + k4.omega) / 6.0,
        };
    }
    *balls = advanced;
}

/// Project overlapping balls apart to exactly touching. Without this a
/// ball that crossed into its neighbour during the step is an independent
/// pendulum inside its neighbour's space and re-collides for several
/// steps; real spheres cannot overlap. Touching means equal arc
///positions, so each overlapping pair is set to the pair's mean position.
fn separate_overlaps(balls: &mut [Ball; BALL_COUNT]) {
    for _ in 0..(2 * BALL_COUNT) {
        let mut any_overlap = false;
        for pair in 0..BALL_COUNT - 1 {
            let (left, right) = balls.split_at_mut(pair + 1);
            let a = &mut left[pair];
            let b = &mut right[0];
            let sin_a = a.theta.sin();
            let sin_b = b.theta.sin();
            if sin_b < sin_a {
                let mean_sin = ((sin_a + sin_b) / 2.0).clamp(-1.0, 1.0);
                let touching_theta = mean_sin.asin();
                a.theta = touching_theta;
                b.theta = touching_theta;
                any_overlap = true;
            }
        }
        if !any_overlap {
            break;
        }
    }
}

/// Resolve every touching, approaching pair. Equal-mass restitution along
/// the tangent swaps velocities (scaled by `RESTITUTION`); repeated passes
/// propagate the impulse through a resting cluster within the same step,
/// which is how a real cradle ejects the far ball. Returns the largest
/// closing speed seen, for the single impact event of this step.
fn resolve_collisions(balls: &mut [Ball; BALL_COUNT]) -> f64 {
    separate_overlaps(balls);
    let mut max_closing_speed = 0.0_f64;
    for _ in 0..(2 * BALL_COUNT) {
        let mut any_approaching = false;
        for pair in 0..BALL_COUNT - 1 {
            let (left, right) = balls.split_at_mut(pair + 1);
            let a = &mut left[pair];
            let b = &mut right[0];
            // Balls touch when the left ball's arc position catches the
            // right ball's: sin(θ_right) − sin(θ_left) ≤ 0.
            let touching = b.theta.sin() - a.theta.sin() <= 0.0;
            let v_left = a.tangential_velocity();
            let v_right = b.tangential_velocity();
            if touching && v_left > v_right {
                let closing = v_left - v_right;
                if closing > max_closing_speed {
                    max_closing_speed = closing;
                }
                let e = RESTITUTION;
                let new_left = ((1.0 - e) * v_left + (1.0 + e) * v_right) / 2.0;
                let new_right = ((1.0 + e) * v_left + (1.0 - e) * v_right) / 2.0;
                a.set_tangential_velocity(new_left);
                b.set_tangential_velocity(new_right);
                any_approaching = true;
            }
        }
        if !any_approaching {
            break;
        }
    }
    max_closing_speed
}

fn validate(config: &CradleConfig) -> Result<()> {
    if !config.duration_seconds.is_finite()
        || config.duration_seconds <= 0.0
        || config.duration_seconds > 3600.0
    {
        return Err(Error::InvalidConfig(format!(
            "duration_seconds must be finite and in (0, 3600], got {}",
            config.duration_seconds
        )));
    }
    if !config.release_angle_degrees.is_finite()
        || config.release_angle_degrees <= 0.0
        || config.release_angle_degrees >= 90.0
    {
        return Err(Error::InvalidConfig(format!(
            "release_angle_degrees must be finite and in (0, 90), got {}",
            config.release_angle_degrees
        )));
    }
    Ok(())
}

/// Simulate the cradle and return its impact events in time order.
pub fn simulate(config: &CradleConfig) -> Result<Vec<ImpactEvent>> {
    validate(config)?;
    let dt = 1.0 / PHYSICS_RATE_HZ;
    let steps = (config.duration_seconds * PHYSICS_RATE_HZ).round() as usize;
    let release = -config.release_angle_degrees.to_radians();
    let mut balls = [Ball {
        theta: 0.0,
        omega: 0.0,
    }; BALL_COUNT];
    balls[0].theta = release;

    let mut events = Vec::new();
    for step in 0..steps {
        rk4_step(&mut balls, dt);
        let closing_speed = resolve_collisions(&mut balls);
        if closing_speed > IMPACT_SPEED_THRESHOLD_M_S {
            events.push(ImpactEvent {
                time_seconds: (step + 1) as f64 * dt,
                impact_speed_m_s: closing_speed,
            });
        }
    }
    Ok(events)
}
