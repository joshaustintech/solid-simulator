//! Solid Simulator binary.
//!
//! Primary seam (spec, Testing Decisions): invoke the binary end-to-end
//! with a short deterministic configuration; it emits debug sidecars that
//! tests and maintainers inspect without internal instrumentation.

use solid_simulator::action;
use solid_simulator::cradle::{self, CradleConfig, ImpactEvent};
use solid_simulator::{Error, Result};
use std::cmp::Ordering;
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: solid-simulator physics-sanity \
    [--duration-seconds <seconds>] [--release-angle-degrees <degrees>] [--out-dir <path>]";

struct PhysicsSanityArgs {
    config: CradleConfig,
    out_dir: PathBuf,
}

fn parse_number(flag: &str, raw: &str) -> Result<f64> {
    raw.parse()
        .map_err(|_| Error::InvalidConfig(format!("{flag} value {raw:?} is not a number")))
}

fn parse_physics_sanity_args(args: &[String]) -> Result<PhysicsSanityArgs> {
    let mut config = CradleConfig::default();
    let mut out_dir = PathBuf::from("output/physics-sanity");
    let mut index = 0;
    while index < args.len() {
        let flag = match args.get(index) {
            Some(flag) => flag.as_str(),
            None => break,
        };
        let value = |index: usize| -> Result<String> {
            args.get(index)
                .cloned()
                .ok_or_else(|| Error::InvalidConfig(format!("{flag} requires a value\n{USAGE}")))
        };
        match flag {
            "--duration-seconds" => {
                config.duration_seconds = parse_number(flag, &value(index + 1)?)?;
                index += 2;
            }
            "--release-angle-degrees" => {
                config.release_angle_degrees = parse_number(flag, &value(index + 1)?)?;
                index += 2;
            }
            "--out-dir" => {
                out_dir = PathBuf::from(value(index + 1)?);
                index += 2;
            }
            // Short deterministic test configuration (spec Testing
            // Decisions): 4 s at the default release angle.
            "--short" => {
                config.duration_seconds = 4.0;
                index += 1;
            }
            other => {
                return Err(Error::InvalidConfig(format!(
                    "unknown argument {other:?}\n{USAGE}"
                )));
            }
        }
    }
    Ok(PhysicsSanityArgs { config, out_dir })
}

struct ImpactRow {
    time_seconds: f64,
    impact_speed_m_s: f64,
    normalised_velocity: f64,
    key_velocity_m_s: f64,
    hammer_velocity_m_s: f64,
}

fn impact_rows(events: &[ImpactEvent], config: &CradleConfig) -> Result<Vec<ImpactRow>> {
    let reference_speed = cradle::analytic_release_speed(config);
    if reference_speed.partial_cmp(&0.0) != Some(Ordering::Greater) {
        return Err(Error::InvalidConfig(
            "analytic release speed must be positive".to_string(),
        ));
    }
    // Spike placeholder anchor (not choreography): the first impact maps
    // to mf hammer velocity (2.8 m/s, PLAN.md §2.4.13). The composed
    // accent pattern that replaces this anchor is a later ticket.
    let reference_hammer_velocity = action::target_for_dynamic("mf")?.target_hammer_velocity_m_s;

    let mut rows = Vec::with_capacity(events.len());
    for event in events {
        let normalised_velocity = event.impact_speed_m_s / reference_speed;
        let desired_hammer = normalised_velocity * reference_hammer_velocity;
        let key_velocity = action::key_velocity_for_hammer_velocity(desired_hammer)?;
        let hammer_velocity = action::hammer_velocity(key_velocity)?;
        rows.push(ImpactRow {
            time_seconds: event.time_seconds,
            impact_speed_m_s: event.impact_speed_m_s,
            normalised_velocity,
            key_velocity_m_s: key_velocity,
            hammer_velocity_m_s: hammer_velocity,
        });
    }
    Ok(rows)
}

fn write_impacts(out_dir: &std::path::Path, rows: &[ImpactRow]) -> Result<()> {
    let mut text = String::from(
        "impact_index\ttime_seconds\timpact_speed_m_s\tnormalised_velocity\tkey_velocity_m_s\thammer_velocity_m_s\n",
    );
    for (index, row) in rows.iter().enumerate() {
        text.push_str(&format!(
            "{index}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\n",
            row.time_seconds,
            row.impact_speed_m_s,
            row.normalised_velocity,
            row.key_velocity_m_s,
            row.hammer_velocity_m_s
        ));
    }
    std::fs::write(out_dir.join("impacts.tsv"), text)?;
    Ok(())
}

struct CalibrationRow {
    dynamic: &'static str,
    key_velocity_m_s: f64,
    hammer_velocity_m_s: f64,
    target_hammer_velocity_m_s: f64,
}

fn calibration_rows() -> Result<Vec<CalibrationRow>> {
    let mut rows = Vec::new();
    for target in action::VALIDATION_TARGETS {
        rows.push(CalibrationRow {
            dynamic: target.dynamic,
            key_velocity_m_s: target.key_velocity_m_s,
            hammer_velocity_m_s: action::hammer_velocity(target.key_velocity_m_s)?,
            target_hammer_velocity_m_s: target.target_hammer_velocity_m_s,
        });
    }
    Ok(rows)
}

fn relative_error(hammer_velocity_m_s: f64, target_hammer_velocity_m_s: f64) -> f64 {
    (hammer_velocity_m_s - target_hammer_velocity_m_s) / target_hammer_velocity_m_s
}

fn write_calibration(out_dir: &std::path::Path, rows: &[CalibrationRow]) -> Result<()> {
    let mut text = String::from(
        "dynamic\tkey_velocity_m_s\thammer_velocity_m_s\ttarget_hammer_velocity_m_s\trelative_error\n",
    );
    for row in rows {
        text.push_str(&format!(
            "{}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\n",
            row.dynamic,
            row.key_velocity_m_s,
            row.hammer_velocity_m_s,
            row.target_hammer_velocity_m_s,
            relative_error(row.hammer_velocity_m_s, row.target_hammer_velocity_m_s)
        ));
    }
    std::fs::write(out_dir.join("hammer_calibration.tsv"), text)?;
    Ok(())
}

/// Evaluate every sanity gate; returns one message per failed gate.
/// The binary gates are as strict as the seam tests: every interval
/// (not just a median) must match the finite-amplitude analytic
/// half-period within 5%, and impact speeds must strictly decay.
fn sanity_failures(
    config: &CradleConfig,
    rows: &[ImpactRow],
    calibration: &[CalibrationRow],
) -> Vec<String> {
    let mut failures = Vec::new();
    let half_period = cradle::analytic_period_seconds(config.release_angle_degrees) / 2.0;

    if rows.len() < 2 {
        failures.push(format!(
            "expected at least 2 impacts in {} s, got {}",
            config.duration_seconds,
            rows.len()
        ));
    } else {
        for (index, pair) in rows.windows(2).enumerate() {
            let (previous, current) = (&pair[0], &pair[1]);
            let interval = current.time_seconds - previous.time_seconds;
            if (interval - half_period).abs() > 0.05 * half_period {
                failures.push(format!(
                    "impact interval {index} ({interval:.6} s) differs from analytic half-period {half_period:.6} s by more than 5%"
                ));
            }
            if current.impact_speed_m_s >= previous.impact_speed_m_s {
                failures.push(format!(
                    "no natural decay at impact {}: {} m/s not below {} m/s",
                    index + 1,
                    current.impact_speed_m_s,
                    previous.impact_speed_m_s
                ));
            }
        }
        if let Some(first) = rows.first() {
            let expected_first = half_period / 2.0;
            if (first.time_seconds - expected_first).abs() > 0.05 * half_period {
                failures.push(format!(
                    "first impact at {:.6} s, expected near quarter-period {:.6} s",
                    first.time_seconds, expected_first
                ));
            }
        }
    }

    for row in calibration {
        if relative_error(row.hammer_velocity_m_s, row.target_hammer_velocity_m_s).abs()
            > action::CALIBRATION_TOLERANCE
        {
            failures.push(format!(
                "hammer calibration {}: {:.6} m/s vs target {:.6} m/s exceeds {:.0}% tolerance",
                row.dynamic,
                row.hammer_velocity_m_s,
                row.target_hammer_velocity_m_s,
                action::CALIBRATION_TOLERANCE * 100.0
            ));
        }
    }
    failures
}

fn run_physics_sanity(args: PhysicsSanityArgs) -> Result<()> {
    let events = cradle::simulate(&args.config)?;
    let rows = impact_rows(&events, &args.config)?;
    let calibration = calibration_rows()?;

    std::fs::create_dir_all(&args.out_dir)?;
    write_impacts(&args.out_dir, &rows)?;
    write_calibration(&args.out_dir, &calibration)?;

    let failures = sanity_failures(&args.config, &rows, &calibration);

    if let (Some(first), Some(last)) = (rows.first(), rows.last()) {
        println!("impacts: {}", rows.len());
        println!(
            "first impact: {:.6} s at {:.6} m/s",
            first.time_seconds, first.impact_speed_m_s
        );
        println!(
            "last impact: {:.6} s at {:.6} m/s",
            last.time_seconds, last.impact_speed_m_s
        );
    }
    println!(
        "analytic half-period at release angle: {:.6} s",
        cradle::analytic_period_seconds(args.config.release_angle_degrees) / 2.0
    );
    for row in &calibration {
        println!(
            "calibration {}: key {:.3} m/s -> hammer {:.6} m/s (target {:.3} m/s)",
            row.dynamic,
            row.key_velocity_m_s,
            row.hammer_velocity_m_s,
            row.target_hammer_velocity_m_s
        );
    }
    println!("sidecars written to {}", args.out_dir.display());

    if failures.is_empty() {
        println!("physics-sanity: PASS");
        Ok(())
    } else {
        Err(Error::SanityFailed(failures.join("; ")))
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (command, rest) = args
        .split_first()
        .ok_or_else(|| Error::InvalidConfig(format!("missing subcommand\n{USAGE}")))?;
    match command.as_str() {
        "physics-sanity" => run_physics_sanity(parse_physics_sanity_args(rest)?),
        other => Err(Error::InvalidConfig(format!(
            "unknown subcommand {other:?}\n{USAGE}"
        ))),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Error: {error}");
            match error {
                Error::InvalidConfig(_) => ExitCode::from(2),
                _ => ExitCode::FAILURE,
            }
        }
    }
}
