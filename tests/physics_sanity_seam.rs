//! Primary seam tests (spec: Testing Decisions): invoke the binary
//! end-to-end with a short deterministic configuration and assert only on
//! externally observable behaviour — sidecar files, exit status, and stdout.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const G: f64 = 9.806_65;
const SUSPENSION_LENGTH_M: f64 = 0.300;

fn run_physics_sanity(test_name: &str, duration_seconds: f64) -> (Output, PathBuf) {
    run_raw(
        test_name,
        &[
            "physics-sanity",
            "--duration-seconds",
            &duration_seconds.to_string(),
            "--out-dir",
            "{OUT}",
        ],
    )
}

#[derive(Debug)]
struct Impact {
    time_seconds: f64,
    impact_speed_m_s: f64,
    normalised_velocity: f64,
    key_velocity_m_s: f64,
    hammer_velocity_m_s: f64,
}

fn run_raw(test_name: &str, args: &[&str]) -> (Output, PathBuf) {
    let out_dir = std::env::temp_dir().join(format!(
        "solid-simulator-{test_name}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&out_dir);
    let mut rendered: Vec<String> = Vec::new();
    for arg in args {
        if *arg == "{OUT}" {
            rendered.push(out_dir.to_string_lossy().into_owned());
        } else {
            rendered.push((*arg).to_string());
        }
    }
    let output = Command::new(env!("CARGO_BIN_EXE_solid-simulator"))
        .args(&rendered)
        .output()
        .expect("binary must spawn");
    (output, out_dir)
}

fn parse_impacts(out_dir: &Path) -> Vec<Impact> {
    let text = fs::read_to_string(out_dir.join("impacts.tsv")).expect("impacts.tsv must exist");
    let mut lines = text.lines();
    let header = lines.next().expect("impacts.tsv must have a header");
    assert_eq!(
        header,
        "impact_index\ttime_seconds\timpact_speed_m_s\tnormalised_velocity\tkey_velocity_m_s\thammer_velocity_m_s"
    );
    lines
        .filter(|line| !line.is_empty())
        .enumerate()
        .map(|(expected_index, line)| {
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 6, "impact row must have 6 columns: {line:?}");
            assert_eq!(
                cols[0].parse::<usize>().expect("impact_index parses"),
                expected_index,
                "impact indices are sequential from 0"
            );
            Impact {
                time_seconds: cols[1].parse().expect("time_seconds parses"),
                impact_speed_m_s: cols[2].parse().expect("impact_speed_m_s parses"),
                normalised_velocity: cols[3].parse().expect("normalised_velocity parses"),
                key_velocity_m_s: cols[4].parse().expect("key_velocity_m_s parses"),
                hammer_velocity_m_s: cols[5].parse().expect("hammer_velocity_m_s parses"),
            }
        })
        .collect()
}

#[test]
fn impacts_arrive_at_the_natural_cradle_half_period() {
    let (output, out_dir) = run_physics_sanity("half_period", 4.0);
    assert!(
        output.status.success(),
        "spike must pass: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let impacts = parse_impacts(&out_dir);

    // Analytic expectation, derived independently of the simulator:
    // a pendulum of length L impacts once per half period, π·sqrt(L/g) ≈ 0.55 s
    // for L = 300 mm (ADR-0003, spec Further Notes) — not the plan's 1 s beat.
    let expected_half_period = std::f64::consts::PI * (SUSPENSION_LENGTH_M / G).sqrt();
    assert!(
        (0.54..=0.56).contains(&expected_half_period),
        "fixture sanity: expected half-period {expected_half_period} s"
    );
    assert!(
        impacts.len() >= 5,
        "4 s at ~0.55 s intervals yields several impacts, got {}",
        impacts.len()
    );
    for (previous, current) in impacts.windows(2).map(|pair| (&pair[0], &pair[1])) {
        let interval = current.time_seconds - previous.time_seconds;
        assert!(
            (interval - expected_half_period).abs() < 0.05 * expected_half_period,
            "impact interval {interval} s within 5% of analytic half-period {expected_half_period} s"
        );
    }
    // First impact lands roughly a quarter period after release.
    let first = impacts.first().expect("at least one impact");
    assert!(
        (first.time_seconds - expected_half_period / 2.0).abs() < 0.05 * expected_half_period,
        "first impact at {} s, expected near {} s",
        first.time_seconds,
        expected_half_period / 2.0
    );
}

#[test]
fn cradle_decays_naturally_over_the_full_piece_duration() {
    let (output, out_dir) = run_physics_sanity("full_decay", 16.0);
    assert!(output.status.success(), "16 s spike must pass");
    let impacts = parse_impacts(&out_dir);

    // Analytic expectation: first impact at ~0.27 s, then one per ~0.55 s
    // half-period for 16 s -> roughly 28-29 note events (spec Further Notes).
    assert!(
        (26..=32).contains(&impacts.len()),
        "expected roughly 28-29 impacts in 16 s, got {}",
        impacts.len()
    );

    // Natural decay: every impact slower than the previous one, with no
    // level fudging, and normalised velocity tracking impact speed.
    for (previous, current) in impacts.windows(2).map(|pair| (&pair[0], &pair[1])) {
        assert!(
            current.impact_speed_m_s < previous.impact_speed_m_s,
            "impact speed must decay: {} -> {} m/s",
            previous.impact_speed_m_s,
            current.impact_speed_m_s
        );
        assert!(
            current.normalised_velocity < previous.normalised_velocity,
            "normalised velocity must decay with impact speed"
        );
        assert!(
            current.hammer_velocity_m_s < previous.hammer_velocity_m_s,
            "hammer velocity must follow the decaying impact"
        );
        assert!(
            current.key_velocity_m_s < previous.key_velocity_m_s,
            "key velocity must follow the decaying impact"
        );
    }
    let first = impacts.first().expect("impacts present");
    let last = impacts.last().expect("impacts present");
    assert!(
        last.impact_speed_m_s < 0.85 * first.impact_speed_m_s,
        "decay over 16 s must be clearly visible: {} -> {} m/s",
        first.impact_speed_m_s,
        last.impact_speed_m_s
    );
    // First impact is at the analytic release speed (normalised ≈ 1) and
    // maps to approximately mf hammer velocity (2.8 m/s, PLAN.md §2.4.13).
    assert!(
        (0.95..=1.0).contains(&first.normalised_velocity),
        "first normalised velocity {} near 1",
        first.normalised_velocity
    );
    assert!(
        (first.hammer_velocity_m_s - 2.8).abs() < 0.05 * 2.8,
        "first hammer velocity {} near mf target 2.8 m/s",
        first.hammer_velocity_m_s
    );
    assert!(
        first.time_seconds < 16.0 && last.time_seconds <= 16.0,
        "impacts stay within the simulated duration"
    );
}

#[test]
fn hammer_calibration_matches_published_validation_targets() {
    let (output, out_dir) = run_physics_sanity("calibration", 2.0);
    assert!(output.status.success(), "calibration spike must pass");
    let text = fs::read_to_string(out_dir.join("hammer_calibration.tsv"))
        .expect("hammer_calibration.tsv must exist");
    let mut lines = text.lines();
    assert_eq!(
        lines.next().expect("header"),
        "dynamic\tkey_velocity_m_s\thammer_velocity_m_s\ttarget_hammer_velocity_m_s\trelative_error"
    );
    // Independent source: technician-measurement targets in PLAN.md §2.4.13.
    let expected = [
        ("pp", 0.3, 1.1),
        ("mf", 0.8, 2.8),
        ("ff", 1.5, 4.5),
        ("fff", 2.0, 5.5),
    ];
    let rows: Vec<Vec<&str>> = lines
        .filter(|line| !line.is_empty())
        .map(|line| line.split('\t').collect())
        .collect();
    assert_eq!(rows.len(), expected.len(), "one row per validation target");
    for (row, (label, key_velocity, target)) in rows.iter().zip(expected.iter()) {
        assert_eq!(row[0], *label);
        assert_eq!(row[1].parse::<f64>().expect("key velocity"), *key_velocity);
        let hammer: f64 = row[2].parse().expect("hammer velocity parses");
        assert_eq!(
            row[3].parse::<f64>().expect("target parses"),
            *target,
            "target column reproduces the published target"
        );
        assert!(
            (hammer - target).abs() < 0.15 * target,
            "{label}: hammer {hammer} m/s within 15% of published target {target} m/s"
        );
    }
}

#[test]
fn repeated_runs_produce_byte_identical_sidecars() {
    let (first_output, first_dir) = run_physics_sanity("determinism_a", 4.0);
    let (second_output, second_dir) = run_physics_sanity("determinism_b", 4.0);
    assert!(first_output.status.success());
    assert!(second_output.status.success());
    for file in ["impacts.tsv", "hammer_calibration.tsv"] {
        assert_eq!(
            fs::read(first_dir.join(file)).expect("first sidecar"),
            fs::read(second_dir.join(file)).expect("second sidecar"),
            "{file} must be bit-identical across runs"
        );
    }
}

#[test]
fn invalid_configuration_fails_with_error_not_panic() {
    for (name, args) in [
        (
            "zero_duration",
            &[
                "physics-sanity",
                "--duration-seconds",
                "0",
                "--out-dir",
                "{OUT}",
            ][..],
        ),
        (
            "negative_angle",
            &[
                "physics-sanity",
                "--duration-seconds",
                "4",
                "--release-angle-degrees",
                "-5",
                "--out-dir",
                "{OUT}",
            ][..],
        ),
        ("unknown_subcommand", &["bogus"][..]),
        ("unknown_flag", &["physics-sanity", "--bogus", "1"][..]),
        (
            "non_numeric_duration",
            &[
                "physics-sanity",
                "--duration-seconds",
                "abc",
                "--out-dir",
                "{OUT}",
            ][..],
        ),
    ] {
        let (output, _out_dir) = run_raw(name, args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{name} must exit non-zero");
        assert!(!stderr.contains("panic"), "{name} must not panic: {stderr}");
        assert!(
            stderr.contains("Error"),
            "{name} must report an error: {stderr}"
        );
    }
}

#[test]
fn short_preset_runs_the_short_deterministic_configuration() {
    let (output, out_dir) = run_raw(
        "short_preset",
        &["physics-sanity", "--short", "--out-dir", "{OUT}"],
    );
    assert!(output.status.success(), "short preset must pass");
    let impacts = parse_impacts(&out_dir);
    assert!(impacts.len() >= 5, "short (4 s) run yields several impacts");
    let last = impacts.last().expect("impacts present");
    assert!(
        last.time_seconds <= 4.0,
        "short preset simulates 4 s, last impact at {} s",
        last.time_seconds
    );
}
