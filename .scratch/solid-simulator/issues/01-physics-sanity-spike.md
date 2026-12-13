# 01 — Physics sanity spike: cradle natural period/decay and one-key hammer velocity

Status: resolved

## Background

Spec `.scratch/solid-simulator/spec.md` (Status: ready-for-agent) puts three
spike gates before production code per subsystem, in order: (1) ingest-format
proof by private YouTube test upload, (2) render-time benchmark, (3)
cradle/one-key physics sanity. Gate 1 is a manual check requiring the
maintainer's YouTube account; gate 2 requires a renderer that does not exist
yet. This is therefore the first ticket available to an agent (frontier:
open, unblocked, unclaimed, first by number — no prior ticket files exist).

## Acceptance criteria

- [x] Binary invoked end-to-end as `physics-sanity` with a short deterministic
      configuration emits debug sidecars (impact trace, hammer-calibration
      table) and exits 0 only if all sanity checks pass.
- [x] Cradle simulated at honest desk scale (300 mm bifilar suspension, no
      gravity/length fudging, ADR-0003) at the spec's 240 Hz physics rate in
      `f64`; measured impact intervals match the analytic pendulum half-period
      `π·sqrt(L/g)` (independently computed in tests) within tolerance.
- [x] Impact speeds show natural decay over the run (later impacts slower
      than earlier ones) with no level/tempo fudging.
- [x] One canonical concert grand piano action template (ADR-0004) maps key
      velocity to hammer velocity via a labelled synthesised formula whose
      outputs at the published validation key velocities (PLAN.md §2.4.13:
      0.3→≈1.1, 0.8→≈2.8, 1.5→≈4.5, 2.0→≈5.5 m/s) fall within tolerance of
      those measured targets.
- [x] Every cradle impact cluster produces exactly one trace row (one impact
      → one note onset, spec user story 4); normalised velocity derives from
      actual impact speed relative to the analytic release speed.
- [x] Deterministic: two runs with the same configuration produce
      byte-identical sidecars. Stable Rust, stdlib only, zero dependencies,
      no `unsafe`, no panics in production paths (`Result` everywhere).
- [x] Invalid configuration exits non-zero with an error, never a panic.

## Out of scope

- YouTube ingest gate and render benchmark (gates 1–2, separate tickets).
- XPBD solver, 88 cloned actions, audio modal banks, renderer, codecs.
- Composed accent pattern and final chord (later choreography ticket).

## Answer

Implemented `physics-sanity` in the binary (stable Rust, stdlib only, zero
dependencies, no `unsafe`, no production panics):

- `src/cradle.rs` — 5-ball cradle, 300 mm bifilar pendulums, RK4 at 240 Hz
  in `f64`, equal-mass restitution (`e = 0.995`) cluster collisions with
  positional separation, synthesised drag. Exactly one impact event per
  collision cluster per step.
- `src/action.rs` — one canonical action template; synthesised saturating
  calibration `hammer = 4.0·v/(1+0.21·v)` with documented provenance,
  fitted to the published targets in PLAN.md §2.4.13.
- `src/main.rs` — CLI, sanity gates, sidecars `impacts.tsv` and
  `hammer_calibration.tsv`; exits non-zero on gate failure or bad config.
- `tests/physics_sanity_seam.rs` — 5 tests at the pre-agreed binary seam.

Measured on the reference run (16 s, 25° release): 29 impacts (spec
expects ~28–29), first at 0.279 s / 0.742 m/s, last at 15.854 s /
0.505 m/s (natural decay, strictly decreasing), median interval within
5% of analytic half-period 0.549478 s. Calibration relative errors:
pp +2.6%, mf −2.2%, ff +1.4%, fff +2.4% (gate: 15% —
a spike-chosen tolerance, since the spec names no number; fitted
constants keep worst-case error ≈2.6%). Repeated runs are
byte-identical; invalid configs exit 2 with an error and no panic.

Gates 1 (ingest upload, human/manual) and 2 (render benchmark, needs the
renderer) remain for follow-up tickets.

## Post-review corrections

Code review (Standards + Spec axes) findings addressed before commit:

- Restitution/provenance citations corrected: `e = 0.995` and the drag
  coefficients are synthesised starting points from PLAN.md, not measured
  data; PLAN §2.4.13 contains no restitution value. RK4 is a spike
  integrator at the spec's 240 Hz rate; XPBD remains production scope.
- `rust-toolchain.toml` pins stable 1.99.1 (spec requires an explicit
  toolchain configuration).
- `--short` preset (4 s) provides the short deterministic test
  configuration at the seam.
- Binary gates strengthened to match the tests: every interval (vs the
  finite-amplitude analytic period, elliptic-integral corrected) and
  strictly decreasing impact speeds.
- Impact detection floor lowered to 0.01 m/s and documented; normalised
  velocity is no longer clamped. The mf anchor for the first impact is a
  labelled spike placeholder, replaced by the composed accent pattern in
  the choreography ticket.
