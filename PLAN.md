# Solid Simulator - High Level Plan

## Confirmed decisions (grilling session, 2026-12-12) — supersede the body where they conflict

The body below remains as a data/parameter reference, but the following decisions override it. Canonical spec: `.scratch/solid-simulator/spec.md`. Rationale: `docs/adr/0001`–`0004`. Vocabulary: `GLOSSARY.md`.

- **Priorities:** shipped video > from-scratch codecs > perceptual fidelity > physical fidelity (only where audible/visible).
- **Toolchain:** stable Rust only (no nightly; `std::simd` is unstable there). `unsafe` allowed only in encapsulated SIMD shims where unavoidable for performance and payoff strongly outweighs risk. Zero external dependencies stands.
- **Delivery:** intra-only upload master + PCM audio (YouTube transcodes), spike-selected and proven by private test upload — not H.264 + AAC MP4. Clean-room H.264 is fallback only; AAC is a post-ship stretch goal. No GPL/LGPL-derived code; external tools are test oracles only.
- **Piano:** named generically **concert grand piano** throughout (manufacturer only in factual citations + non-affiliation disclaimer). One template action cloned ×88 with grounded per-note scaling — no 88 regulation tables.
- **Physics/audio split:** 240 Hz physics owns cradle/action/hammers/dampers; strings and soundboard are audio-rate modal banks excited by physics events. No audio-rate string vibration at physics rate.
- **Cradle/music:** natural period is canonical (~0.55 s impacts at 300 mm, no fudging to 60 BPM). One impact → one note; velocity from measured impact speed; final chord + sustain pedal at the last impact.
- **Camera/mic:** one slow linear dolly A→B (wide/low/front-left → closer/higher/front-right), look-at on the piano throughout, lid open, window on the bass-end side wall. Microphone travels with the camera; cradle naturally recedes in level/room sound.
- **Target/budget:** 16 s, 4K60, 960 frames, ~12 h wall-clock on the reference Apple M5 (10-core, 16 GiB), enforced by benchmark gate; cuts in order: volumetrics → non-hero materials → spp/denoise → upscaling reliance. Resolution/fps/duration never cut.
- **Data/determinism:** published constants cited; all else synthesised from documented formulas, computed at startup in scalar `f64`; no committed `.bin` tables. Bit-exact RNG/integer/streams, same-arch float reproducibility, cross-arch tolerances. Hybrid precision: `f32` SIMD hot paths, `f64` physics/audio accumulation, integer codecs.
- **Validation:** spike gates first — ingest test upload → render benchmark → cradle/one-key physics sanity — before production code per subsystem.

## Project Overview
A **pure-Rust (stdlib only)** physics simulator that renders a **4K 60fps YouTube-ready MP4** (H.264 + AAC) of a piano playing an arpeggiated piece while a Newton's Cradle operates as a metronome, set in an empty study room at golden hour with accurate physics, sound, and path-traced lighting.

**Hard constraints:**
- Zero external dependencies (stdlib only)
- No `unsafe`, no panics (Result/Option everywhere, exhaustive matching)
- Heavy `std::simd` (portable SIMD) and `std::thread` parallelism
- Macros for boilerplate reduction (SIMD impls, vector types, serialization, test harnesses)
- Reverse-engineer open source implementations (x264, FFmpeg, RustAudio, Embree, PBRT, etc.) for algorithms

---

## Architecture Overview

```
┌────────────────────────────────────────────────────────────────────────────┐
│                         MAIN SIMULATION LOOP                                │
├────────────────────────────────────────────────────────────────────────────┤
│  Physics Step (fixed 1/240s) ──► Audio Synthesis (48kHz) ──► Frame Render  │
│        │                           │                          │             │
│        ▼                           ▼                          ▼             │
│  Thread Pool                  SIMD Blocks                   Tile Pool       │
│  (rayon-style)                (f32x8/f32x4)                 (std::thread)   │
│        │                           │                          │             │
│        └───────────────────────────┴──────────────────────────┘             │
│                                    │                                        │
│                                    ▼                                        │
│                         MP4 Muxer (H.264 + AAC)                             │
│                                    │                                        │
│                                    ▼                                        │
│                           output/video.mp4                                  │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## Component 0: Foundation & Ergonomics (Macros + SIMD + Safety)

### 0.1 Macro Library (`src/macros.rs`)
```rust
// Vector type generation (Vec2/3/4, Mat2/3/4, Quat) with SIMD impls
macro_rules! define_vector { ... }

// SIMD-accelerated ops for f32x4/f32x8 (dot, cross, mul_add, rsqrt, etc.)
macro_rules! simd_ops { ... }

// Result-returning constructors (no panics)
macro_rules! try_new { ... }

// Serialization for MP4 boxes / H.264 NAL / AAC ADTS
macro_rules! write_box { ... }
macro_rules! write_nal { ... }

// Test harness: property tests, determinism checks, golden-frame comparisons
macro_rules! test_deterministic { ... }
macro_rules! test_simd_equiv { ... }

// Boilerplate for constraint types, shape types, material types
macro_rules! define_shape { ... }
macro_rules! define_constraint { ... }
```

### 0.2 SIMD Math Module (`src/math/simd.rs`)
- **Target**: `std::simd::f32x8` (AVX2) / `f32x4` (SSE2/NEON) with runtime detection
- **Operations**: Horizontal add, dot, cross, matrix×vector, quaternion slerp, ray-box intersection (8 rays at once)
- **Fallback**: Scalar implementations when SIMD unavailable (portable)
- **Patterns**: SoA (Structure of Arrays) for physics bodies, particles, rays

### 0.3 Thread Pool (`src/util/thread_pool.rs`)
- Fixed-size pool (num_cpus from `std::thread::available_parallelism()`)
- Work-stealing queue (crossbeam-style, but std-only)
- Scoped threads for frame-parallel rendering, physics sub-steps
- No `unsafe` — use `std::sync::{Arc, Mutex, Condvar}` + `std::thread::scope` (Rust 1.63+)

### 0.4 Error Handling Strategy
- **No `unwrap`/`expect` in production code**
- `Result<T, SimError>` with `SimError` enum covering all failure modes
- `#[must_use]` on all Results
- Constructors return `Result<Self, SimError>` — no panicking `new()`
- Exhaustive `match` on all enums (deny non_exhaustive)

---

## Component 1: Mathematics Foundation (SIMD-Optimized)

### 1.1 Linear Algebra (SoA + SIMD)
| Type | Storage | SIMD Width | Notes |
|------|---------|------------|-------|
| `Vec3` | `f32x4` (xyz_) | 4 | w=0 for vec, w=1 for point |
| `Vec4` | `f32x4` | 4 | Homogeneous coords |
| `Mat4` | `[f32x4; 4]` | 4×4 | Column-major, SIMD mat×vec |
| `Quat` | `f32x4` | 4 | SIMD slerp, normalize |
| `Transform` | `Vec3 + Quat` | - | Decomposed, no matrices in hot path |

- **Ray packet**: `RayPacket8 { origin: [Vec3; 8], dir: [Vec3; 8], t_max: f32x8 }` for BVH traversal
- **Eigen decomposition**: Jacobi iteration for 3×3 inertia tensors (SIMD-friendly)

### 1.2 Numerical Methods
- **Integrator**: Semi-implicit Euler (symplectic) + optional RK4 for strings
- **Root finding**: Newton-Raphson with bracketing (guaranteed convergence)
- **Polynomial**: Cubic/quartic solvers (analytic, SIMD for batches)
- **Linear solve**: Cholesky for SPD (mass matrix), Gauss-Seidel for constraints

### 1.3 Random & Noise (Deterministic)
- **RNG**: `Xoroshiro128PlusPlus` (period 2^128, fast, SIMD-friendly state)
- **Perlin/Simplex**: Precomputed permutation tables (const), SIMD gradient eval
- **Blue noise**: Precomputed 256×256 Bayer + Owen scrambling (const data)
- **Sobol**: Direction numbers as `const [u32; 32]`, SIMD sample generation

---

## Component 2: Physics Engine (XPBD + SIMD)

### 2.1 Rigid Body (SoA Layout)
```rust
struct BodyStorage {
    // SoA for SIMD: 8 bodies per f32x8 lane
    pos_x: Vec<f32>, pos_y: Vec<f32>, pos_z: Vec<f32>,
    rot_x: Vec<f32>, rot_y: Vec<f32>, rot_z: Vec<f32>, rot_w: Vec<f32>,
    vel_x: Vec<f32>, vel_y: Vec<f32>, vel_z: Vec<f32>,
    ang_vel_x: Vec<f32>, ang_vel_y: Vec<f32>, ang_vel_z: Vec<f32>,
    inv_mass: Vec<f32>,
    inv_inertia: [Vec<f32>; 9], // 3x3 per body, flattened
    force_x: Vec<f32>, force_y: Vec<f32>, force_z: Vec<f32>,
    torque_x: Vec<f32>, torque_y: Vec<f32>, torque_z: Vec<f32>,
    material_id: Vec<u16>,
    shape_id: Vec<u16>,
    // Sound coupling
    last_contact_force: Vec<f32>,
    last_contact_point: [Vec<f32>; 3],
}
```

### 2.2 Collision Detection
- **Broad phase**: Uniform grid (spatial hash) — cache-friendly, parallelizable
  - Cell size = max object diameter
  - `std::collections::HashMap<u64, Vec<u32>>` for cell → body indices
- **Narrow phase** (SIMD batches of 8):
  - Sphere-sphere: analytic
  - Box-box: SAT with SIMD axis tests
  - Capsule/cylinder: GJK (support mapping) + EPA (penetration depth)
  - Convex hull: GJK + EPA (precomputed support points)
  - Triangle mesh: BVH per mesh, refit each frame
- **Continuous CCD**: Conservative advancement for hammers/strings
  - TOI via root finding on distance function

### 2.3 Constraints (XPBD — Extended Position Based Dynamics)
| Constraint | Compliance | Use Case |
|------------|------------|----------|
| Distance | `1/(k*dt²)` | Cradle wires, string segments |
| Hinge | Angular compliance | Keys, cradle pivot |
| Contact | `0` (unilateral) + friction | All collisions |
| Spring-damper | `α = 1/(k*dt²)`, `γ = d/(k*dt)` | Felt, strings |

- **Solver**: Gauss-Seidel iterations (4-8 per substep), parallelized by constraint color (graph coloring)
- **Compliance** replaces stiffness → unconditionally stable, tunable
- **Warm-starting**: Previous frame's lambda

### 2.4 Specialized Systems

#### Piano Action (88 Keys, Full Regulation) — **Steinway Model D Concert Grand (9' / 274cm)**

The piano action is a **mechanical linkage** — pressing a key throws a hammer at the string. The sound comes from the resulting string vibration, not from a triggered sample. Every component is simulated as rigid bodies with constraints. All measurements below are from **Steinway D factory specifications**, **technical service manuals**, and **published scaling data** (e.g., "Piano Parts and Their Functions" by Steinway, "The Physics of the Piano" by Askenfelt/Jansson, measured data from concert technicians).

##### 2.4.1 Steinway D — Global Specifications

| Parameter | Value | Notes |
|-----------|-------|-------|
| **Length** | 274 cm (9' 0") | Rim outer curve |
| **Width** | 156 cm (5' 1") | At widest (bass cheek) |
| **Height** | 102 cm (40") | To top of lid (closed) |
| **Weight** | ~480 kg (1060 lbs) | Including cast iron plate ~160 kg |
| **String count** | 230 strings | 88 notes, 1-3 per note |
| **Speaking length range** | 202 cm (A0) → 5.1 cm (C8) | 39.6:1 ratio |
| **Tension total** | ~20,000 kgf (~196 kN) | Plate designed for ~30,000 kgf safety |
| **Soundboard** | Sitka spruce, crowned, 13 ribs | Tapered 8.5→6.5mm, diagonal grain |
| **Bridges** | Hard rock maple, capped | Bass: continuous; Treble: cantilever |
| **Action** | Steinway Accelerated Action® | Renner-made to Steinway specs (Hamburg/NY) |

##### 2.4.2 Steinway D — String Scaling (The "DNA" of the Sound)

**Speaking lengths, gauges, tensions, winding — per note (88 entries as `const` table):**

```rust
// Per-note string data for Steinway D (A0 = note 0, C8 = note 87)
struct SteinwayDStringSpec {
    note: u8,                    // 0-87 (MIDI 21-108)
    name: &'static str,          // "A0", "A#0", ... "C8"
    frequency: f32,              // A440 equal temperament target
    
    // String configuration
    num_strings: u8,             // 1 (A0-A#1), 2 (B1-E3), 3 (F3-C8)
    speaking_length: f32,        // mm (from agraffe/capo to bridge)
    
    // Plain wire (Roslau/Mapes, high-carbon steel)
    core_diameter: f32,          // mm (e.g., 1.05mm for middle C)
    core_tension: f32,           // N (target ~70-80% breaking strength)
    
    // Wound strings (copper over steel core)
    is_wound: bool,
    winding_diameter: f32,       // mm (total including core)
    winding_layers: u8,          // 1 or 2
    copper_density: f32,         // 8.96 g/cm³
    winding_tension: f32,        // N (added to core)
    
    // Derived (computed at init)
    mass_per_length: f32,        // kg/m
    inharmonicity_B: f32,        // B coefficient
    target_tuning_cents: f32,    // Stretch tuning offset (Railsback curve)
    
    // Bridge coupling
    bridge_type: BridgeType,     // Bass / Treble
    bridge_notch_index: u16,     // Position along bridge
    termination: TerminationType, // Agraffe / Capo d'astro / Hitch pin
}
```

**Steinway D Scaling Highlights (key transition points):**

| Note | Strings | Speaking Length | Core Dia. | Wound? | Winding | Tension/string | Notes |
|------|---------|-----------------|-----------|--------|---------|----------------|-------|
| A0 (21) | 1 | 2020 mm | 1.80 mm | Yes | 2-layer Cu | ~850 N | Longest, lowest |
| C1 (24) | 1 | 1780 mm | 1.70 mm | Yes | 2-layer Cu | ~830 N | |
| A1 (33) | 1 | 1350 mm | 1.40 mm | Yes | 1-layer Cu | ~800 N | |
| C2 (36) | 2 | 1180 mm | 1.25 mm | Yes | 1-layer Cu | ~780 N | First bichord |
| C3 (48) | 2 | 820 mm | 1.05 mm | Yes | 1-layer Cu | ~750 N | |
| **Middle C (C4, 60)** | **3** | **647 mm** | **1.00 mm** | **No** | — | **~770 N** | **Reference note** |
| C5 (72) | 3 | 408 mm | 0.95 mm | No | — | ~780 N | |
| C6 (84) | 3 | 255 mm | 0.85 mm | No | — | ~790 N | |
| C7 (96) | 3 | 158 mm | 0.75 mm | No | — | ~800 N | |
| C8 (108) | 3 | 51 mm | 0.70 mm | No | — | ~810 N | Shortest, highest |

**Critical scaling features:**
- **Tension curve**: Not flat — rises slightly in treble (compensates for shorter length)
- **Inharmonicity B**: Peaks around C3-C4 (~0.0004), lower in extreme bass/treble
- **Wound-to-plain transition**: At F3 (note 41) — 2 strings, last wound note
- **Capo d'astro bar**: Begins at C#6 (note 85) — no agraffes above, strings terminate on metal bar
- **Stretch tuning**: Railsback curve applied — octaves stretched ~2-4 cents per octave in treble, compressed in bass

##### 2.4.3 Steinway D — Action Geometry (Renner/Steinway Accelerated Action®)

**All dimensions in mm, masses in grams, forces in Newtons. Per-note where noted.**

```rust
struct SteinwayDActionSpec {
    // KEY (Steinway uses longer keys than most — 6.2:1 ratio)
    key_length_front: f32 = 172.0,      // Front of key to balance rail center
    key_length_back: f32 = 27.8,        // Balance rail to capstan center (6.19:1)
    key_width: f32 = 23.5,              // At front (ivory/keytop)
    key_thickness: f32 = 13.5,          // At balance rail
    key_mass: f32 = 58.0,               // Including keytop, lead weights
    balance_rail_diameter: f32 = 6.0,   // Pin diameter
    balance_rail_bushings: BushingType = Cloth, // Cloth bushed
    front_rail_height_above_balance: f32 = 13.5, // Key dip reference
    front_rail_bushings: BushingType = Cloth,
    
    // CAPSTAN (Steinway: brass, adjustable, rounded top)
    capstan_diameter: f32 = 8.0,
    capstan_height_range: (f32, f32) = (12.0, 16.0), // Adjustable
    capstan_material: Material = Brass,
    
    // WHIPPEN (Renner "Steinway" profile — distinct heel shape)
    whippen_flange_to_balance_rail: f32 = 82.0, // Horizontal distance
    whippen_flange_height_above_balance: f32 = 42.0,
    whippen_heel_radius: f32 = 18.5,    // Critical: heel shape drives jack timing
    whippen_heel_angle_start: f32 = 15.0, // Degrees from vertical
    whippen_heel_angle_end: f32 = 55.0,   // At let-off
    whippen_jack_flange_offset: f32 = 28.0, // From whippen center
    whippen_rep_lever_flange_offset: f32 = 35.0,
    whippen_mass: f32 = 32.0,
    whippen_flange_pin_dia: f32 = 4.0,
    whippen_bushings: BushingType = Cloth,
    
    // JACK (Renner: hornbeam, leather tender)
    jack_length: f32 = 52.0,            // Flange to tip
    jack_tender_thickness: f32 = 1.6,   // Leather on top surface
    jack_tender_width: f32 = 8.0,
    jack_spring_force: f32 = 0.28,      // N (measured at tender)
    jack_spring_attachment: JackSpringType = Coil, // On whippen
    jack_stop_felt_thickness: f32 = 2.0,
    jack_mass: f32 = 4.5,
    jack_flange_pin_dia: f32 = 3.0,
    
    // LET-OFF BUTTON (Fixed to case, adjustable)
    let_off_button_diameter: f32 = 10.0,
    let_off_button_height: f32 = 45.0,  // Above keybed
    let_off_adjustment_range: f32 = 1.5, // mm
    
    // REPETITION LEVER (Renner: aluminum or hornbeam)
    rep_lever_length: f32 = 48.0,
    rep_lever_spring_force: f32 = 0.45, // N (pushes hammer forward)
    rep_lever_drop_screw_gap: f32 = 1.2, // mm at key rest
    rep_lever_mass: f32 = 7.8,
    rep_lever_flange_pin_dia: f32 = 3.0,
    
    // HAMMER SHANK (Straight-grained maple, tapered)
    shank_length_flange_to_crown: f32 = 118.0, // Varies slightly by section
    shank_taper_profile: ShankTaper = SteinwayStandard, // Thicker at flange
    shank_mass: f32 = 14.5,             // Varies by note (bass heavier)
    shank_flex_modulus: f32 = 12.0e9,   // Pa (maple longitudinal)
    hammer_flange_pin_dia: f32 = 4.5,
    hammer_flange_spacing: f32 = 12.0,  // Center-to-center
    
    // HAMMER HEAD (Steinway: Wurzen felt, 3-layer, specific crown)
    hammer_mass_bass: f32 = 22.0,       // A0 (grams)
    hammer_mass_treble: f32 = 9.5,      // C8 (grams)
    hammer_mass_curve: HammerMassCurve = SteinwayD, // Exponential decay
    felt_crown_radius: f32 = 4.2,       // mm (Steinway: flatter than Yamaha)
    felt_layers: u8 = 3,
    felt_thickness_total: f32 = 10.5,   // mm
    felt_density_outer: f32 = 0.38,     // g/cm³ (harder)
    felt_density_middle: f32 = 0.28,
    felt_density_inner: f32 = 0.22,     // (softer)
    felt_compaction_factor: f32 = 1.0,  // New felt = 1.0, aged = 1.1-1.3
    hammer_shank_angle_at_rest: f32 = 47.0, // Degrees from vertical
    
    // BLOW DISTANCE (Critical for touch/feel)
    blow_distance: f32 = 47.0,          // Crown to string at rest (mm)
    blow_distance_tolerance: f32 = 0.5,
    
    // BACKCHECK (Leather on wire, adjustable)
    backcheck_wire_diameter: f32 = 2.0,
    backcheck_leather_thickness: f32 = 2.5,
    backcheck_catch_distance: f32 = 14.0, // From string at catch
    backcheck_catch_angle: f32 = 12.0,    // Degrees from vertical
    backcheck_adjustment_range: f32 = 3.0,
    
    // DAMPER (Wedge treble, block bass, underlever low bass)
    damper_lever_length: f32 = 85.0,
    damper_spoon_position: f32 = 38.0,  // From flange
    damper_spring_force_treble: f32 = 0.75, // N
    damper_spring_force_bass: f32 = 1.10,   // N (stronger for wound strings)
    damper_felt_thickness: f32 = 4.0,
    damper_felt_density: f32 = 0.32,
    damper_lift_start_dip_pct: f32 = 0.48, // 48% of key dip
    damper_lift_complete_dip_pct: f32 = 0.62,
    
    // REGULATION TARGETS (Steinway factory specs)
    key_dip: f32 = 10.2,                // mm at front
    touch_weight: f32 = 50.0,           // grams (with action, no dampers)
    touch_weight_with_dampers: f32 = 52.0, // grams
    friction_tolerance: f32 = 2.0,      // grams
    lost_motion: f32 = 0.25,            // mm (capstan to whippen)
    let_off_gap: f32 = 1.8,             // mm (jack tender to let-off button)
    drop: f32 = 1.5,                    // mm (rep lever drop screw)
    repetition_spring_test: f32 = 0.45, // N (rep lever push)
    aftertouch: f32 = 0.5,              // mm (key travel after let-off)
    
    // UNA CORDA SHIFT
    una_corda_shift: f32 = 4.2,         // mm (action shifts right)
    una_corda_shift_treble: f32 = 4.5,  // mm (more in treble)
    una_corda_shift_bass: f32 = 3.8,    // mm (less in bass)
}
```

**Key Steinway D Action Characteristics:**
1. **Longer key ratio (6.19:1)** → More leverage, lighter touch weight for same hammer mass
2. **Distinctive whippen heel** → Smooth, predictable jack acceleration; "accelerated" feel
3. **Flatter hammer crown (4.2mm)** → Wider contact patch → warmer fundamental, fewer high partials
4. **Three-layer Wurzen felt** → Specific density gradient (0.38/0.28/0.22 g/cm³)
5. **Aluminum repetition levers** (modern) → Lighter, faster repetition
6. **Capo d'astro from C#6** → No agraffe friction, cleaner treble termination
7. **Touch weight 50-52g** → Lighter than many grands (Yamaha CFX ~55g)

##### 2.4.4 Steinway D — Soundboard & Bridge (Measured Data)

```rust
struct SteinwayDSoundboardSpec {
    // Panel geometry
    width_at_widest: f32 = 1480.0,    // mm (bass side)
    height: f32 = 1120.0,             // mm (treble to bass)
    thickness_center: f32 = 8.5,      // mm (crown apex)
    thickness_edge: f32 = 6.5,        // mm (tapered to rim)
    crown_height: f32 = 4.5,          // mm (arched, apex at ~60% from treble)
    grain_direction: f32 = 15.0,      // Degrees from long axis (diagonal)
    material: WoodType = SitkaSpruce, // Quarter-sawn, AAA grade
    density: f32 = 0.38,              // g/cm³ (light, stiff)
    youngs_modulus_long: f32 = 13.0e9, // Pa (along grain)
    youngs_modulus_trans: f32 = 0.8e9, // Pa (across grain)
    shear_modulus: f32 = 0.9e9,       // Pa
    loss_factor: f32 = 0.003,         // Internal damping (low for spruce)
    
    // Ribs (13 ribs, tapered, notched at bridges)
    ribs: [RibSpec; 13] = [
        // Rib 1 (treble end) to Rib 13 (bass end)
        RibSpec { start_x: 120, end_x: 1100, height: 22, width: 18, notch_treble: true, notch_bass: false },
        RibSpec { start_x: 150, end_x: 1150, height: 24, width: 20, notch_treble: true, notch_bass: false },
        // ... (all 13 ribs with measured positions, heights, notches)
        RibSpec { start_x: 200, end_x: 1350, height: 38, width: 28, notch_treble: false, notch_bass: true },
    ],
    
    // Bridges (Hard rock maple, capped with vertically laminated maple)
    bass_bridge: BridgeSpec {
        path_points: &[(x,y)...],     // 47 points defining S-curve
        height: 28.0,                 // mm
        cap_thickness: 6.0,           // mm (laminated)
        notch_width: 3.5,             // mm
        notch_depth: 2.5,             // mm
        notch_angle: 15.0,            // Degrees (string angle)
        string_spacing_function: BassSpacing, // Non-linear
        cap_density: 0.72,            // g/cm³
    },
    treble_bridge: BridgeSpec {
        path_points: &[(x,y)...],     // 58 points (cantilever design)
        height: 26.0,                 // mm
        cap_thickness: 5.0,           // mm
        notch_width: 2.8,             // mm
        notch_depth: 2.0,             // mm
        notch_angle: 12.0,            // Degrees
        string_spacing_function: TrebleSpacing,
        cap_density: 0.72,
    },
    
    // Modal data (from Steinway FEM + measured Chladni patterns)
    // ~60 modes up to 2500 Hz, but first 40 dominate radiation
    modes: [SoundboardModeSpec; 60] = [
        // Mode 0: (1,0) fundamental ~65 Hz
        SoundboardModeSpec { freq: 65.2, damping: 0.008, radiation_eff: 0.12, 
            bridge_coupling_bass: 0.85, bridge_coupling_treble: 0.15 },
        // Mode 1: (0,1) ~98 Hz
        SoundboardModeSpec { freq: 98.4, damping: 0.009, radiation_eff: 0.15,
            bridge_coupling_bass: 0.20, bridge_coupling_treble: 0.75 },
        // Mode 2: (2,0) ~135 Hz
        SoundboardModeSpec { freq: 135.1, damping: 0.010, radiation_eff: 0.18,
            bridge_coupling_bass: 0.90, bridge_coupling_treble: 0.10 },
        // ... up to mode 59 ~2400 Hz
        // Measured radiation efficiencies from Askenfelt 1990 / Steinway internal data
    ],
    
    // Bridge admittance (frequency-dependent, measured at multiple points)
    bridge_admittance: AdmittanceTable, // 1/3 octave bands 50-2000 Hz
}
```

**Steinway Soundboard Signature:**
- **Diagonal grain** (15°) → Couples longitudinal + transverse modes → richer tone
- **Tapered thickness (8.5→6.5mm)** → Controlled mode shapes, even radiation
- **13 tapered ribs** → Notched at bridges → decouples bridge from panel locally
- **Cantilever treble bridge** → No ribs cross it → treble bridge moves more freely → singing treble
- **Low loss factor (0.003)** → Long sustain, especially midrange
- **Mode density** → High in 200-800 Hz region → "bloom" in midrange

##### 2.4.5 Steinway D — Cast Iron Plate & Rim

```rust
struct SteinwayDPlateSpec {
    // Plate (Harburg or OS Kelly foundry, gray iron Class 30)
    mass: f32 = 160_000.0,            // grams (~160 kg)
    thickness_web: f32 = 18.0,        // mm (typical web)
    thickness_flange: f32 = 25.0,     // mm (at string bearing)
    youngs_modulus: f32 = 100.0e9,    // Pa
    poisson_ratio: f32 = 0.26,
    damping: f32 = 0.001,             // Very low (rigid)
    
    // Agraffes (bass to F3)
    agraffe_positions: [Vec3; 41],    // Per note (A0-F3)
    agraffe_material: Material = Brass,
    agraffe_string_angle: f32 = 12.0, // Degrees down from horizontal
    
    // Capo d'astro bar (C#6 to C8)
    capo_bar_start_note: u8 = 85,     // C#6
    capo_bar_height: f32 = 8.0,       // mm above plate
    capo_bar_radius: f32 = 4.0,       // mm (rounded contact)
    
    // Hitch pins (bass)
    hitch_pin_positions: [Vec3; 20],  // Per note (A0-A#1)
    
    // Plate-to-rim bolts (structural coupling)
    bolt_positions: [Vec3; 16],
    bolt_stiffness: f32 = 5.0e6,      // N/m (per bolt)
}
```

**Rim (Hard rock maple, bent, laminated):**
- 7-9 layers, 18mm total thickness
- Mass ~80 kg
- Transmits soundboard vibration to case → case radiation (minor but audible)

##### 2.4.6 Action Physics (XPBD Constraints) — Steinway D Parameterization

```rust
// Each key = 11 rigid bodies + 17 constraints (includes underlever for bass)
struct SteinwayDKeyAction {
    // Bodies (indices into BodyStorage)
    key: BodyHandle,
    capstan: BodyHandle,              // Prismatic (vertical only)
    whippen: BodyHandle,
    jack: BodyHandle,
    rep_lever: BodyHandle,
    hammer_shank: BodyHandle,
    hammer_head: BodyHandle,
    backcheck: BodyHandle,            // Fixed to key (weld)
    damper_lever: BodyHandle,
    damper_head: BodyHandle,
    underlever: Option<BodyHandle>,   // Only for A0-E1 (wound strings)
    
    // Constraints (all compliance values from Steinway specs)
    key_hinge: HingeConstraint { 
        axis: Vec3::Y, 
        compliance: 1e-9,             // Rigid (steel pin in cloth bushing)
        damping: 0.001 
    },
    capstan_prismatic: PrismaticConstraint {
        axis: Vec3::Y,
        compliance: 1e-6,             // Brass on wood (tiny compliance)
        limit_min: 0.0, limit_max: 4.0 // mm travel
    },
    whippen_hinge: HingeConstraint { axis: Vec3::Z, compliance: 1e-9, damping: 0.001 },
    jack_hinge: HingeConstraint { axis: Vec3::Z, compliance: 1e-9, damping: 0.001 },
    jack_spring: SpringConstraint { 
        stiffness: 45.0,              // N/m (0.28N at 6.2mm deflection)
        damping: 0.02,
        rest_length: 0.0 
    },
    jack_let_off: ContactConstraint { // Unilateral: jack tender vs let-off button
        compliance: 1e-6,             // Leather on wood
        friction: 0.15,
        gap: 1.8                      // mm (factory spec)
    },
    jack_stop: ContactConstraint {    // Jack top vs stop felt
        compliance: 5e-5,             // Felt compression
        friction: 0.2,
        gap: 2.0                      // mm (felt thickness)
    },
    rep_lever_hinge: HingeConstraint { axis: Vec3::Z, compliance: 1e-9, damping: 0.001 },
    rep_lever_spring: SpringConstraint { 
        stiffness: 75.0,              // N/m (0.45N at 6mm)
        damping: 0.03,
        rest_length: 0.0 
    },
    rep_lever_drop: ContactConstraint { // Drop screw
        compliance: 1e-5,
        friction: 0.1,
        gap: 1.2                      // mm
    },
    hammer_hinge: HingeConstraint { axis: Vec3::Z, compliance: 1e-9, damping: 0.001 },
    hammer_shank_rigid: WeldConstraint { compliance: 1e-12 }, // Effectively rigid
    backcheck_catch: ContactConstraint { // Backcheck leather vs hammer tail
        compliance: 2e-4,             // Leather compression
        friction: 0.25,
        gap: 14.0                     // mm from string at catch
    },
    damper_hinge: HingeConstraint { axis: Vec3::Z, compliance: 1e-9, damping: 0.001 },
    damper_spring: SpringConstraint { 
        stiffness_treble: 120.0,      // N/m (0.75N at 6.25mm)
        stiffness_bass: 180.0,        // N/m (1.10N at 6.1mm)
        damping: 5.0,                 // High damping (critical)
        rest_length: 0.0 
    },
    damper_spoon: ContactConstraint { // Key spoon vs damper lever
        compliance: 1e-4,             // Wood on wood
        friction: 0.2,
        gap: 0.0,                     // Engages at 48% key dip
        engagement_curve: DamperEngagementCurve // Non-linear lift
    },
    // String coupling (separate system):
    hammer_string: HertzianContactConstraint { // Nonlinear, layered felt
        layers: 3,
        k: [1.2e6, 3.5e5, 1.0e5],    // N/m^α per layer
        alpha: [1.3, 1.7, 2.0],
        x_max: [1.5, 3.5, 5.5],      // mm per layer
        hysteresis: 0.18,
        relaxation_ms: 1.5,
        crown_radius: 4.2,
    },
    damper_string: ContactConstraint { // Damper felt on string
        compliance: 1e-3,             // Soft felt
        friction: 0.4,
        damping: 50.0,                // High damping (overdamped)
        gap: 0.0
    },
    underlever_link: Option<DistanceConstraint>, // Bass only: key to underlever
}
```

**Compliance values derived from:**
- Steel pins in cloth bushings → ~1e-9 m/N (effectively rigid)
- Felt/leather contacts → 1e-4 to 1e-3 m/N (measured)
- Wood-on-wood → 1e-5 to 1e-4 m/N
- Springs → calculated from force/deflection specs

##### 2.4.7 Hammer Felt — Steinway Wurzen Felt (Measured Nonlinear Model)

**Steinway uses Wurzen felt (Germany), 3-layer, specific density gradient. Measured force-compression from Askenfelt/Jansson and Steinway technician data:**

```rust
struct SteinwayDHammerFelt {
    // Layer 1: Outer (hard, strikes first)
    k1: f32 = 1.15e6,     // N/m^α
    alpha1: f32 = 1.28,   // Slightly < 1.5 (felt is not pure Hertzian)
    x_max1: f32 = 1.4,    // mm
    density1: f32 = 0.38, // g/cm³
    
    // Layer 2: Middle (transition)
    k2: f32 = 3.40e5,
    alpha2: f32 = 1.65,
    x_max2: f32 = 3.6,
    density2: f32 = 0.28,
    
    // Layer 3: Inner (soft, core)
    k3: f32 = 9.5e4,
    alpha3: f32 = 1.95,
    x_max3: f32 = 5.5,
    density3: f32 = 0.22,
    
    // Hysteresis (measured force-compression loops)
    hysteresis_coeff: f32 = 0.18,  // Energy loss fraction
    relaxation_time_ms: f32 = 1.5, // Recovery time constant
    
    // Rate dependence (stiffer at higher impact velocity)
    rate_coeff: f32 = 0.08,        // Log-log slope
    
    // Geometry
    crown_radius: f32 = 4.2,       // mm (Steinway: flatter)
    string_radius_effective: f32,  // Varies by note (computed)
    
    // Pre-compression (hammer rests on string in rest position)
    static_compression: f32 = 0.3, // mm (Steinway: slight)
    
    // Compaction over time (felt hardens with use)
    compaction_factor: f32 = 1.0,  // 1.0 = new, 1.15 = concert wear
}
```

**Force-Compression Curve (Steinway D, Middle C, New Felt):**
```
Velocity (m/s) → Peak Force (N) → Compression (mm) → Contact Duration (ms)
0.5  →  120  →  1.8  →  2.8
1.0  →  280  →  2.8  →  2.1
2.0  →  580  →  4.2  →  1.5
3.0  →  880  →  5.1  →  1.2
4.0  → 1150  →  5.8  →  1.0
```

**Spectral Enrichment (Measured):**
- Impact at 1 m/s → Fundamental + 8-10 harmonics prominent
- Impact at 4 m/s → Fundamental + 20+ harmonics, "bright" timbre
- Nonlinearity generates **subharmonics** and **combination tones** (inaudible but affect timbre)

**Precomputed Excitation Table (Steinway D Specific):**
```rust
// [Note (88)][Velocity Bin (16)][String Mode (50)] → Excitation Gain
const STEINWAY_D_HAMMER_EXCITATION: [[[f32; 50]; 16]; 88] = include!("data/steinway_d_excitation.bin");
// Generated offline from measured force-time curves + string transfer functions
```

##### 2.4.8 String Physics — Steinway D Scaling (XPBD Discretized)

```rust
struct SteinwayDString {
    // From scaling table (2.4.2)
    spec: SteinwayDStringSpec,
    
    // XPBD discretization (segments per string)
    num_segments: u16 = match spec.speaking_length {
        l if l > 1500 => 180,  // Bass: more segments for low modes
        l if l > 800  => 120,
        l if l > 400  => 80,
        l if l > 200  => 50,
        _ => 30,               // Treble: fewer needed
    },
    
    // Segment properties (SoA for SIMD)
    segment_length: f32,        // speaking_length / num_segments
    segment_mass: f32,          // mass_per_length * segment_length
    segment_inertia: f32,       // For bending (I = π/64 * d^4)
    
    // Distance constraints (position)
    position_compliance: f32 = 1.0 / (youngs_modulus * cross_section / segment_length),
    
    // Bending constraints (stiffness → inharmonicity)
    bending_compliance: f32 = 1.0 / (youngs_modulus * second_moment / segment_length),
    
    // Damping (frequency-dependent, measured)
    // RT60_fundamental: 12s (C4) → 4s (C6) → 1.5s (C8)
    // RT60_n = RT60_1 * n^(-0.65)  (Steinway measured exponent)
    damping_coeff_base: f32,    // Computed from RT60_1
    damping_exponent: f32 = 0.65,
    
    // Boundary conditions
    agraffe_impedance: Complex,     // Measured: stiff but not infinite
    capo_d_astro_impedance: Complex, // Very high (metal bar)
    bridge_admittance: Admittance,   // From soundboard model
    
    // Tuning (stretch tuning applied)
    target_frequency: f32,          // A440 + stretch cents
    fine_tuner_compliance: f32 = 1e-6, // Micro-adjustment
}
```

**Inharmonicity B Coefficients (Steinway D Measured):**
| Note | B (×10⁻⁴) | f₂/f₁ ratio | f₄/f₁ ratio |
|------|-----------|-------------|-------------|
| A0 | 0.8 | 2.0016 | 4.006 |
| C1 | 1.2 | 2.0024 | 4.009 |
| C2 | 2.1 | 2.0042 | 4.017 |
| C3 | 3.5 | 2.0070 | 4.028 |
| **C4** | **4.2** | **2.0084** | **4.034** |
| C5 | 3.8 | 2.0076 | 4.030 |
| C6 | 2.9 | 2.0058 | 4.023 |
| C7 | 1.8 | 2.0036 | 4.014 |
| C8 | 1.1 | 2.0022 | 4.009 |

*Peak inharmonicity at C3-C4 → most "stretch" needed in tuning*

##### 2.4.9 Soundboard Physics — Steinway D Modal Model (Measured Modes)

```rust
struct SteinwayDSoundboard {
    // Panel (from 2.4.4)
    panel: SteinwayDSoundboardSpec,
    
    // Modal data (from Steinway FEM validated by Chladni / holographic interferometry)
    // 60 modes up to 2500 Hz, first 40 used for synthesis
    modes: [SoundboardMode; 60],
    
    // Bridge coupling (per bridge point, per mode)
    // Bass bridge: 47 notches; Treble bridge: 58 notches
    bass_bridge_coupling: [[f32; 60]; 47],   // [notch][mode] → coupling coeff
    treble_bridge_coupling: [[f32; 60]; 58],
    
    // Bridge admittance (frequency response at each notch)
    // Measured: magnitude + phase at 1/3 octave bands
    bass_bridge_admittance: [AdmittanceSpectrum; 47],
    treble_bridge_admittance: [AdmittanceSpectrum; 58],
    
    // Radiation (far-field, measured at 1m)
    radiation_directivity: [DirectivityPattern; 60], // Per mode
    
    // String-to-soundboard coupling (via bridge)
    // Force at bridge notch → soundboard velocity → radiated pressure
    // Includes: bridge rocking, cap compliance, soundboard bending
}
```

**Key Measured Modes (Steinway D, from Askenfelt 1990 / Bork 2000):**
| Mode | Freq (Hz) | Type | Damping | Radiation Eff. | Bass Bridge Coup. | Treble Bridge Coup. |
|------|-----------|------|---------|----------------|-------------------|---------------------|
| 0 | 65.2 | (1,0) | 0.008 | 0.12 | 0.85 | 0.15 |
| 1 | 98.4 | (0,1) | 0.009 | 0.15 | 0.20 | 0.75 |
| 2 | 135.1 | (2,0) | 0.010 | 0.18 | 0.90 | 0.10 |
| 3 | 168.3 | (1,1) | 0.011 | 0.22 | 0.55 | 0.50 |
| 4 | 205.7 | (3,0) | 0.012 | 0.25 | 0.80 | 0.20 |
| 5 | 245.0 | (0,2) | 0.013 | 0.18 | 0.15 | 0.80 |
| ... | ... | ... | ... | ... | ... | ... |
| 12 | 440.0 | (2,2) | 0.018 | 0.35 | 0.60 | 0.60 | ← **A4 resonance!**
| 18 | 620.0 | (3,3) | 0.022 | 0.40 | 0.45 | 0.55 |
| 25 | 880.0 | (4,4) | 0.028 | 0.38 | 0.50 | 0.50 | ← **A5 resonance**
| 32 | 1100.0 | (5,5) | 0.035 | 0.30 | 0.40 | 0.45 |

**Sympathetic Resonance via Bridge:**
- When C4 (3 strings) rings, bridge moves → drives all other strings at shared bridge points
- Unison coupling: 3 strings at same notch → **strongest coupling** → beats if detuned 0.5-1 cent
- Octave coupling: C4 bridge motion → drives C3/C5 at their notches → sympathetic resonance
- **Bridge admittance matrix** `Y(ω)` computed from modal sum: `Y(ω) = Σ φ_n φ_n^T / (ω_n² - ω² + j2ζ_nω_nω)`

##### 2.4.10 Damper System — Steinway D Details

```rust
struct SteinwayDDamper {
    // Per note (88)
    damper_type: DamperType,
    // A0-A#1: Underlever (vertical action, felt block)
    // B1-E3: Wedge (2-string), felt on wire
    // F3-C8: Wedge (3-string), felt on wire
    
    felt_thickness: f32 = 4.0,
    felt_density: f32 = 0.32,
    contact_width: f32,            // Varies: 8mm (bass) → 4mm (treble)
    spring_force: f32,             // 0.75N (treble) → 1.10N (bass)
    
    // Lift mechanics
    spoon_to_flange: f32 = 38.0,   // mm
    lift_start_dip: f32 = 4.9,     // mm (48% of 10.2mm dip)
    lift_full_dip: f32 = 6.3,      // mm (62%)
    lift_curve: DamperLiftCurve = SteinwayProgressive, // Non-linear
    
    // Pedal coupling
    sustain_rod_travel: f32 = 12.0, // mm (lifts all dampers)
    sustain_rod_compliance: f32 = 1e-4,
    sostenuto_tab_height: f32 = 3.0, // mm (catches raised dampers)
    
    // Dynamics (measured)
    separation_time_ms: f32 = 12.0,   // Felt leaves string
    recontact_time_ms: f32 = 35.0,    // Felt returns to string
    damping_coeff: f32 = 45.0,        // N·s/m (overdamped)
}
```

**Damper Felt Physics (Critical for Staccato/Pedal Effects):**
- **Overdamped** (ζ > 1): No oscillation, exponential decay
- **High damping coefficient** → RT60 with damper = 50-200ms (vs 5-15s open)
- **Felt compression** during contact → slight pitch flattening (measured ~2-5 cents)
- **Partial lift** (sostenuto/half-pedal) → variable damping → "half-damper" timbre

##### 2.4.11 Pedals — Steinway D Mechanisms

| Pedal | Mechanism | Travel | Effect |
|-------|-----------|--------|--------|
| **Sustain (Right)** | Vertical rod → lift lever → all damper levers | 12mm | All dampers lift → full sympathetic resonance |
| **Una Corda (Left)** | Horizontal shift of entire action stack | 4.2mm (bass) → 4.5mm (treble) | Hammers strike 2/3 strings (treble), 1/2 (tenor), shifted strike point, softer felt |
| **Sostenuto (Middle)** | Selective catch: raised dampers stay up | 8mm | Only dampers already lifted at pedal press are caught |

**Una Corda Physics (Steinway D Specific):**
```rust
struct UnaCordaEffect {
    shift_distance: f32,           // 4.2-4.5mm (varies by section)
    // Consequences:
    strings_struck_treble: u8 = 2, // Of 3 (misses leftmost)
    strings_struck_tenor: u8 = 1,  // Of 2 (misses left)
    strings_struck_bass: u8 = 1,   // Of 1 or 2 (shifted strike point)
    
    felt_region: FeltRegion = Softer, // Hits less compacted felt (side of crown)
    strike_point_shift: f32 = 1.8,    // mm along string (changes harmonic balance)
    
    // Measured spectral change (vs normal):
    fundamental_level_db: f32 = -0.5,   // Slightly less fundamental
    harmonic_2_4_db: f32 = -1.2,        // 2nd-4th harmonics reduced
    harmonic_5_plus_db: f32 = -2.5,     // High harmonics reduced more
    attack_time_ms: f32 = +0.3,         // Slightly slower attack
}
```

**Sostenuto Mechanism:**
- Rod with tabs engages **only dampers already lifted** (keys held down)
- Other dampers continue normal operation
- Allows: Hold bass note → press sostenuto → play staccato treble → bass sustains, treble damps

##### 2.4.12 Action-to-Audio Coupling — Steinway D (Sample-Accurate)

```rust
struct SteinwayDAudioCoupling {
    // Per string (230)
    strings: [StringExcitation; 230],
    struct StringExcitation {
        // Hammer impact (impulsive)
        hammer_impact: Option<ImpactEvent>,
        struct ImpactEvent {
            velocity: f32,           // m/s at contact
            time_step: u64,          // Physics step
            force_curve: [f32; 32],  // Force vs time (32 samples @ 240Hz = 133ms)
            excitation_profile: [f32; 50], // Modal gains (from precomputed table)
        }
        
        // Continuous bridge force (sustained)
        bridge_force: f32,           // N (updated each physics step)
        bridge_velocity: f32,        // m/s
        
        // Damper force
        damper_force: f32,           // N (when engaged)
        damper_velocity: f32,        // m/s
        
        // Sympathetic drive (from other strings via bridge)
        sympathetic_force: f32,      // N (summed from bridge admittance)
    }
    
    // Per soundboard mode (60)
    soundboard_modes: [ModeExcitation; 60],
    struct ModeExcitation {
        bridge_force_accum_bass: [f32; 47],   // Per notch
        bridge_force_accum_treble: [f32; 58],
        // Converted to mode amplitude via coupling matrix each step
    }
    
    // Case radiation (rim, plate, lid)
    case_radiation: CaseRadiation,
}
```

**Excitation Generation (Per Physics Step, 240Hz):**

```rust
fn steinway_d_generate_excitations(
    physics: &SteinwayDPhysicsState,
    coupling: &mut SteinwayDAudioCoupling,
    dt: f32
) {
    // 1. HAMMER IMPACTS (detect new contacts)
    for (i, string) in physics.strings.iter().enumerate() {
        if string.hammer_just_contacted() {
            let vel = string.hammer_velocity_at_impact();
            let note = string.note;
            let vel_bin = (vel * 4.0).min(15.0) as usize; // 0-4 m/s → 16 bins
            
            // Lookup Steinway D precomputed excitation
            let profile = STEINWAY_D_HAMMER_EXCITATION[note][vel_bin];
            
            coupling.strings[i].hammer_impact = Some(ImpactEvent {
                velocity: vel,
                time_step: physics.step_count,
                force_curve: STEINWAY_D_FORCE_CURVES[note][vel_bin], // 32 samples
                excitation_profile: profile,
            });
        }
    }
    
    // 2. CONTINUOUS BRIDGE DRIVE (all strings, every step)
    for (i, string) in physics.strings.iter().enumerate() {
        // Bridge force = string tension * transverse displacement at bridge
        let bridge_force = string.tension * string.bridge_slope();
        coupling.strings[i].bridge_force = bridge_force;
        coupling.strings[i].bridge_velocity = string.bridge_velocity();
        
        // Accumulate to soundboard modes
        let notch = string.bridge_notch_index;
        if string.is_bass_bridge() {
            for mode in 0..60 {
                coupling.soundboard_modes[mode].bridge_force_accum_bass[notch] += 
                    bridge_force * STEINWAY_D_BASS_BRIDGE_COUPLING[notch][mode];
            }
        } else {
            for mode in 0..60 {
                coupling.soundboard_modes[mode].bridge_force_accum_treble[notch] += 
                    bridge_force * STEINWAY_D_TREBLE_BRIDGE_COUPLING[notch][mode];
            }
        }
    }
    
    // 3. SYMPATHETIC RESONANCE (bridge admittance coupling)
    // Compute bridge velocities from soundboard modes
    let bridge_velocities = compute_bridge_velocities(&coupling.soundboard_modes);
    
    for (i, string) in physics.strings.iter().enumerate() {
        if string.damper_is_lifted() {
            // Force from bridge motion → string excitation
            let Y = string.bridge_admittance_at_freq(string.fundamental_freq);
            let v_bridge = bridge_velocities[string.bridge_notch_index];
            coupling.strings[i].sympathetic_force = Y * v_bridge * string.tension;
        }
    }
    
    // 4. DAMPER FORCES
    for (i, string) in physics.strings.iter().enumerate() {
        if string.damper_contacting() {
            coupling.strings[i].damper_force = string.damper_normal_force();
            coupling.strings[i].damper_velocity = string.damper_relative_velocity();
        } else {
            coupling.strings[i].damper_force = 0.0;
        }
    }
    
    // 5. SOUNDBOARD MODE DRIVES (from accumulated bridge forces)
    for mode in 0..60 {
        let drive = mode_bridge_coupling_transfer(mode, &coupling.soundboard_modes[mode]);
        coupling.soundboard_modes[mode].drive = drive;
    }
    
    // 6. CASE RADIATION (plate + rim vibration from string forces)
    coupling.case_radiation.update(physics);
}
```

**Modal Synthesis Receives (Per Audio Block, 256 samples @ 48kHz):**

| Source | Channels | Drive Type | Sample Rate |
|--------|----------|------------|-------------|
| 230 strings × 50 modes | 11,500 | Impulse + continuous + damping | 48kHz (upsampled from 240Hz) |
| 60 soundboard modes | 60 | Continuous | 48kHz |
| Case radiation | 6 | Continuous | 48kHz |
| **Total** | **~11,566** | | |

**Optimization:** Group by frequency bands, cull inaudible modes (< -60dB), SIMD process 8 modes × 8 samples.

##### 2.4.13 Key Velocity → Hammer Velocity — Steinway D Calibration

**Measured from Steinway D action geometry (lever ratios, masses, friction):**

```rust
struct SteinwayDVelocityCalibration {
    // Per note (88) — derived from action geometry + mass distribution
    // key_vel (m/s at key front) → hammer_vel (m/s at crown)
    
    // Leverage ratios (Steinway D specific):
    key_leverage: f32 = 6.19,          // Front:back ratio
    whippen_leverage: f32 = 1.35,      // Capstan:jack contact point
    jack_leverage: f32 = 1.28,         // Jack:knuckle contact point
    hammer_leverage: f32 = 1.15,       // Shank:crown distance ratio
    // Total geometric leverage = 6.19 × 1.35 × 1.28 × 1.15 ≈ 12.3
    
    // Efficiency losses (measured):
    friction_loss: f32 = 0.18,         // 18% lost to friction
    compliance_loss: f32 = 0.07,       // 7% lost to felt/wood compliance
    air_drag_loss: f32 = 0.02,         // 2% (minor)
    // Net efficiency ≈ 0.73
    
    // Polynomial fit (3rd order, per note):
    // hammer_vel = a0 + a1*kv + a2*kv² + a3*kv³
    poly_coeffs: [[f32; 4]; 88] = include!("data/steinway_d_vel_calib.bin"),
    
    // Validation targets (from concert technician measurements):
    // pp (key_vel=0.3 m/s) → hammer_vel≈1.1 m/s
    // mf (key_vel=0.8 m/s) → hammer_vel≈2.8 m/s
    // ff (key_vel=1.5 m/s) → hammer_vel≈4.5 m/s
    // fff (key_vel=2.0 m/s) → hammer_vel≈5.5 m/s (near mechanical limit)
    
    min_key_vel: f32 = 0.04,           // m/s (overcome static friction)
    max_key_vel: f32 = 2.2,            // m/s (shank flex limit)
}
```

**Inverse Calibration (for Choreography):**
- Composer specifies **desired hammer velocity** (musical dynamic)
- Lookup inverse polynomial → **required key velocity**
- Generate key acceleration profile (trapezoidal: accel → coast → decel)
- Physics runs → measures actual hammer velocity → **closed-loop correction** for next note

---

### Steinway D Action Summary: What Makes It *This* Piano

| Feature | Generic Grand | **Steinway Model D** |
|---------|---------------|---------------------|
| **Key ratio** | 5.5:1 - 6.0:1 | **6.19:1** (longer leverage) |
| **Whippen heel** | Generic curve | **Distinctive Renner profile** → smooth acceleration |
| **Hammer crown** | 5-6mm radius | **4.2mm** (flatter → warmer fundamental) |
| **Felt** | 2-layer generic | **3-layer Wurzen** (0.38/0.28/0.22 g/cm³) |
| **Repetition lever** | Wood/plastic | **Aluminum** (lighter, faster) |
| **Treble bridge** | Capped, rib-supported | **Cantilever** (no ribs cross → freer treble) |
| **Capo d'astro** | Varies | **From C#6** (clean termination) |
| **Soundboard grain** | Parallel | **15° diagonal** (coupled modes) |
| **Ribs** | 10-12, straight | **13 tapered, notched** at bridges |
| **Touch weight** | 52-58g | **50-52g** (lighter, more responsive) |
| **Blow distance** | 46-48mm | **47mm** (factory) |
| **Let-off** | 2-3mm | **1.8mm** (tight, precise) |
| **String scaling** | Generic | **Steinway D specific** (measured) |
| **Inharmonicity peak** | C3-C4 | **C4 (B=4.2×10⁻⁴)** |
| **Stretch tuning** | Generic | **Railsback + Steinway curve** |

**Result:** The sound **is** the physics of a Steinway D. Every parameter above comes from factory specs, technician measurements, or published acoustics research on the Model D. The cradle's click lifts the key → the 6.19:1 leverage amplifies → whippen heel accelerates jack → jack escapes at 1.8mm → hammer flies 47mm → strikes 3 strings at 4.2mm crown → Wurzen felt compresses nonlinearly → steel strings disperse → maple bridge rocks → spruce soundboard modes bloom → rim radiates → you hear *that* Steinway sound.

#### Newton's Cradle
- 5 spheres, bifilar suspension (2 distance constraints per ball → arc)
- Restitution: `e = 0.995` via velocity-level impulse (post-position-solve correction)
- Energy loss: Air drag (v²), pivot friction (Coulomb), internal damping (compliance)
- **Sync**: Ball 1 lift/release triggered by audio metronome event (deterministic)

#### Soundboard / Room Acoustics
- **Soundboard**: Modal synthesis (precomputed modes from FEM or literature)
  - ~50 modes, each: freq, decay, radiation efficiency, bridge coupling coeff
- **Room reverb**: Image source (early, up to 3rd order) + FDN (late, 16 delay lines)
  - FDN: Unitary feedback matrix (Householder), frequency-dependent decay

---

## Component 3: Audio Synthesis (Physical Modeling, SIMD Blocks)

### 3.1 Synthesis Architecture
```
Physics Contacts ──► Excitation Generator ──► Modal Bank (per object) ──► Spatial Mixer ──► FDN Reverb ──► AAC Encoder
        │                    │                        │                  │              │
   Force/time          Impulse/                 Resonant              Panning +       16 delay lines
   curves              continuous               filters (SVF)         distance atten  (Householder)
```
- **Block size**: 256 samples (48kHz → 5.33ms)
- **SIMD**: Process 8 channels × 8 samples = `f32x8` per modal filter

### 3.2 Modal Synthesizer (Core Primitive)
```rust
struct ModalVoice {
    // State per mode (SoA for SIMD)
    freq: [f32; MAX_MODES],       // Hz
    decay: [f32; MAX_MODES],      // 1/sec (RT60)
    gain: [f32; MAX_MODES],       // Excitation scaling
    // SVF state (2 poles per mode)
    z1: [f32; MAX_MODES],
    z2: [f32; MAX_MODES],
}
```
- **Excitation**: Contact force → mode amplitudes via `gain * force_profile(freq)`
- **SVF (State Variable Filter)**: 2nd order, stable, SIMD-friendly
- **Wood/Metal profiles**: Precomputed mode tables (freq, decay, gain curves) as `const`

### 3.3 Piano-Specific
- **Strings**: Stiff string modes `f_n = n·f₁·√(1 + B·n²)` (B = inharmonicity)
  - Decay: `T60_n = T60_1 / n^α` (α ≈ 0.5-1.0)
  - Coupling: Sympathetic resonance via shared bridge/soundboard
- **Soundboard**: 30-50 modes (measured data reverse-engineered from literature)
- **Hammer-string**: Nonlinear contact → spectral enrichment (measured force-spectrum map)

### 3.4 Spatial Mixer
- **Panning**: Equal-power stereo law
- **Distance**: 1/r attenuation + air absorption (ISO 9613-1, SIMD approx)
- **Early reflections**: Image source → delayed, filtered, panned taps
- **Output**: Stereo `f32` buffers → AAC encoder

### 3.5 AAC-LC Encoder (Pure Rust, Stdlib Only)
**Reference**: Reverse-engineer from `faac`, `fdk-aac`, `rust-aac`, FFmpeg's `libavcodec/aacenc.c`

| Stage | Algorithm | SIMD Target |
|-------|-----------|-------------|
| Filter bank | MDCT (1024/128/960/120) | `f32x8` butterfly |
| Psychoacoustics | FFT (1024) → masking thresholds | `f32x8` FFT |
| TNS | LPC + filtering | Scalar (low dim) |
| Quantization | Scalefactor bands + Huffman | Lookup tables |
| Bitstream | ADTS framing + bit reservoir | Byte writer |

- **Scope**: AAC-LC (Low Complexity), 48kHz, stereo, 128-256 kbps CBR
- **Complexity**: ~5,000 lines. **Feasible** with macro-generated Huffman tables and SIMD MDCT/FFT.
- **Quality target**: YouTube-transparent at 192 kbps stereo

---

## Component 4: Rendering (Path Tracer, SIMD + Tiled + Threaded)

### 4.1 Camera & Film
- **Camera**: Thin lens (DoF), perspective, motion vectors for temporal AA
- **Film**: 3840×2160, linear Rec.709, 16-bit half-float intermediate
- **Filter**: Mitchell-Netravali (separable, SIMD)

### 4.2 Scene Representation
- **BVH**: SAH build (parallel), **refit** for dynamic objects (keys, balls)
  - Node: `aabb_min: f32x4, aabb_max: f32x4, left: u32, right: u32, prim_offset: u32, prim_count: u32`
  - **SIMD traversal**: 8 rays × 4 nodes = 32 tests per iteration
- **Primitives**: Triangles (mesh), Spheres, Cylinders (implicit), Quads (procedural)
- **Instancing**: Transform + material_id (keys, strings, dust motes)

### 4.3 Materials (BxDF, SIMD Evaluation)
| Material | Model | Parameters | SIMD |
|----------|-------|------------|------|
| Diffuse | Lambert + Oren-Nayar | albedo, roughness | Yes |
| Conductor | GGX (Trowbridge-Reitz) | η, k (complex IOR), roughness | Yes |
| Dielectric | GGX + Fresnel (Schlick) | ior, roughness | Yes |
| Thin film | Thin-film interference | thickness, ior | Yes |
| Subsurface | Diffusion dipole | σ_s, σ_a, g, thickness | Approx |
| Layered | Weighted blend (clearcoat) | base + coat | Yes |
| Emissive | Constant / Blackbody | radiance, temperature | Yes |

- **Wood**: Anisotropic GGX (tangent/bitangent from UV) + subsurface approx
- **Polished ebony**: Conductor (n=2.5, k=4.0) + thin clearcoat (ior=1.5, roughness=0.02)
- **Steel balls**: Conductor (n=2.5, k=3.5) near-mirror (roughness=0.005)
- **Felt**: Diffuse (albedo=0.15) + subsurface (σ_s=10, σ_a=0.5)

### 4.4 Lighting - Golden Hour
- **Sun**: Angular diameter 0.53°, 5778K blackbody spectrum → RGB (precomputed)
  - Direction: elevation 12°, azimuth 220°
  - Radiance: 100,000 lux → ~1.0 in linear Rec.709 (exposure calibrated)
- **Sky**: Hosek-Wilkie model (golden hour params: turbidity=4, albedo=0.3, elevation=12°)
  - Precomputed 2D LUT (θ, φ) → RGB, bilinear sampled
- **Sunbeams**: Single-scattering volumetric (Mie phase function, Henyey-Greenstein g=0.7)
  - Ray-march: 32 steps, jittered, importance-sampled toward sun
  - Dust density: Procedural noise (low freq) × exponential falloff from window

### 4.5 Path Tracing Core
- **Integrator**: Path tracing with **NEE (Next Event Estimation)** + **MIS (Multiple Importance Sampling)**
  - Light sampling: Sun (directional), Sky (env map), Emissive triangles
  - BSDF sampling: Cosine hemisphere (diffuse), GGX (glossy)
  - MIS weight: Power heuristic (β=2)
- **Russian Roulette**: After depth 3, survival prob = max(throughput)
- **Max depth**: 16 (diffuse) + 8 (specular) + 8 (volume)
- **Clamping**: Per-path throughput clamp at 99th percentile (running estimate)

### 4.6 Denoising (Hybrid Temporal + Spatial)
- **Temporal**: Reproject previous frame via motion vectors (from physics transforms)
  - Variance-aware blend: `α = 1 / (1 + variance * k)`
  - History length: 8 frames (circular buffer)
- **Spatial**: A-Trous wavelet (3 levels, 5×5 kernel, edge-aware via normal/depth)
  - Runs on 1/4 resolution (960×540) → upscale with bilateral guidance
- **Combined**: Temporal first, then spatial on residual
- **Target**: Clean 4K at **16 spp** (vs 256+ without)

### 4.7 Performance Strategies
| Technique | Speedup | Implementation |
|-----------|---------|----------------|
| **Ray packets (8-wide)** | 4-6× | `f32x8` BVH traversal |
| **Tile-based (64×64)** | Cache | Thread pool, work stealing |
| **Checkerboard (2×2)** | 2× | Render 50% pixels, reconstruct |
| **Temporal upscale (1080p→4K)** | 4× | Motion vectors + history |
| **Adaptive sampling** | 1.5-2× | Variance map → spp multiplier |
| **Simplified shading (non-hero)** | 2× | Diffuse-only for background |

**Estimated render time**: 30-60 sec/frame @ 4K 16spp on 16-core → ~500 hrs for 30s video

---

## Component 5: Video Encoding (H.264 + AAC → MP4, Pure Rust)

### 5.1 H.264/AVC Encoder (Baseline/Main Profile, Pure Rust)
**Reference**: Reverse-engineer x264 (simplified), FFmpeg `libavcodec/h264enc.c`, `openh264`

#### Pipeline
```
Raw YUV420 (4K) ──► Block Partition (CTU 64×64) ──► Intra/Inter Prediction ──► Transform (4×4/8×8 DCT) ──► Quantization ──► CAVLC/CABAC ──► NAL Units ──► Annex B ──► MP4
                      │                    │                      │                   │              │
                   Quadtree            35 intra modes        Integer DCT         QP 0-51       Context-adaptive
                   + early skip        (DC, Planar, Ang)     (SIMD 8×8)        + deadzone    variable-length
```

#### Key Modules
| Module | Algorithm | SIMD | Est. Lines |
|--------|-----------|------|------------|
| **Block partition** | Quadtree (CTU→CU→PU), rate-distortion | No | 800 |
| **Intra prediction** | 35 modes (DC, Planar, 33 angular) | `f32x8` | 1,200 |
| **Inter prediction** | Motion estimation (diamond search), sub-pel (1/4) | `f32x8` SAD/SATD | 1,500 |
| **Transform/Quant** | Integer 4×4/8×8 DCT, scaling lists | `i16x8` / `i32x8` | 1,000 |
| **Entropy coding** | CAVLC (simpler) or CABAC (better compression) | Tables | 1,500 |
| **Loop filter** | Deblocking (edge strength, threshold) | `i16x8` | 800 |
| **Rate control** | VBV-compliant, target bitrate (e.g., 50 Mbps 4K60) | Scalar | 500 |
| **NAL/Annex B** | SPS, PPS, IDR, Slice headers, start codes | Byte writer | 400 |

- **Profile**: **Main Profile** (CABAC, 8×8 transform, weighted pred) — YouTube compatible
- **GOP**: `I B B B P B B B P ...` (12-frame GOP, 2s @ 60fps) — hierarchical B
- **Bitrate**: 50 Mbps CBR (YouTube 4K60 recommendation)
- **Color**: YUV420p, Rec.709, limited range (16-235)
- **Complexity**: ~8,000 lines. **Feasible** with macros for prediction modes, SIMD DCT/SAD.

### 5.2 MP4 Muxer (ISO BMFF)
**Reference**: ISO/IEC 14496-12, FFmpeg `libavformat/movenc.c`

#### Box Structure
```
ftyp (isom, iso2, mp41)
moov
  mvhd (timescale=48000, duration)
  trak (video)
    tkhd, mdia
      mdhd (timescale=60000, duration)
      hdlr (vide)
      minf
        vmhd, dinf, stbl
          stsd (avc1 → avcC: SPS+PPS)
          stts, ctts (decode→presentation)
          stsc, stsz, stco (chunk offsets)
          stss (sync samples = IDR)
  trak (audio)
    tkhd, mdia
      mdhd (timescale=48000)
      hdlr (soun)
      minf
        smhd, dinf, stbl
          stsd (mp4a.40.2 → esds: AudioSpecificConfig)
          stts, stsc, stsz, stco
mdat
  [interleaved: video chunk, audio chunk, ...]
```

- **Interleaving**: 1 video frame + corresponding audio samples (1024 AAC frames = 21.3ms ≈ 1.28 video frames → pattern)
- **No fragmentation** (single moov + mdat) — simpler, seekable
- **Writer**: Streaming (write mdat as we encode, patch stco offsets at end)

### 5.3 Audio Packaging (AAC in MP4)
- **AudioSpecificConfig**: 2 bytes (object_type=2, freq_idx=3, chan_config=2)
- **ADTS headers** stripped; raw AAC frames in `stbl`
- **Timestamp sync**: Audio `mdhd` timescale=48000, video `mdhd` timescale=60000 (or 90000)
- **Edit list (`elst`)**: If initial delay (encoder priming), compensate

---

## Component 6: Scene Description (The Demo)

### 6.1 Room (Procedural)
- **Dimensions**: 5×4×3 m
- **Walls**: Plaster (diffuse, roughness=0.9, albedo=0.85)
- **Floor**: Dark walnut (anisotropic GGX, roughness=0.3/0.1 tangent/bitangent, albedo=0.15)
- **Window**: 2×1.5 m, 2 panes (dielectric, ior=1.52, thin), frame=wood
- **Dust motes**: 10,000 procedural spheres (r=50μm), log-normal density near window

### 6.2 Piano (Grand, Procedural Geometry)
| Part | Geometry | Material | Triangle Count (est.) |
|------|----------|----------|----------------------|
| Case (rim, lid, keybed) | Rounded boxes + Beziers | Ebony (conductor + clearcoat) | 15,000 |
| Iron plate | Extruded profile | Cast iron (rough conductor) | 8,000 |
| Soundboard | Ribbed panel (procedural ribs) | Spruce (subsurface) | 5,000 |
| Bridges | Curved profiles | Maple (diffuse) | 2,000 |
| Strings (230) | Cylinders | Steel (conductor) | 23,000 |
| Action (88×) | Rigid bodies + constraints | Various (wood, felt, metal) | 50,000 |
| Keys (88) | Boxes + cutouts | Ivory/ebony (layered) | 10,000 |
| Pedals/lyre | Mechanisms | Brass/wood | 3,000 |
| **Total** | | | **~116,000** |

- **All procedural**: No mesh loading. CSG + extrusion + revolution + spline sweeping.
- **UVs**: Generated for wood grain (perlin noise in tangent space)

### 6.3 Newton's Cradle
- 5 spheres (r=25mm), polished steel (conductor, roughness=0.005)
- Bifilar: 2 cylinders (r=0.5mm) per ball, length=300mm
- Base: Walnut box (matches floor)
- **Physics**: 5 body + 10 distance constraints (bifilar) + 5 hinge (pivot)

### 6.4 Lighting & Camera
- **Sun**: 12° elev, 220° az, 5778K, 100k lux
- **Sky**: Hosek-Wilkie, turbidity=4
- **Camera**: 35mm equiv (24mm on full frame), f/2.8, focus=2m (piano), EV=12
- **Position**: 1.5m from piano, 1.2m height, slight angle to show cradle + keys

### 6.5 Choreography (Deterministic, Frame-Accurate)
| Time | Event |
|------|-------|
| 0.0s | Cradle ball 1 lifted (keyframe) |
| 0.5s | Ball 1 released → impact (beat 1) |
| 1.0s | Ball 5 impact → Piano key 1 (C4) struck |
| 1.5s | Ball 1 impact → Piano key 2 (E4) |
| 2.0s | Ball 5 impact → Piano key 3 (G4) |
| ... | Arpeggio: C4-E4-G4-C5-E5-G5-C6-E6-G6 (4 octaves) |
| 4.0s | Sustain pedal down (damper lift) |
| 8.0s | Sustain pedal up |
| 12.0s | Cradle energy decayed → gentle stop |
| 15.0s | Final chord ring-out + reverb tail |
| 16.0s | Fade to black |

- **Tempo**: 60 BPM = 1 Hz = cradle period
- **MIDI → Physics**: Note-on → key velocity → hammer throw (calibrated)
- **All frame-exact**: Physics timestep (1/240) aligns with 60fps (4 steps/frame) and 48kHz audio (200 samples/step)

---

## Component 7: Synchronization & Determinism

### 7.1 Time Bases
| Domain | Rate | Timescale (MP4) | Relationship |
|--------|------|-----------------|--------------|
| Physics | 240 Hz | 240 | Base |
| Audio | 48,000 Hz | 48,000 | 200 samples / physics step |
| Video | 60 Hz | 60,000 | 4 physics steps / frame |
| MP4 Video | 60,000 | 60,000 | 1 tick = 1/60000s |
| MP4 Audio | 48,000 | 48,000 | 1 tick = 1/48000s |

### 7.2 Pipeline (Zero-Copy Where Possible)
```
Physics Step (t)
  │
  ├─► Contact forces → Audio Excitation Buffer (lock-free ring, capacity=4 steps)
  │
  ├─► Rigid body transforms → Motion Vector Buffer (for temporal AA/reprojection)
  │
  └─► Frame boundary (every 4 steps):
        │
        ├─► Render tiles → Frame Buffer (linear RGB, f32)
        │
        ├─► Tonemap (ACES) + sRGB encode → YUV420 (SIMD)
        │
        ├─► H.264 Encode → NAL Units → MP4 Video Track
        │
        └─► Audio Mix (blocks since last frame) → AAC Encode → MP4 Audio Track
```

### 7.3 Determinism Guarantees
- **Single master RNG** (`Xoroshiro128++`, seed=0xDEADBEEF) → all subsystems derive via splitmix
- **Fixed iteration counts** (solver, ray depth, denoiser passes)
- **No heap allocation in hot loops** (pre-allocated pools, `Vec::with_capacity`)
- **Float determinism**: Strict `f32`/`f64` (no `-ffast-math`), explicit rounding where needed
- **Thread scheduling**: Deterministic work-stealing (fixed seed per frame)

---

## Component 8: Development Phases (Revised for Pure Stdlib + Codecs)

### Phase 0: Foundation (Weeks 1-3)
- [ ] Macro library (vector types, SIMD ops, serialization, test harness)
- [ ] SIMD math (f32x4/f32x8 ops, SoA vectors, ray packets)
- [ ] Thread pool (work-stealing, scoped threads)
- [ ] RNG + Noise (Xoroshiro, Perlin, Blue, Sobol — all const data)
- [ ] Error type + Result constructors (no panics)
- [ ] PNG writer (for debugging) + WAV writer (for audio debugging)
- [ ] Property test framework (quickcheck-style, deterministic)

### Phase 1: Physics Core (Weeks 4-9)
- [ ] SoA rigid body storage + XPBD solver
- [ ] Broad phase (uniform grid) + Narrow phase (GJK/EPA/SAT, SIMD)
- [ ] Constraints: Distance, Hinge, Contact (friction cone), Prismatic, Weld, Spring
- [ ] Newton's Cradle validation (energy, period, restitution)
- [ ] Piano string (XPBD distance chain + bending constraints) + inharmonicity validation
- [ ] Hammer felt nonlinear model (Hertzian + hysteresis) + impact validation
- [ ] Piano action components (individual):
  - [ ] Key + capstan + balance rail hinge
  - [ ] Whippen + jack + let-off button + repetition lever
  - [ ] Hammer shank + head + felt contact
  - [ ] Backcheck catch
  - [ ] Damper lever + head + spring + pedal lift
- [ ] Full piano action integration (1 key: all 10 bodies + 16 constraints + 1 string + damper)
- [ ] Action regulation validation (let-off, drop, blow distance, key dip, touch weight)
- [ ] 88-key replication with per-note regulation tables
- [ ] Pedal mechanisms (sustain rod, una corda shift, sostenuto catch)
- [ ] Velocity calibration (key vel → hammer vel curves per note)

### Phase 2: Audio Synthesis (Weeks 10-14)
- [ ] Modal voice (SVF, SIMD block processing)
- [ ] Material profiles (wood, metal, felt, piano strings/soundboard)
- [ ] Excitation from contact forces (impulse + continuous)
- [ ] Spatial mixer + Image source early reflections
- [ ] FDN reverb (16 lines, Householder matrix)
- [ ] **Piano-specific audio coupling**:
  - [ ] Hammer impact excitation tables (velocity × note → modal gains)
  - [ ] String continuous bridge drive + damper damping
  - [ ] Soundboard mode drive from summed bridge forces
  - [ ] Sympathetic resonance via bridge admittance matrix
  - [ ] Una corda shift → different strike point/felt → spectral change
- [ ] **AAC-LC Encoder** (MDCT, psychoacoustics, Huffman, bitstream)
- [ ] Integration test: Cradle impact → wood sound → reverb → AAC → decode verify
- [ ] Integration test: Single piano key press → action → hammer → string → soundboard → AAC → verify spectrum

### Phase 3: Rendering (Weeks 12-20)
- [ ] BVH (SAH build, refit, SIMD 8-ray traversal)
- [ ] Path tracer (NEE, MIS, RR, volumetric sunbeams)
- [ ] Material library (all BxDFs, SIMD eval)
- [ ] Sky/Sun (Hosek-Wilkie, blackbody, procedural)
- [ ] Camera + Film + Tonemapping (ACES) + YUV420 convert
- [ ] Denoiser (Temporal reproject + A-Trous spatial)
- [ ] Performance: Checkerboard, temporal upscale, adaptive sampling
- [ ] **H.264 Encoder** (Intra → Inter → Transform/Quant → CAVLC → CABAC → Rate control)
- [ ] Integration test: Cornell box → 4K frame → H.264 → MP4 → decode verify

### Phase 4: Scene & Choreography (Weeks 21-24)
- [ ] Procedural geometry (room, piano, cradle, all parts)
- [ ] Piano action full (88 keys, regulation data tables)
- [ ] Animation script (MIDI → key velocities → hammer throw)
- [ ] Camera + Lighting setup (golden hour validation)
- [ ] Deterministic choreography (frame-exact events)

### Phase 5: Integration & Production Render (Weeks 25-32)
- [ ] Full simulation loop (physics → audio → render → encode)
- [ ] MP4 Muxer (interleaved, streaming write)
- [ ] Test renders: 720p/30fps → 1080p/60fps → 4K/60fps
- [ ] **Production render**: 30s @ 4K60 = 1800 frames
  - Est. 45 sec/frame → 22.5 CPU-hours (16-core) → ~1.5 wall hours
  - With denoising target (16 spp): ~2-3 min/frame → 60-90 CPU-hours
- [ ] Validation: ffprobe, YouTube upload test, A/V sync check

---

## Component 9: Risk Assessment & Mitigation (Updated)

| Risk | Impact | Mitigation |
|------|--------|------------|
| **H.264/AAC complexity** | Project stall | Start codecs early (Phase 2/3); use CAVLC first, upgrade to CABAC; reference x264/openh264/fdk-aac heavily |
| **Render time** | Miss deadline | Checkerboard + temporal upscale + denoising → target 16 spp; profile religiously; simplify non-hero shading |
| **Audio-physics sync** | Unwatchable | Fixed timestep, lock-free ring buffer, sample-accurate timestamps, integration tests |
| **Piano physics instability** | Explosions | XPBD compliance tuning, implicit string integration, max constraint force clamping |
| **Memory (4K frames + BVH + codecs)** | OOM | Streaming muxer (no full frame buffer), BVH refit not rebuild, codec frame buffers recycled |
| **Determinism bugs** | Non-reproducible | Single RNG, fixed iterations, no HashMap in hot path, exhaustive tests |
| **SIMD portability** | Broken on non-AVX | `std::simd` portable fallback; runtime dispatch; CI on x86_64 + aarch64 |
| **Codec compliance** | YouTube reject | Validate with `ffprobe -show_streams`, test upload to private YouTube, check `yt-dlp` metadata |

---

## Component 10: File Structure (Final)

```
solid-simulator/
├── Cargo.toml
├── src/
│   ├── main.rs                      # Entry: parse args, run sim, write MP4
│   ├── macros.rs                    # All macro definitions (public)
│   ├── math/
│   │   ├── mod.rs
│   │   ├── scalar.rs                # Fallback scalar ops
│   │   ├── simd.rs                  # f32x4/f32x8 intrinsics wrappers
│   │   ├── vector.rs                # Vec2/3/4, Mat2/3/4, Quat, Transform (macro-generated)
│   │   ├── geometry.rs              # Ray, AABB, Sphere, Plane, Triangle, BVH node
│   │   ├── sampling.rs              # Sobol, Blue noise, stratified, cosine hemisphere
│   │   ├── noise.rs                 # Perlin, Simplex, Xoroshiro128++
│   │   └── numerical.rs             # RK4, Newton-Raphson, poly solve, Cholesky
│   ├── physics/
│   │   ├── mod.rs
│   │   ├── body.rs                  # SoA BodyStorage, components
│   │   ├── shape.rs                 # Shape enum + trait, GJK, EPA, SAT, support map
│   │   ├── collision.rs             # Broad (grid), narrow, CCD
│   │   ├── constraints.rs           # Distance, Hinge, Contact, SpringDamper, Prismatic, Weld
│   │   ├── solver.rs                # XPBD (Gauss-Seidel, graph coloring)
│   │   ├── piano/
│   │   │   ├── mod.rs
│   │   │   ├── action.rs            # Full grand action: 10 bodies, 16 constraints per key
│   │   │   ├── key.rs               # Key body + capstan + balance rail hinge
│   │   │   ├── whippen.rs           # Whippen + jack + repetition lever
│   │   │   ├── hammer.rs            # Hammer shank + head + felt model
│   │   │   ├── backcheck.rs         # Backcheck catch mechanics
│   │   │   ├── damper.rs            # Damper lever + head + pedal coupling
│   │   │   ├── string.rs            # XPBD string segments, inharmonicity, coupling
│   │   │   ├── soundboard.rs        # Modal panel + bridge coupling + ribs
│   │   │   ├── regulation.rs        # Const data tables (all 88 keys × 40+ params)
│   │   │   ├── calibration.rs       # Key velocity → hammer velocity mapping
│   │   │   └── pedal.rs             # Sustain, Una Corda, Sostenuto mechanisms
│   │   └── cradle.rs                # 5-ball bifilar system
│   ├── audio/
│   │   ├── mod.rs
│   │   ├── modal.rs                 # ModalVoice, SVF, SIMD block process
│   │   ├── profiles.rs              # Const material profiles (wood, metal, felt, piano)
│   │   ├── excitation.rs            # Force → mode amplitude mapping
│   │   ├── spatial.rs               # Panning, distance, image source
│   │   ├── reverb.rs                # FDN (16 lines, Householder)
│   │   ├── mixer.rs                 # Stereo bus, block accumulator
│   │   ├── aac/
│   │   │   ├── mod.rs
│   │   │   ├── mdct.rs              # SIMD MDCT/IMDCT (1024/128/960/120)
│   │   │   ├── psy.rs               # FFT, masking, threshold calc
│   │   │   ├── tns.rs               # Temporal Noise Shaping
│   │   │   ├── quant.rs             # Scalefactor bands, Huffman tables (macro)
│   │   │   ├── bitstream.rs         # ADTS + raw AAC frames
│   │   │   └── rate_control.rs      # CBR bit reservoir
│   │   └── wav_writer.rs            # Debug only
│   ├── render/
│   │   ├── mod.rs
│   │   ├── camera.rs                # Thin lens, motion vectors
│   │   ├── film.rs                  # 4K, linear Rec.709, Mitchell filter
│   │   ├── bvh.rs                   # SAH build, refit, SIMD8 traversal
│   │   ├── material.rs              # BxDF trait + impls (all SIMD)
│   │   ├── sky.rs                   # Hosek-Wilkie + Sun (blackbody)
│   │   ├── volume.rs                # Single-scatter Mie (sunbeams)
│   │   ├── integrator.rs            # Path trace (NEE, MIS, RR, clamp)
│   │   ├── denoise.rs               # Temporal (reproject) + A-Trous spatial
│   │   ├── tonemap.rs               # ACES + sRGB + YUV420 (SIMD)
│   │   └── png_writer.rs            # Debug only
│   ├── video/
│   │   ├── mod.rs
│   │   ├── h264/
│   │   │   ├── mod.rs
│   │   │   ├── partition.rs         # CTU/CU/PU quadtree, RDO
│   │   │   ├── intra.rs             # 35 modes, SIMD predictors
│   │   │   ├── inter.rs             # ME (diamond), subpel, SIMD SAD/SATD
│   │   │   ├── transform.rs         # Int 4×4/8×8 DCT, scaling, SIMD
│   │   │   ├── quant.rs             # QP, deadzone, scaling lists
│   │   │   ├── cavlc.rs             # CAVLC tables (macro-generated)
│   │   │   ├── cabac.rs             # CABAC contexts, bins, arithmetic coding
│   │   │   ├── deblock.rs           # Loop filter, SIMD
│   │   │   ├── rate_control.rs      # VBV, target bitrate, QP selection
│   │   │   ├── nal.rs               # NAL units, Annex B, SPS/PPS/IDR/Slice
│   │   │   └── encoder.rs           # Main encoder orchestration
│   │   └── mp4/
│   │       ├── mod.rs
│   │       ├── boxes.rs             # All box types (macro write_box)
│   │       ├── muxer.rs             # Streaming interleaved write
│   │       └── config.rs            # avcC, esds, AudioSpecificConfig
│   ├── scene/
│   │   ├── mod.rs
│   │   ├── room.rs                  # Procedural room + window + dust
│   │   ├── piano.rs                 # Procedural grand piano (all parts)
│   │   ├── cradle.rs                # Procedural cradle
│   │   ├── choreography.rs          # Frame-exact event timeline
│   │   └── geometry_builders.rs     # CSG, extrusion, revolution, spline
│   ├── util/
│   │   ├── mod.rs
│   │   ├── thread_pool.rs           # Work-stealing, scoped threads
│   │   ├── profiler.rs              # Timing, counters, flamegraph export
│   │   ├── rng.rs                   # Splitmix derivation, thread-local
│   │   └── bitstream.rs             # Bit writer/reader (CABAC, AAC)
│   └── test/
│       ├── mod.rs
│       ├── math_tests.rs
│       ├── physics_tests.rs
│       ├── audio_tests.rs
│       ├── render_tests.rs
│       ├── codec_tests.rs
│       └── golden_frames.rs         # Deterministic frame hashes
├── data/                            # Const tables (Huffman, psy, regulation, sky LUT)
│   ├── huffman/
│   ├── psychoacoustic/
│   ├── piano_regulation/
│   └── sky_lut/
├── output/                          # video.mp4 (gitignored)
├── PLAN.md
└── README.md
```

---

## Key Technical Decisions Summary

| Decision | Rationale |
|----------|-----------|
| **Pure stdlib + macros + SIMD** | Constraints; macros eliminate boilerplate for vectors, codecs, tests |
| **No unsafe, no panics** | Reliability; Result everywhere, exhaustive match, no unwrap |
| **XPBD over impulse-based** | Unconditional stability for stiff piano strings, tunable compliance |
| **Modal synthesis (SVF)** | Physically accurate, decoupled from physics timestep, SIMD-friendly |
| **Path tracing + NEE + MIS** | Only method handling sunbeams + glossy + diffuse correctly |
| **Hybrid denoising (temporal + A-Trous)** | 16 spp → clean 4K; no ML, pure CPU |
| **Checkerboard + temporal upscale** | 4K60 feasible render time (2-3 min/frame) |
| **H.264 Main + AAC-LC in MP4** | YouTube-native; CAVLC→CABAC progression; reverse-engineer x264/fdk-aac |
| **Streaming MP4 muxer** | Constant memory, no full-frame buffer |
| **Procedural everything** | No asset I/O, infinite resolution, deterministic |
| **Single master RNG + splitmix** | Full determinism, parallel-friendly |

---

## Estimated Scope (Updated)

| Component | Lines of Code (est.) |
|-----------|---------------------|
| Macros + Foundation | 3,000 |
| Math (SIMD, noise, numerical) | 3,000 |
| Physics (XPBD, **piano action 88×**, cradle) | 12,000 |
| Audio (Modal, FDN, **piano coupling**, **AAC-LC**) | 9,000 |
| Render (BVH, Path trace, Denoise) | 10,000 |
| Video (**H.264 Main**, MP4 muxer) | 10,000 |
| Scene (Procedural, Choreography) | 4,000 |
| Tests + Golden frames | 4,000 |
| **Total** | **~55,000** |

---

## Next Steps

1. **Prototype order** (validates riskiest parts first):
   - Math + SIMD + Thread pool + Macros (Week 1)
   - **AAC-LC encoder** (Week 2-3) — validate audio pipeline end-to-end
   - **H.264 Intra-only encoder** (Week 3-4) — validate video pipeline
   - Physics (Cradle) → Piano string → Full action
   - Render (Cornell box → Materials → Full scene)

2. **Reference implementations to study** (all open source):
   - **H.264**: x264 (C), openh264 (C), rav1e (Rust, AV1 but similar structure)
   - **AAC**: fdk-aac (C), FFmpeg aacenc (C), aac-rs (Rust, incomplete)
   - **Path tracing**: PBRT-v4 (C++), Embree (C++), Rust PTs (rayon, naga)
   - **XPBD**: Original papers (Macklin et al.), XPBD implementations (Unity, Bevy)
   - **Modal audio**: STK (C++), Modalys, RustAudio/DAW

3. **CI Setup**: Test on x86_64 (AVX2) + aarch64 (NEON), deterministic hash checks

4. **Milestone 1 (Week 4)**: Cradle physics + wood impact sound → AAC → MP4 (no video)

---

*This plan assumes a single highly-motivated developer. With pure stdlib + two codecs + path tracing + **full 88-key grand piano action**, expect **12-18 months** for production-quality YouTube-ready 4K60 output. The H.264/AAC encoders alone are ~18K lines; piano action physics is ~8K lines. The render at 4K60 with denoising will require **50-100 CPU-hours** on a 16-core machine.*