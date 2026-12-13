# Solid Simulator

A pure-Rust (stable, stdlib-only) simulation that renders a 4K60 upload master of a concert grand piano playing while a Newton's Cradle operates as a metronome.

## Language

**Perceptual fidelity**:
How closely the output sounds and looks like the real thing to a listener or viewer.
_Avoid_: Accuracy, realism (unqualified)

**Physical fidelity**:
How closely simulated parameters and behaviour match a real concert grand piano, even where the difference is inaudible or invisible.
_Avoid_: Accuracy (unqualified)

**Concert grand piano**:
The 9-foot grand piano modelled by this simulation, named generically; published specifications for a real concert grand of this size are its data source.
_Avoid_: Steinway D (as the product name; acceptable only in factual source citations)

**Upload master**:
The intra-only, near-lossless audio/video file produced by the simulation and handed to YouTube, which transcodes it for viewers.
_Avoid_: MP4 (unless the chosen format is MP4), delivery codec

**Deterministic**:
RNG, integer, and encoded bitstream outputs are bit-exact; floating-point results are reproducible on the same architecture and build, and compared with tolerance across architectures.
_Avoid_: Bit-exact everywhere

**Measured data**:
A value or table taken from published measurement or factory documentation for a concert grand piano, with its source recorded.
_Avoid_: Real data (for synthesised tables)

**Synthesised data**:
A value or table generated from documented parametric formulas where no published measurement is used, labelled as synthesised rather than measured.
_Avoid_: Measured data, approximated measurements
