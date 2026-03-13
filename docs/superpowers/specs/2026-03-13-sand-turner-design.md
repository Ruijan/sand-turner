# The Sand-Turner: Design Specification

## Vision

A steampunk hourglass where ferromagnetic sand responds to conversation quality in real-time. The sand flows normally during mundane talk, slows during interesting exchanges, stops during deep conversations, and reverses for life-changing moments. Fully offline, privacy-first — an art piece that listens deeply but remembers nothing. A deliberate counterpoint to surveillance technology: it processes everything locally, stores only abstract embeddings (no transcripts), and needs no internet connection.

## Use Cases

- **Desktop companion**: sits on a desk during daily conversations and meetings
- **Social gathering centerpiece**: placed on a dinner table, responds to group conversation

## Physical Design

### Form Factor
- ~20-30cm tall, inspired by the Time-Turner from Harry Potter
- Central glass vessel (cylinder or hourglass-shaped) filled with clear silicone oil
- Surrounded by **four dark wood pillars** at 90° intervals, each housing a stack of electromagnets
- Brass fittings, steampunk/Victorian aesthetic
- Electronics housed in the base
- Looks like it belongs in a wizard's study — elegant, not costume-y

### Glass Vessel & Liquid
- Simple glass cylinder or bulb shape — **no helical tubes needed**
- Filled with **clear silicone oil** (transparent, dense, prevents particle oxidation)
- Ferromagnetic particles drift slowly through the viscous liquid, appearing to float
- The helix shape is not in the glass — it's created entirely by the electromagnetic fields
- Silicone oil viscosity tuned so particles drift at the perfect "magical floating" speed

### Particles
- Copper/brass electroplated iron particles (golden appearance, strong magnetic response)
- Alternative: mix gold brass micro-beads with iron filings (tune ratio for color vs magnetism)
- Must respond well to magnets through viscous liquid — material experimentation needed
- Sparse particles in the liquid (not a dense mass) — the sparseness creates the floating illusion

### Electromagnetic Control (Four-Pillar Rotating Field)
- **Four wooden pillars** at 90° around the glass, each containing a vertical stack of electromagnets
- Works like a multi-phase motor: sequenced 90° phase-shifted activation creates a **rotating magnetic field**
- The rotating field + vertical drift = **helical particle path** through the liquid
- **Double helix** created by running two interleaved rotating patterns at offset vertical phases
- All helix properties are software-controlled: speed, direction, tightness, number of turns
- PWM-controlled current determines sand behavior:
  - **0-30 (normal)**: particles spiral down in double helix pattern (rotation + gravity)
  - **30-60 (slowing)**: rotation slows, particles drift and hover longer
  - **60-90 (near stopped)**: balanced fields, particles suspended mid-liquid — time stops
  - **95+ (reverse)**: rotation reverses + upward magnetic pull, all particles spiral upward — time flows backward. Rarity enforced by an escalating threshold: the more reverse-flow events in the embedding history, the higher the bar for the next one
- Reverse flow is more feasible through liquid than air (buoyancy helps)

### Sand Recycling
- In a liquid system, recycling is inherent: when the electromagnetic field reverses or cycles, particles can be guided back to their starting positions
- The four-pillar system has full 3D control — particles can be moved anywhere in the vessel
- During normal operation: particles that reach the bottom are magnetically guided back to the top along paths close to the pillars (less visible), while the main helix display continues in the center
- The system is self-contained: sealed glass vessel, no sand transport channels needed
- **No manual intervention** — the object just lives

## Software Architecture

### Language & Platform
- Python (optimize later if needed)
- Hardware-agnostic: develop on desktop GPU (3060 Ti), deploy to edge hardware later
- No internet required — fully local inference

### Concurrent Agents Pattern
Three independent loops running at their own pace, communicating through thread-safe shared state.

#### The Ear (real-time loop)
- **Microphone capture**: PyAudio or sounddevice
- **Voice Activity Detection**: Silero VAD — detect speech vs silence
- **Speech-to-text**: faster-whisper (local Whisper implementation)
- **Output**: writes transcript segments to rolling buffer in shared state
- **Future option**: phone pairing via Bluetooth for audio input flexibility (not in initial build)

#### The Brain (two-tier scoring)

**Tier 1 — Fast Path (~1-2s): Embedding Rarity**
- Each utterance embedded via small model (e.g., all-MiniLM-L6-v2, runs in milliseconds)
- Query local vector store: distance to nearest stored embeddings
- High distance = novel/rare → immediate sand response
- Eventually replaced by a distilled classifier (see Experimentation Phase)

**Tier 2 — Slow Path (~10-30s): LLM Depth Analysis**
- Reads larger conversation window from transcript buffer
- LLM assesses true depth and specificity (not just novelty)
- Can override Tier 1: "rare but shallow" → ease sand back
- May be eliminated entirely if distilled classifier is accurate enough

**Scoring Philosophy:**
"Interestingness" = depth + specificity + novelty for this owner. Not just topic, but HOW it's discussed. Example:
- "Buying an apartment is a good investment" → score ~10 (generic advice)
- "I'm starting a SCI in France with a renovation partner, 30% ROI on last deal" → score ~75 (specific, actionable, deep)

**Novelty Detection:**
- Embedding store accumulates abstract conversation vectors over time
- System starts with universal depth detection (no personalization)
- Gradually learns what's "normal" for the owner, scoring truly novel depth higher
- Only embeddings stored — no transcripts. Note: embeddings can theoretically be partially inverted; consider dimensionality reduction or quantization of stored embeddings as additional privacy mitigation

#### The Hand (~60Hz loop)
- Reads target score from shared state
- Smoothly interpolates current score toward target (easing function, no jerky transitions)
- Maps interpolated score to electromagnet PWM current
- Controls recycling channel magnets (constant low-level background operation)
- The sand behavior feels organic, not mechanical

### Shared State (thread-safe)
```
transcript_buffer: deque  — rolling window of recent transcript segments
target_score: float       — set by Brain
current_score: float      — smoothly interpolated by Hand
is_speaking: bool         — set by Ear's VAD
```

### Embedding Store
- Local vector DB (ChromaDB or FAISS)
- Stores conversation segment embeddings only (no text)
- Used by Brain for novelty assessment: "How different is this from everything I've heard?"

## Experimentation Phase

This project requires an experimentation/benchmarking phase before full implementation. The AI scoring system is the core differentiator and needs careful validation.

### Step 1: LLM as Gold Standard
- Build the scoring pipeline with a strong LLM (via Anthropic/OpenAI API on dev machine — cloud APIs used only during development; the deployed device never connects to the internet)
- Score a curated set of real and synthetic conversation transcripts
- Establish what "correct" interestingness scores look like
- Iterate on the scoring prompt until results match human intuition

### Step 2: Synthetic Dataset Generation
- Use LLM to generate thousands of diverse conversation samples at various depth levels
- Cover domains: finance, relationships, career, philosophy, science, daily life
- Label each with interestingness scores from the gold-standard LLM
- Include edge cases: novel-but-shallow, common-but-deep, truly life-changing

### Step 3: Model Distillation
- Train a small/fast classifier on the LLM-labeled dataset
- Input: conversation embeddings → Output: interestingness score
- Goal: millisecond inference, runs on edge hardware
- Benchmark against gold-standard LLM: what accuracy is "good enough"?

### Step 4: Hardware Benchmarking
- Run the distilled classifier on target hardware (NPU mini PCs, Raspberry Pi, etc.)
- Measure: inference latency, power consumption, memory footprint
- Compare: embedding model options (size vs quality)
- Determine minimum viable hardware for deployment

## Open Questions & Risks

### Electromagnetic Feasibility
- Creating a stable rotating magnetic field through viscous liquid with four electromagnet stacks is well-understood physics (multi-phase motor principle), but controlling particle paths in 3D is complex.
- Key unknowns: can the fields produce a clean enough helix pattern? How does particle density affect the visual? Can reverse flow work reliably through silicone oil?
- **Mitigation**: start hardware prototyping in parallel with Phase 1 (see below).

### Multi-Speaker Handling
- Social gathering use case implies multiple simultaneous speakers. Speaker diarization may be needed, or the system can treat overlapping speech as a single conversation stream. To be determined during Phase 2.

### Edge Cases
- Prolonged silence: score decays to 0 over time, sand resumes normal flow
- Background noise/music: VAD filters non-speech; system only scores when speech is detected
- Embedding store growth: periodic pruning of oldest embeddings (FIFO with configurable max size)

## Development Phases

### Phase 1: The Brain (Experimentation) + Hardware Proof of Concept
**Software (primary):**
- Build LLM scoring pipeline
- Create benchmark conversation dataset
- Generate synthetic training data
- Train and validate distilled classifier
- Establish score thresholds

**Hardware (parallel track):**
- Source ferromagnetic particles, test visual appearance + magnetic response in silicone oil
- Test different oil viscosities for optimal "floating" speed
- Build a small 4-electromagnet rig around a glass jar of oil + particles: can we create rotation? Slow it? Stop it? Reverse it?
- Test particle density: how many particles for a visible but sparse floating effect?
- Validate that helical paths are achievable with sequenced multi-phase fields
- This early validation de-risks the entire project

### Phase 2: The Ear
- Microphone capture pipeline
- VAD integration
- Local Whisper speech-to-text
- Transcript buffer management

### Phase 3: The Hand (Simulation)
- Score-to-magnet mapping logic
- Smooth interpolation / easing
- Simulate with LED brightness or servo position before real electromagnets
- Sand recycling control logic

### Phase 4: Integration
- Connect all three agents
- End-to-end testing with live conversation
- Tune score thresholds and sand response curves
- Stress test with long conversations

### Phase 5: Physical Build
- Design steampunk enclosure (CAD)
- Finalize sand mixture based on Phase 1 experiments
- Build electromagnet array
- Fabricate hidden recycling channel
- Assemble, calibrate, and tune

## Key Design Principles

- **Privacy first**: no internet, no transcripts stored, embeddings only
- **Hardware agnostic**: same software runs on GPU tower, Mac Mini, or edge device
- **Organic feel**: smooth transitions, no mechanical sounds, the magic is seamless
- **Mysterious**: the owner doesn't know exactly how it judges — part of the art
- **Perpetual**: the hourglass never needs intervention, it just lives
- **Rare wonder**: reverse flow is almost mythical — a few times in a lifetime
