# erebus-trainer-large

NNUE trainer for the Erebus chess engine's large network variant, built on the [bullet](https://github.com/jw1912/bullet) training framework.

## Network Architecture

**Inputs per perspective: 86,896**

| Feature set | Size | Description |
|---|---|---|
| HalfKAv2_hm | 24,576 | 768 features × 32 horizontally-mirrored king-position buckets |
| Full_Threats | varies | Piece-threat features (separate STM/NTM encodings) |
| PP_3Wide | 4,560 | Pawn-pair features within a 3-file band |

**Network topology:**

```
[86,896 sparse inputs] × 2 perspectives
        ↓ sparse linear + pairwise CReLU
   [512] STM   [512] NTM
        ↓ concat
      [1024]
        ↓ L1 dense (32) → SqrCReLU + CReLU → [64]
        ↓ L2 dense (32) → SqrCReLU + CReLU → [64]
        ↓ skip concat → [128]
        ↓ output linear → [1]  (8 material-count output buckets)
```

A shared 768-wide factoriser weight is broadcast across all king-position buckets in the feature transformer and merged into the saved weights at checkpoint time.

## Requirements

- Rust 1.87+
- CUDA toolkit (for GPU training)

## Building

```bash
# GPU build (required for training)
cargo build --release --features cuda

# Syntax check without GPU
cargo check --no-default-features
```

## Running

```bash
./target/release/erebus-trainer-large <PATH>...
```

Each `PATH` is a `.binpack` file or a directory. Directories are scanned for `*.binpack` files sorted by name. Multiple paths are accepted.

```bash
# single file
./target/release/erebus-trainer-large /data/jan2024.binpack

# whole directory
./target/release/erebus-trainer-large /data/binpacks/

# mix of files and directories
./target/release/erebus-trainer-large /data/extra.binpack /data/binpacks/
```

## Configuration

All hyper-parameters are compile-time constants in the `CONFIG` block at the top of [`src/main.rs`](src/main.rs). Recompile after any changes.

| Constant | Default | Description |
|---|---|---|
| `L0_SIZE` | 512 | Accumulator width per perspective after pairwise activation |
| `L1_SIZE` | 32 | First dense hidden layer width |
| `L2_SIZE` | 32 | Second dense hidden layer width |
| `OUTPUT_BUCKETS` | 8 | Material-count output buckets |
| `QA` | 255 | Feature transformer quantisation scale (saved as i16) |
| `QB` | 64 | Dense layer quantisation scale (saved as i8) |
| `TOTAL_PASSES` | 1.0 | Full passes over the corpus |
| `BATCH_SIZE` | 16,384 | Positions per batch |
| `BATCHES_PER_SUPERBATCH` | 6,104 | Batches per superbatch (~100M positions) |
| `SAVE_RATE` | 2 | Checkpoint every N superbatches (and always at the end of a session) |
| `LR_START` / `LR_FINAL` | 1e-3 / 2.5e-6 | Cosine LR schedule bounds |
| `WDL_START` / `WDL_END` | 0.2 / 0.6 | Linear WDL blend across the full plan |
| `DATA_THREADS` | 8 | Parallel data loading threads |

## Position counts

Any binpack can be trained; it doesn't need to be registered first. The session length comes from the file's raw position count, taken from the first of these that has it:

1. a `<file>.binpack.count` sidecar file (containing just the integer) next to the binpack
2. `POSITION_COUNTS` in `src/main.rs`, keyed by filename
3. a count at startup: the chunk headers are walked, an evenly spaced sample of 256 chunks is decoded, and the total is estimated from that (exact for files of up to 256 chunks). A truncated or corrupt file is rejected here.

`POSITION_COUNTS` also defines the global plan: its sum sets how many superbatches the LR and WDL schedules span. Don't add files to it in the middle of a run, since that shifts both schedules. Sessions can run past the end of the plan; those superbatches train at `LR_FINAL` and `WDL_END`.

To cap a session manually:

```bash
EREBUS_LARGE_END_SB=200 ./target/release/erebus-trainer-large /data/binpacks/
```

## Resume

Training resumes automatically from the latest checkpoint found in `checkpoints/`. A `.session` file tracks the active session window and is cleaned up on normal completion.

Each checkpoint also records the data loader's position (`data_pos`: binpack name + byte offset). On resume, if that binpack is among the paths passed, reading continues from that offset instead of restarting the file. The saved offset marks the end of the last shuffle buffer that was fully trained, so a resume never skips data; it re-reads at most one shuffle buffer (~67M positions at the default 4096 MiB). Checkpoints without `data_pos`, or a binpack that isn't passed this run, read from the start as before.

## Checkpoints

Saved to `checkpoints/erebus-large-<N>/`:

| File | Contents |
|---|---|
| `quantised.bin` | Quantised network ready for the engine |
| `raw.bin` | Full-precision weights |
| `optimiser_state/` | Adam optimiser state for seamless resume |
| `data_pos` | Data loader position for resume |
