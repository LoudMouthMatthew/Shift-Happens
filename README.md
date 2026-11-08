# Shift-Happens
FA26 CSCI 566 Course Project

## Person A: Data Ingestion and Preprocessing

Implemented shared WFDB loading with physical mV scaling, canonical 12-lead
ordering, per-lead median centering, and 10-second inputs with right-zero-padding
and valid-time masks. The data module provides `[B,12,5000]` waveform batches with
aligned record IDs/metadata and supports labels supplied by Person B.

The compressed ingestion manifest indexes all 77,333 recordings across PTB-XL,
Georgia/G12EC, Chapman-Shaoxing, and Ningbo, including raw diagnosis codes,
available patient information, and signal eligibility/exclusion status. It is not
a training split or finalized target-label manifest; raw ECGs are not included.

**Verification:** seven loader tests and eight preparation tests pass. Real-record checks across all four
datasets, including a short recording and a header/signal filename mismatch,
match the original preprocessing outputs.

**Integrity update (2026-11-07):** Ningbo `JS13118` is excluded for a header
checksum mismatch on all 12 leads. The index retains all 77,333 rows, with 75,724
signal-eligible records. Person B confirms their build pins this manifest version,
including the exclusion.

**Handoff status (2026-11-08):** A-to-B handoff complete. B confirmed K = 4,
label order, no explicit label masks, and real labeled batches for every rotation
(B's QA check 11). B pins A's manifest from commit `1224d73` (SHA-256 `b77d368b…`).
The manifest and column names are unchanged by this documentation update.

**Remaining integration:** designated-integrator review/merge, combined tests/QA,
and Person E's training-loop integration when ready. Retain both A's runtime
artifacts and B's `downloads/*` blocks if `.gitignore` conflicts during merging.

See the [Person A loader guide](src/data/README.md) for dependencies, data paths,
batch interfaces, test commands, a runnable preview example, and handoff details.
The [raw-to-manifest preparation guide](src/data/PREPARATION.md) documents the
complete generation scripts, including the three upstream CSVs. Paths are
configurable; no machine-specific dataset paths are stored in the code or outputs.
