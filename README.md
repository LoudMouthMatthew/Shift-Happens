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

**Verification:** six loader tests pass. Real-record checks across all four
datasets, including a short recording and a header/signal filename mismatch,
match the original preprocessing outputs.

**Remaining coordination:** confirm Person B's label definitions/order, masks,
and saved split manifests; verify a real labeled batch together; then integrate
with Person E's training loop when it is ready.

See the [Person A loader guide](src/data/README.md) for dependencies, data paths,
batch interfaces, test commands, a runnable preview example, and handoff details.
