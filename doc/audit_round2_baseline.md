# Audit Round 2 Baseline

Created before any functional repair work. This file records the repository state that
`fix/audit-round2` branched from so later changes can be compared against a fixed reference.

## Branch heads

- main: `2bc02a9751dbd6ff915158952597fd95f9c4884b`
- STAG: `08177f281bcd47212ad9f04b40616b74bf62fd09`
- fix/audit-round2 initial base: `08177f281bcd47212ad9f04b40616b74bf62fd09`
- person-a-data-pipeline: `0757ec177678d040ffb6e4551782791852de8d66`
- person-b-label-split-qa: `5255a9c1521d994420e1b8ec7d19c1a07c699290`
- feature/residual-cnn: `04604b860701bfa58c894c4931a976c9489e099a`

## Scientific artifact baseline

- A manifest gzip SHA256: `b77d368b9c4110d8dacaa2df1f94a27a913bb063983d506a13479d7d51415030`
- label-map version: `v1`
- label-map content SHA256 recorded by split metadata: `f9b4b6eeedcc0ee576633f43d0ed95475ffe33ff97ebd046aed99bcc1aa2c22c`
- record-labels SHA256: `bfcc0770a23af7aa587bb676f365aef84eee1755c1ded59ca945eaf7f6a2e02c`
- included records: `75,653`
- labels in tensor order: `y_NSR, y_SB, y_STach, y_TAb`

### Rotation manifest hashes

- PTB-XL: `6ef406d469e665f00fad70ac32930b968dbe57bf857eea4e065ef2a08aa58f24`
- Georgia: `1a5bf70915d4af11681799bee6143f3a4137d5459b5371bd44c484103224fb47`
- Chapman-Shaoxing: `b0aaaeda194e625f23f15de939814eb42b5eb6254265e78a1e49888a70f7328d`
- Ningbo: `a6904557541058f59fd425542750a3b5c153f29a264ce048c5914840b551ecdd`

### Smoke manifest hashes

- PTB-XL: `045801f6e5775ea1f32dc5931c5b87a75e90637375cc9f3c7b47ec891ff5fec2`
- Georgia: `dd4d348b7609d2056d55a7dfb949fbd1f0d930645d4e8da859e060ba3f2834c8`
- Chapman-Shaoxing: `2024893802cf92a4a343b4acda0d4ce76397e8d00ef9766ae5e1923ab0fd73fa`
- Ningbo: `4333b6ff81df353e164ce1ae15478bf2c0263608d03bca5bed3364abad66aa21`

## Guardrail

Production scientific artifacts are not to be regenerated or replaced without an explicit,
documented reason and user approval. Repairs that should not alter scientific membership
must preserve these hashes exactly.
