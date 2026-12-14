# Apex competitions — December 2026 port (staging)

**This folder is a handover staging area, not the intended home for this code.**

Each top-level folder here is a complete, standalone repository destined to be created
under `macrocosm-os` and extracted with its contents at the root. They are staged on this
branch only because the session that built them could not create repositories in the org.

Nothing here is merged or intended to be merged into `apex`. The branch is additive.

## Layout

```
apex-competitions-<theme>/
  .github/workflows/release.yml   # matrix over every competition x {player, referee}
  _shared/gym_v1/                 # vendored once per repo
  tests/test_gym_v1_conformance.py
  competitions/<competition_id>/
    spec.yaml  input.schema.json  fixtures/input.json  HANDOFF.md
    player/{Dockerfile,launch.py,submission.py}
    referee/{Dockerfile,referee.py}
    tests/
```

| Folder | Packages |
|---|---|
| `apex-competitions-tig` | 18 |
| `apex-competitions-graph` | 9 |
| `apex-competitions-geometry` | 9 |
| `apex-competitions-numerics` | 7 |
| `apex-competitions-crypto` | 5 |
| `apex-competitions-lora` | 3 |
| `apex-competitions-inverse-rendering` | 2 |

53 packages. **37 shippable, 13 casualties, 3 unmeasurable without a GPU.**

## Read this before reviewing anything

The full register — every competition with its measured margin, its verdict, and for each
casualty the specific measured reason it was killed — is a Claude Doc, readable by anyone
in the organization:

<https://claude.ai/artifact/D7JeupSmLhoboTTWQPNcjG>

Each competition's own `HANDOFF.md` carries the same detail for that competition, including
a section 5 that states its exploit surface. **Section 5 content must never be copied into
anything a miner can read** — not the README, not the spec, not the player image.

## Before extraction, per repo

1. Create the repo under `macrocosm-os` with the folder's name.
2. Copy the folder's contents to the repo root (not the folder itself).
3. `signature.cosign_identity` in every `spec.yaml` already points at
   `https://github.com/macrocosm-os/<repo>/.github/workflows/release.yml` — verify it matches.
4. Tag a release. The workflow builds and cosign-signs every image pair.
5. Copy the pushed digests from the Actions log into each `spec.yaml`
   (`image.digest`, `referee.image.digest`), which are placeholder zeros until then.
   `apex-dev screen` blocks on placeholder digests by design.

## Known untested surface

**No container image has been built, in any repo** — there was no Docker daemon in the
build environment. Every `COPY` path was verified to resolve from the repo root and the
Dockerfiles are structurally identical to the validated template, but the first real build
happens in CI on the tagged release. This is the largest untested surface here.

The three `apex-competitions-lora` specs fail `apex-dev preflight` on the prod memory
ceiling and nothing else; they need `ENV_CEILINGS` raised to 16Gi. `apex-dev screen`
validates against `stage` unconditionally, so no GPU competition can pass it today —
that affects the three LoRA competitions and the two inverse-rendering ones.
