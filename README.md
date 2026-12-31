# Poker Lab

A Texas Hold'em study workspace with preflop charts, local practice history,
experimental full-hand play and independently checked saved postflop studies.

## What works today

- **Preflop:** heads-up, six-max and nine-max reference charts plus the separate
  validated heads-up push/fold corpus.
- **Practice** includes the pinned experimental 20bb full-hand table, saved
  studies at `/practice/spots` and [Live solver](docs/solver/live-play.md)
  at `/practice/live` for playing newly solved postflop spots.
- **Solver:** a browser-local general flop/turn/river solver with exact weighted ranges,
  configurable betting and frozen-policy NashConv qualification. Use **Solve
  and play** or **Play this spot** to practice a reachable decision with
  automatic range updates and EV feedback. The existing full-hand public-range
  study remains available as a separate mode.
- **Stats:** local IndexedDB-backed EV-loss, confidence and weakness analysis.
- **AI analysis:** optional provider-backed streaming analysis. Browser-stored
  credentials are forwarded for the request, not persisted on the server.

The [documentation map](docs/README.md) separates current behavior, evidence and
the [approved general postflop plan](docs/solver/general-postflop-implementation-plan.md).
The portable [postflop core](postflop-core/README.md) solves complete configured
continuations from any postflop street with native/WASM parity. Explore actions
and future cards under one frozen policy, retain legal lines after input edits,
and review completed lines. Adding a modeled size requires a fresh solve.
Conditional-game quality does not certify the old full-hand policy. Heavy trees
can still exceed the declared budget or ten-second goal; repeated performance
measurements and remaining misses are recorded in the
[M6 assessment](data/postflop/performance-m6-validation.json). That record is not
blanket full-app timing qualification. Full-hand Practice and saved studies
retain their existing policies.

## Run locally

```bash
npm install
npm run dev
```

The development server uses `http://localhost:3000`. Use Node.js 22.12+ (22 LTS),
24 LTS, or 26+; CI uses Node 22. Available checks:

```bash
npm test
npm run typecheck
npm run build
```

Development uses `.next-dev`; production uses `.next`. Keep those directories
separate and leave either in place while its process runs. Next.js 16 uses
Webpack explicitly for the existing worker/WASM asset pipeline. TypeScript stays
on v6 for Next's stable compiler integration; Tailwind remains on patched v3 LTS.
`next lint` was removed; there is no configured ESLint command.

`npm audit` checks dependencies. CI rejects known moderate-or-higher
vulnerabilities and runs only for pull requests or manual dispatch, not each push.

## Runtime requirements and claims

Existing full-hand Solver/Practice compile and invoke a persistent native Rust
process through Next.js. They need a Node host with child-process support and
local read-only model files. The general postflop mode runs locally in a browser
WASM worker and needs no online solve, model/database lookup or paid compute.

Saved studies load immutable static data and require no online solve or database.
Use Git-connected deployment for the large checked-in corpus. Vercel deploys
`main` to production automatically. To opt into a preview, push a branch named
`preview/<name>`, for example `preview/solver-layout`. Each push to that branch
requests a new preview. Other branches skip automatic Vercel builds.

The [Mac retention job](scripts/vercel/README.md) keeps the live production
deployment and its immediate rollback. It runs separately from the app and
does not delete previews.

The unused one-street WASM implementation was retired in M7; its source and
generated artifacts remain recoverable through Git, not a second active archive.
DynamoDB is optional infrastructure for a separate static shard path, not a
requirement of the current embedded runtime or the planned local study tool.

See [current architecture](docs/solver/architecture.md) for callers and model
qualification, [accepted studies](docs/solver/accepted-solutions.md) for bounded
game results, and [AGENTS.md](AGENTS.md) for validation and generated-WASM rules.
