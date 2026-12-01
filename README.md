# Poker Lab

A Texas Hold'em study workspace with preflop charts, local practice history,
experimental full-hand play and independently checked saved postflop studies.

## What works today

- **Preflop:** heads-up, six-max and nine-max reference charts plus the separate
  validated heads-up push/fold corpus.
- **Practice:** a full-hand table using the pinned experimental 20bb policy,
  and `/practice/spots` for complete accepted conditional river/turn/flop games.
- **Solver:** public-range exploration of the same pinned live policy, with
  modeled action cards and board navigation. It is not yet an arbitrary-input
  general solver.
- **Stats:** local IndexedDB-backed EV-loss, confidence and weakness analysis.
- **AI analysis:** optional provider-backed streaming analysis. Browser-stored
  credentials are forwarded for the request, not persisted on the server.

The [documentation map](docs/README.md) separates current behavior, evidence and
the [approved general postflop plan](docs/solver/general-postflop-implementation-plan.md).
The portable postflop game/rules foundation is implemented in
[postflop-core](postflop-core/README.md), with native/WASM parity. It does not yet
compute policies or replace the live Solver. Existing full-hand Practice and
accepted saved studies remain available during the incremental migration.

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

Live Solver/Practice compile and invoke a persistent native Rust process through
Next.js. They need a Node host with child-process support and local read-only
model files. They do not run the new solver in the browser yet.

Saved studies load immutable static data and require no online solve or database.
Use Git-connected deployment for the large checked-in corpus. This is deployment
guidance, not a claim that a particular production deployment has been verified.

The old one-street WASM remains in the repository but is not the live Solver.
DynamoDB is optional infrastructure for a separate static shard path, not a
requirement of the current embedded runtime or the planned local study tool.

See [current architecture](docs/solver/architecture.md) for callers and model
qualification, [accepted studies](docs/solver/accepted-solutions.md) for bounded
game results, and [AGENTS.md](AGENTS.md) for validation and generated-WASM rules.
