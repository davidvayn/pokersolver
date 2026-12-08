# Poker Solver Agent Guide

## Scope and architecture

This repository is a local Texas Hold'em study application built with Next.js
16, React 19, TypeScript, Tailwind CSS, Zustand, and Vitest. Its user-facing
areas include:

- `app/preflop/`: bundled heads-up, 6-max, and 9-max preflop charts.
- `app/practice/`: heads-up cash hands and configurable decision drills.
- `app/stats/`: local practice-history analysis and weakness reporting.
- `app/solver/`: browser-local joint flop/turn/river solving plus preserved full-hand
  public-range study using Practice's pinned native policy runtime.
- `app/settings/` and `app/api/ai/analyze/`: client-side AI settings and the
  edge route that proxies streaming requests to Anthropic or OpenAI.

Keep computation and UI concerns separated. `lib/` contains poker-domain code,
state, worker clients, and integrations; `components/` contains reusable UI;
`data/preflop/` holds chart data; `postflop-core/` owns the portable general
solver; `preflop-solver/` owns the preserved native policy and saved-study tools.
Use the `@/` TypeScript path alias for repository-root imports.

## Documentation routing

- Before solver refactoring, read `docs/solver/general-postflop-implementation-plan.md`;
  it is the milestone/evidence roadmap, not a blanket quality or latency claim.
- For current callers, model qualification or deployment constraints, read
  `docs/solver/architecture.md`. For accepted artifacts, use
  `docs/solver/accepted-solutions.md` and the saved-study/format references it links.
- Use `docs/README.md` to find operational references and recover superseded
  narratives from Git. Historical experiment instructions are not active tasks.

## Important implementation boundaries

- `lib/cards.ts` is the canonical card/range model. A card is an integer
  `rank * 4 + suit`, ranks run `2..A`, suits run `c,d,h,s`, and a `Range` is a
  `Map<comboKey, weight>`. Preserve these representations across UI, workers,
  TypeScript, and Rust boundaries.
- `lib/evaluator.ts`, `lib/equity/compute.ts`, and `lib/practice.ts` are
  accuracy-critical pure code. Add or update deterministic unit tests for
  changes here; seed the RNG with `seedRng()` when testing equity sampling.
- `data/preflop/ranges.ts` is the shared source for the preflop library and
  practice questions. Keep format metadata and action ranges valid and
  disjoint. Practice history and opponent evidence are client-only IndexedDB
  data managed through `lib/practice-history.ts`.
- Poker computation stays off the browser main thread. Equity uses
  `lib/equity/client.ts` / `worker.ts`; general Solver uses `lib/postflop/`
  workers. Existing full-hand Solver and Practice use `lib/practice-policy-client.ts`
  and the server-side Rust resolver.
- Shared hand rules live in `lib/practice-engine.ts`; modeled actions come
  from the pinned manifest via `neuralLegalActions`. Solver's public-range
  controller is `lib/solver/study-engine.ts`. Coordinate resolver payload
  changes across the client, API route, and `preflop-solver/src/blueprint/neural.rs`.
- For portable general-postflop work, read `docs/solver/postflop-core-contract.md`.
  `postflop-core/` owns model-free rules, shared native card/evaluator math and
  complete postflop DCFR; `preflop-solver` keeps compatibility re-exports. Study
  workers live in `lib/postflop/`; preserve their identity/cancellation seam.
  Practice and the existing full-hand study remain on their pinned runtime.
- `lib/solver/strategy.ts` contains engine-independent range/combo display types,
  not a solving API or a quality claim. Do not reconnect the retired one-street
  engine; its source/artifacts are recoverable through Git (see architecture).
- New action grids require matching training and validation. Preserve frozen
  policy identities; unavailable depths and missing policy values fail closed.
- The AI API route is Edge Runtime. API keys originate in browser `localStorage`
  and are forwarded only for the request. Do not persist, log, or expose them.
- `next.config.js` sets COOP/COEP headers needed by the WASM/worker setup.
  Retain equivalent headers when changing Next configuration or deployment.

## Commands

From the repository root:

```bash
npm install
npm run dev       # Next development server, fixed at http://localhost:3000
npm test          # Vitest: all *.test.ts files in the Node environment
npm run build     # production compile, type check, and Next validation
npm start         # serve a completed production build
npm run test:watch
```

Development output lives in `.next-dev`; production builds use `.next`. Do not
make them share a directory or move either directory while its process runs.

For every browser-facing change, start the development server and use
`browser-harness` with an isolated local **headless Chrome** instance. Launch
Chrome with `--headless=new --mute-audio`, a temporary user-data directory and
loopback-only remote debugging; connect through its explicit CDP endpoint. Keep
the user's personal browser profile and tabs untouched. Use a visible browser
only when the user explicitly requests it, and close the task-owned instance
after QA. Inspect desktop/mobile screenshots, keyboard-accessible names, browser
console errors and changed interaction flows. Build output alone is not UI
validation.

Portable Rust validation and generated-artifact checks run from the repository root:

```bash
npm run build:postflop-core:threaded # regenerate BOTH packages after portable Rust changes
npm run test:postflop-core   # Rust release tests plus native/WASM parity
cargo test --release --manifest-path preflop-solver/Cargo.toml
```

Use `npm run typecheck` for a standalone TypeScript check. Next.js 16 removed
`next lint`; no ESLint configuration is committed. Development and production
use Webpack explicitly to preserve worker/WASM bundling. Keep TypeScript on v6
while Next's TypeScript v7 CLI integration is experimental, and Tailwind on the
patched v3 LTS line until a separately verified styling migration.

## Testing expectations

- Tests live adjacent to the TypeScript they cover and use `*.test.ts` with
  Vitest (`describe`, `it`, `expect`). The configured environment is Node.
- Cover known poker outcomes, range parsing/serialization, practice generation
  and scoring, and numerical invariants with tolerances where Monte Carlo is
  involved. Avoid brittle exact assertions for sampled equity.
- Run targeted tests during iteration, then `npm test` for TypeScript/domain
  changes. Run the appropriate crate's release tests when touching Rust source.
- Run `npm run build` for app, worker, API-route, configuration, or generated
  WASM changes. It is the closest local analogue to the Vercel production build.

## TypeScript and UI conventions

- TypeScript is strict. Prefer explicit interfaces for worker payloads, solver
  results, and API bodies; use `import type` for type-only imports.
- Mark modules `'use client'` only when they use hooks, browser globals,
  Zustand hooks, or workers. App pages that compose only server-safe components
  can remain server components.
- Styling uses Tailwind plus CSS variables defined in `app/globals.css` and
  exposed through `tailwind.config.ts`. Reuse semantic tokens such as `bg`,
  `surface`, `border`, `fg`, `muted`, and poker action colors instead of adding
  hard-coded theme colors.
- Keep interfaces keyboard-accessible and responsive. Existing controls use
  `focus-visible` styles, semantic buttons, labels, and status/alert roles
  where applicable; preserve those patterns.
- Zustand stores in `lib/store.ts` and `lib/ui-store.ts` are intentionally
  small client-side state containers. Keep persisted data limited to the AI
  settings helper and theme preference.

## Generated and ignored files

- Regenerate `lib/postflop/pkg/` and `pkg-threaded/` together using the threaded
  build (requirements in `postflop-core/README.md`). Commit both SHA-256 manifests
  and dependency notices; verify scalar parity and actual threaded browser flows.
  Generated bindings/helpers are build outputs, not hand-edited source. Crate-local
  `target/`, `pkg/` and `pkg-threaded/` remain ignored.
- Do not commit `node_modules/`, `.next/`, `.next-dev/`, Rust `target/` or
  generated crate-local `pkg/` outputs, `out/`, `build/`, TypeScript build-info
  files, or local `.env*.local` files. Historical `wasm/` build caches stay ignored.
- Both active Rust crates' `Cargo.lock` files are committed; update only when
  dependencies change. Do not alter accepted policies/catalogs while cleaning code.

## Before handing off

Keep changes narrowly scoped and preserve unrelated work in a dirty tree. For
behavioral changes, report the commands run and any limitations, especially
Monte Carlo variance, worker/browser-only behavior, or intentional solver-model
constraints.

<!-- BEGIN:nextjs-agent-rules -->

## This is NOT the Next.js you know

This version has breaking changes — APIs, conventions, and file structure may all differ from your training data. Read the relevant guide in `node_modules/next/dist/docs/` (resolved from this file's directory; in monorepos the `next` package may not be visible from the repo root) before writing any code. Heed deprecation notices.

This block is written and re-added by `next dev` — verify at `node_modules/next/dist/server/lib/generate-agent-files.js`. Removing it from a diff only re-creates the uncommitted change; committing it with your work keeps the tree clean.

<!-- END:nextjs-agent-rules -->
