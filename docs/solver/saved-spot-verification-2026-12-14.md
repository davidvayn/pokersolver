# Saved-spot release verification

The full `npm run spots:verify` check took **42.54 seconds**, down from
327.45 seconds on the same Apple M5. Every one of the 37 reports matched.
This is a build-time improvement. It does not change study policies, online
solve speed, betting menus or the strength of play.

## Measurements

One serial local release run per variant on macOS 26.5.1 with Rust 1.97.1
and Node 26.3.0. The complete run used the old binary first. Two separate
direct CLI comparisons used the new binary first. Each command ran in a
fresh process with normal filesystem caching. Memory is peak resident
size reported by macOS `/usr/bin/time -l`, in decimal MB. The full command
includes Node, manifest and shard I/O. Compilation is excluded.

| Workload | Previous | Combined | Speedup | Previous peak | Combined peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 rivers, 4 turns, 29 flops | 327.45 s | 42.54 s | 7.70× | 620.6 MB | 429.9 MB |
| flop-20bb-eight-rainbow | 16.82 s | 1.51 s | 11.14× | 421.0 MB | 159.9 MB |
| flop-100bb-deeper | 8.39 s | 3.13 s | 2.68× | 620.4 MB | 429.8 MB |

The regular verifier still compares every unrounded Rust report with both
the manifest and the catalog. Both direct CLI comparisons also returned
byte-identical JSON. The flop library covered 74,834 shards, 9,575,232
public nodes, 3,925,940 decision nodes, 17,421 compatible private deals
and 34,493,580 ordered runouts. No study was regenerated or skipped.

## Why it is faster

- Import builds the legal game and hand rows without allocating regrets,
  strategy sums or a training equity table. Array dimensions come directly
  from the legal hands and actions. The original structural limits still apply.
- For each player and holding, one traversal computes the frozen profile,
  best response and conditional action values using the same opponent reach.
  The response maximizes **after** accumulating compatible opponent holdings.
  It still considers every own action, even when assigned zero probability.
- Showdowns use independently evaluated hand ranks. An unordered final
  board contributes to both turn orders and to the flop all-in value.
  Exact win counts are checked against 990 unordered flop runouts, 44
  rivers per legal turn and one outcome per complete board. Ordered public
  states and their policies remain separate.
- The former scalar implementation is a test oracle. Tests compare profile
  and response values, reachable and unavailable rows, action counts and
  maximum EV error. A damaged EV with recomputed file checksums must still
  fail numerical verification. Existing probability, EV, response, zero-sum,
  time, checksum, state and frozen identity checks remain in force.

## Reproduce

Run from the repository root on the previous revision
`a9d0624dee675b53abf23a8cd8cff564cfb4d56d` and on the optimized revision.
Use a different output directory for each run. Compare stdout files with
`cmp`. The full command's stdout SHA-256 was
`5c9072ecd4ca2237fc81bfcbeba2a1aba0eb06a18a8f7023224ea9c626bd8c73`
on this machine. The npm banner may differ across environments.

```sh
D=$(mktemp -d)
cargo build --release --locked --manifest-path preflop-solver/Cargo.toml
/usr/bin/time -l npm run spots:verify >"$D/library.txt"
for id in flop-20bb-eight-rainbow flop-100bb-deeper; do
  path=$(node -p "require('./data/solved-spots/flop-catalog.json').find(e=>e.id==='$id').url")
  /usr/bin/time -l preflop-solver/target/release/preflop-solver \
    solved-flop-verify --manifest "public$path" >"$D/$id.json"
done
cargo test --release --locked --manifest-path preflop-solver/Cargo.toml
```
