# Exact flop saved-strategy binary format

The `solved-flop-sharded-v1` format represents a complete accepted conditional
flop-to-river policy. See [the saved-study contract](solved-spot-library.md) for
gates and [the acceptance ledger](accepted-solutions.md) for current artifact
identities. The first study's sizes are not corpus-wide totals.

## Export and verification

`npm run flops:build` trains/exports registered inputs. `npm run spots:verify`
checks source/catalog/manifest identity and freshly verifies the actual imported
policy. Both do offline computation; a successful metadata parse alone is not
the full native verification.

Only the frozen f32 average policy, action values and public tree are served.
The verifier independently enumerates compatible private deals/runouts and
recomputes both information-set best responses and action values. It checks
unavailable EV rows rather than substituting zero. Source, manifest, catalog
and content-address identities must agree.

## Manifest

The JSON manifest includes source input and hash, frozen-policy/action-value
hashes, exact starting ranges, root/node counts, verification summary, and
contiguous shard descriptors `{ start, count, sha256, bytes }`.

Node IDs are postorder: each child ID is lower than its parent and the root
is last. Ordered public arrivals and distinct betting histories stay distinct;
there is no lossy state merging. Each shard holds at most 128 nodes and 65,536
bytes. Decoder bounds are part of the existing contract.

## Binary layout

All numbers are little-endian. Header: ASCII `PSF1`, u32 start, u16 count.
Each record starts with u32 record-byte length and then:

- u8 tag: fold=0, showdown=1, chance=2, decision=3.
- u8 actor, or 255 when absent.
- u8 board length; five u8 card slots, unused slots=255.
- Two f64 total investments and two f64 current-street bets, in bb.
- u16 edge count; u16 combination-row count.
- Chance edges: u8 card, u32 child.
- Decision edges: u8 UTF-8 action-ID byte length, ID bytes, u8 action kind,
  f64 target, u32 child. Kinds: fold/check/call/bet/raise/all-in=0/1/2/3/4/5.
- Decision rows: canonical u16 combo key, u8 EV-availability flag, one f32
  probability per action and, only when available, one f32 EV per action.

No trailing bytes are allowed. Cards/combo keys retain repository identity.
Validate lengths, dimensions, finiteness, action arity, probability sums, cards,
combos and edge IDs before serving a node.

## Runtime preparation and failure behavior

`loadSolvedSpot` selects a lazy pinned runtime. Initial loading requests only
the manifest and root shard. Each downloaded shard is checked against exact
length/SHA-256. A 16-shard LRU bounds retained data; in-flight requests coalesce.
Retry explicitly reloads failed data.

`beginSpotAction` applies one legal action synchronously through the hand engine
so cards/history can appear immediately. `prepareSpotSession` resolves the
resulting immutable child/chance node before another decision or feedback.
Only the already-visible board selects chance edges; hidden deck/opponent
cards cannot select a policy early.

Retain the pending cursor on failure. Retry preparation, not the action itself,
and preserve the manifest version after cache eviction. No missing shard
permits a guessed/uniform policy or EV grade. Reveal private opponent cards only
at terminal review. The old synchronous `advanceSpot` deliberately rejects
this format to prevent an unprepared lookup.

Browser cache size is not offline training memory. Likewise, a static shard
format's acceptance is not evidence that the live resolver or future general
solver has the same quality, scope or latency.
