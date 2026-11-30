# Review of the studies: pass lines, written before any new run

Written 2026-11-29, before any new solve. Everything recomputed from stored rows before this file
was written is listed under "Already seen". Figures are % of the pot unless a line says otherwise.

## What is pinned

- Seed for every new draw and every resample: `20261129`. Bootstrap: 20,000 resamples of whole spots
  (a spot's players stay together), 95% interval.
- Net: `hu1a` (`A:\poker-pilot\models\hu1a_0.pt`, SHA-256 `d870d86e253af4e0…`).
- Solver builds, by SHA-256 prefix. Every run passes `--exe`; the hash is taken before and after.
  - stock: `C:\Users\DHutc\solver-bench\gtopen\target\release\gto-server.exe` `51d72c0c1397a9c4`
    (built 11-24, before the first local edit of 11-25)
  - research, before locks: `A:\poker-pilot\kit-target\release\gto-server.before-locks.exe` `abf1d7cac0df15cc`
  - research, current: `A:\poker-pilot\kit-target\release\gto-server.exe` `b8c1932985e6ce6b`
- Solver source: GTOpen `cb52f9a68` plus a local diff of 930 lines, SHA-256 `3c90a1c81ac301b6…`.
- A failed or unfinished solve is counted and listed, never dropped. A spot that fails counts against "holds".
- No run over 10 minutes, no fit and no data generation without asking first.

## Already seen (so not a test of anything below)

- Trace 1 stored rows, seed 1, 20 spots, 400 iterations: net 0.313 [0.232, 0.414], no net 5.863,
  floor 0.002, paired gain 5.550. Three spots above 0.5. Loss rises with stack depth (rank correlation +0.72).
- Trace 2 stored rows: every held-out set of the final nets has a mean between 1.61 and 2.08, each
  interval wholly above 1.5.
- TexasSolver's dump holds strategies only, no values.

## R0. Reproduction (heads-up)

`flop_search check --seed 1 --spots 3 --net hu1a --search cpu --iters 400 --no-down`, research build before locks.

- Pass: on each of the three spots, the two-player mean of "no net" and of "net" is within 0.05 of
  the stored row, and the floor row is within 0.05 of zero. (Two stored runs of the same spots differ by at most 0.034.)
- Fail: new runs are not comparable with the stored figures, and trace 1 can be at most "not shown".

## C1. New-seed spots with controls (heads-up)

10 spots, seed 20261129, tensor search, 400 iterations, GTOpen target 0.05, research build before
locks. Ten because that is what fits inside ten minutes; the stored run had 20.

- Known-good control (GTOpen's own flop strategy locked back in): two-player mean within 0.05 of zero on every spot.
- Known-bad control (every action equally often at every flop decision): mean over the spots at
  least 5.0, and above the net's row on every spot.
- Net: the project's own lines. Mean at most 0.5 is "works", at most 1.5 "usable". Its gain over
  "no net", paired by spot, must be more than 2 standard errors.
- Verdict for trace 1 (the claim: "works" at 400 iterations):
  - holds: new-seed mean at most 0.5 and the upper end of its interval at most 0.5
  - not shown: the interval contains 0.5, or R0 fails, or a control fails
  - contradicted: the lower end of the interval is above 0.5

## C2. Stock against research (heads-up)

The first 5 new-seed spots, full game to 0.05, on four servers in turn: stock, stock again, research
before locks, research current. Compared with stock's first run: both players' root value of every
hand (range-weighted mean difference), and the out-of-position player's loss with the known-bad strategy locked.

- Pass, per spot: research against stock is at most twice stock against stock, with 0.02 (values)
  and 0.05 (locked loss) as the smallest tolerances.

## C3. Stock against research (3-way label solves)

8 stored turn spots (`pilot_floor.pick(20, 20261129)[:8]`), the lean menu, target 0.15, 60 s cap, on
the card, same four servers. Stock returns only the first player's root values, so only those are compared.

- Pass: the mean over spots of research against stock is at most twice the mean of stock against
  stock, with 0.05 as the smallest tolerance. Unfinished solves are counted.

## C4. GTOpen's own tests on the research tree (ask first: likely over 10 minutes)

`cargo test -p solver` with its own `CARGO_TARGET_DIR`. Only tests that exist upstream count; the 79
lines the diff adds to `tests.rs` do not.

- Pass: every upstream test passes.

## C5. TexasSolver

Its dump has no values, so stored labels cannot be compared. The check is its flop strategy locked
into GTOpen's full game and scored by `flop_search.locked_loss`.

- First, on spot 1: both solvers' flop trees must hold the same actions at every node, amounts within
  1 chip of a 100-chip pot. `flop_search.MENU` is tried first, then the earlier benchmark's menu
  (33/75 flop bets, 75 later, 60% raises, 3 raises). No action is dropped or renormalised to make a
  fit. If neither tree matches: "could not be run".
- Then new-seed spots 1 to 3, TexasSolver to 0.1 (its own accuracy figure), at most 2,000 iterations.
- Pass, per player: loss at most twice TexasSolver's reported exploitability plus 0.05.

## C6. Three players, new seed (ask first: full 3-way games are 1 to 3 million nodes)

`flop_search3 check --full --seed 20261129 --spots 2`, research current.

- Known-good (GTOpen's own strategies locked back in): at most 0.3 for each player.
- Known-bad (every action equally often): the three-player mean at least 10.

## Trace 2 verdict (the claim: the study's own reading that the 3-way net misses both lines)

- holds: the per-spot rows give the logged means to 0.01, and every held-out set's interval lies above 1.5
- contradicted: any held-out set the nets were not chosen on has an interval wholly at or below 1.5
- New 3-way spots under a new seed need data generation, so none are drawn without asking. The sets
  no choice was made on (confirm, confirm2, confirm3) stand in, and they are this project's own, not an outside check.

## Trace 3. Coverage on recorded hands

- Every frame in `recordings/` is read again by the current reader and fed through the tracker and
  the advice path in order, on a solver of its own (stock build, a port the live HUD is not using).
- A decision of mine: a run of consecutive reads in one hand, on one street, with me to act and the
  hand's logged actions unchanged. It is rated on the run's last read.
- Level: what `confidence.rate()` returns for the chart the advice path gives. After the flop it is
  the level once the solve lands, waiting up to 30 s; still running then counts as "solving". So it
  is the best the screen could have shown, not what it showed at the moment.
- Verdict (the claim: a suggestion with a trust level at my decisions): holds if at least 9 in 10
  decisions get solved, caution or estimate; contradicted under 5 in 10; otherwise not shown. The split is reported as it falls.
- By eye: 30 frames drawn without replacement from the sorted list of every PNG with
  `numpy.random.default_rng(20261129)`, listed by path with what the reader read. No screen names are written anywhere in `data/review`.
