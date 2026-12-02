# Nonogram solver

A nonogram (paint-by-numbers) solver in a single dependency-free `main.ts` (Node 22).

For each instance under the input directory it reads `puzzle.txt` — width and
height, then every row's block lengths, then every column's — and writes a
`solution.txt` grid of `#` and `.` cells that satisfies every clue.

How it solves:

- **Line solving.** Each row and column is solved exactly by dynamic
  programming over every placement of its blocks that agrees with the cells
  already known: a cell filled (or emptied) by *every* consistent placement is
  decided. Lines are re-solved across the grid until nothing new is learned.
- **Search.** The generator keeps only puzzles that line solving alone cannot
  finish, so the cells left open are settled by depth-first search over the
  most constrained open cells: guess, propagate, backtrack on contradiction.
- **Annealing.** The largest puzzles carry so much slack per line that
  propagation stalls almost at once and exact search cannot finish. Those go
  to an annealer: every line is repeatedly re-placed by a placement sampled
  against the current grid with probability falling in the number of cells it
  would flip, while the temperature sinks; a grid whose lines all match their
  clues exactly is accepted (and re-verified before it is written out).

Every budget — search nodes, annealing sweeps — is fixed by the puzzle alone,
never by the clock, and the annealer's randomness comes from fixed seeds, so
repeated runs write byte-identical answers.

## Run it

```sh
MAKEFUN_INPUT_DIR=<input dir> MAKEFUN_OUTPUT_DIR=<output dir> node main.ts
```

Without the environment variables it reads `/input` and writes `/output`,
one `<id>/solution.txt` per instance.
