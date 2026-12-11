# Shortest Path Blitz

Fast exact shortest-path solver for the make.fun "Shortest Path Blitz:
Fastest Solver Wins" bounty. `main.py` (Python 3.13, standard library
only) reads the single case file from the input directory
(`MAKEFUN_INPUT_DIR`, falling back to `/input`) and writes one answer
per query to the matching `.out` file in the output directory
(`MAKEFUN_OUTPUT_DIR`, falling back to `/output`).

Approach: parse all integers in one C-level pass, pack each directed
edge into a single int (`target << 40 | weight`), group queries by
source, and run one Dijkstra per distinct source that stops as soon as
every target asked from that source is settled. Distances are exact
Python integers (answers may exceed 2^53); unreachable targets answer
-1. When all weights are small (<= 64) a bucket queue keyed by
distance replaces the binary heap, which is faster on many-ties
graphs. Distance/target arrays are reused across sources and reset
via touched-node lists instead of reallocating per source.
