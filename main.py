"""Shortest Path Blitz solver.

Reads the single case file from the input directory (MAKEFUN_INPUT_DIR,
falling back to /input) and writes answers to the matching .out file in
the output directory (MAKEFUN_OUTPUT_DIR, falling back to /output).

Method: group queries by source, run one Dijkstra per distinct source,
stopping as soon as every target asked from that source is settled.
Distances are exact Python integers.  Edges are packed into single ints
(target << 40 | weight; weights are at most 10^12 < 2^40) to keep the
adjacency lists compact.  When every weight is small (<= 64) a bucket
queue replaces the binary heap, which wins on the many-ties graphs
where most relaxations share a distance.

Revision pass (profiled on max-size synthetic cases: 25k nodes, 60k
edges, 50k queries): even a no-edges case spent most of its time
outside Dijkstra, so this pass optimises the whole pipeline, not just
the search --
  * parsing: the input grammar is fixed (decimal integers separated by
    single spaces / LF), so the bytes are translated to a JSON array
    and parsed by CPython's C scanner (_json, ~0.5 ms to import,
    unlike json's ~10 ms), with a plain map(int, split) fallback if
    the scanner is unavailable or the input deviates from the grammar;
  * adjacency build and query grouping iterate over strided slices
    with zip/setdefault instead of manual index arithmetic, and a
    single-source query set (detected with a C-level count) is grouped
    by one C-level zip;
  * the small-weight bucket queue is a circular array of buckets
    (size a power of two above the max weight, so indexing is a mask
    AND) plus a heap of the distinct pending distances, instead of a
    dict keyed by distance -- pending distances always lie within
    max_w of the distance being drained, so a bucket slot is only
    reused after its previous distance has been fully drained;
  * dist is reallocated per source (C-speed) when sources * n is
    small, instead of tracking and resetting touched nodes in Python;
    the touched-list reset is kept for many-source cases;
  * a source whose only target is itself answers 0 without a search,
    and the no-edges case answers directly without grouping/search;
  * hot-loop globals (MASK, heappush/heappop) are bound to locals.
Tuple adjacency and packed-integer heap entries were also tried and
measured slower than packed edges / tuple heap entries, so those stay.
"""

import os
from heapq import heappop, heappush

try:
    from _json import make_scanner as _make_scanner

    def _reject_constant(_name):
        raise ValueError("non-numeric token")

    class _ScannerContext:
        object_hook = None
        object_pairs_hook = None
        parse_float = float
        parse_int = int
        parse_constant = staticmethod(_reject_constant)
        strict = True
        memo = {}

    _scan = _make_scanner(_ScannerContext())
except Exception:  # pragma: no cover - _json is in every CPython build
    _scan = None

MASK = (1 << 40) - 1
_SEPARATORS = bytes.maketrans(b" \n", b",,")


def _parse(data):
    """Parse the fixed integer grammar; fall back to split/map on any
    deviation (tabs, repeated spaces, missing _json, ...)."""
    try:
        text = "[" + data.rstrip().translate(_SEPARATORS).decode() + "]"
        nums, end = _scan(text, 0)
        if end != len(text) or len(nums) < 3:
            raise ValueError("trailing data")
        if len(nums) != 3 + 3 * nums[1] + 2 * nums[2]:
            raise ValueError("token count mismatch")
        return nums
    except Exception:
        return list(map(int, data.split()))


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    if name is None:  # fall back to whatever single file is present
        name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = _parse(fh.read())

    n, m, q = nums[0], nums[1], nums[2]
    end = 3 + 3 * m

    if m == 0:
        # No edges: only a query from a node to itself is reachable.
        answers = [0 if s == t else -1
                   for s, t in zip(nums[end::2], nums[end + 1::2])]
    else:
        answers = _solve(n, m, q, end, nums)

    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(map(str, answers)))
        fh.write("\n")


def _solve(n, m, q, end, nums):
    adj = [[] for _ in range(n)]
    max_w = 0
    for u, v, w in zip(nums[3:end:3], nums[4:end:3], nums[5:end:3]):
        if u != v:  # a self-loop can never shorten a path (w >= 0)
            adj[u].append((v << 40) | w)
            if w > max_w:
                max_w = w

    # Group query indices by source: source -> [(target, answer_index)]
    sources = nums[end::2]
    if q and sources.count(sources[0]) == q:
        by_source = {sources[0]: list(zip(nums[end + 1::2], range(q)))}
    else:
        by_source = {}
        for idx, (s, t) in enumerate(zip(sources, nums[end + 1::2])):
            by_source.setdefault(s, []).append((t, idx))

    answers = [-1] * q
    dist = [-1] * n  # -1 = unreached; doubles as the answer for unreachable
    is_target = bytearray(n)
    small_w = max_w <= 64
    # Reallocating dist (C-speed) beats tracking+resetting touched
    # nodes when sources * n is small; otherwise track touched nodes.
    realloc = len(by_source) * n <= 200000
    mask = MASK
    push = heappush
    pop = heappop
    # Circular bucket size: a power of two above max_w (see docstring).
    bsize = 1 << max_w.bit_length()
    bmask = bsize - 1

    for s, queries in by_source.items():
        targets = {t for t, _ in queries}
        if targets == {s}:
            for _t, idx in queries:
                answers[idx] = 0
            continue
        for t in targets:
            is_target[t] = 1
        remaining = len(targets)
        if realloc:
            dist = [-1] * n
            touched = None
        else:
            touched = [s]
        dist[s] = 0

        if small_w:
            buckets = [[] for _ in range(bsize)]
            buckets[0].append(s)
            heap = [0]  # distinct distances with a non-empty bucket
            while heap and remaining:
                d = pop(heap)
                nodes = buckets[d & bmask]
                while nodes and remaining:
                    u = nodes.pop()
                    if dist[u] != d:
                        continue
                    if is_target[u]:
                        remaining -= 1
                        if not remaining:
                            break
                    for code in adj[u]:
                        nd = d + (code & mask)
                        v = code >> 40
                        dv = dist[v]
                        if dv < 0 or nd < dv:
                            if dv < 0 and touched is not None:
                                touched.append(v)
                            dist[v] = nd
                            b = buckets[nd & bmask]
                            if not b:
                                push(heap, nd)
                            b.append(v)
        else:
            heap = [(0, s)]
            while heap:
                d, u = pop(heap)
                if dist[u] != d:
                    continue
                if is_target[u]:
                    remaining -= 1
                    if not remaining:
                        break
                for code in adj[u]:
                    nd = d + (code & mask)
                    v = code >> 40
                    dv = dist[v]
                    if dv < 0 or nd < dv:
                        if dv < 0 and touched is not None:
                            touched.append(v)
                        dist[v] = nd
                        push(heap, (nd, v))

        for t, idx in queries:
            answers[idx] = dist[t]
        for t in targets:
            is_target[t] = 0
        if touched is not None:
            for u in touched:
                dist[u] = -1

    return answers


if __name__ == "__main__":
    main()
