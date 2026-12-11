"""Shortest Path Blitz solver.

Reads the single case file from the input directory (MAKEFUN_INPUT_DIR,
falling back to /input) and writes answers to the matching .out file in
the output directory (MAKEFUN_OUTPUT_DIR, falling back to /output).

Method: group queries by source, run one Dijkstra per distinct source,
stopping as soon as every target asked from that source is settled.
Distances are exact Python integers.  Edges are packed into single ints
(target << 40 | weight; weights are at most 10^12 < 2^40) to keep the
adjacency lists compact.  When every weight is small (<= 64) a bucket
queue keyed by distance replaces the binary heap, which wins on the
many-ties graphs where most relaxations share a distance.
"""

import os
from heapq import heappop, heappush

MASK = (1 << 40) - 1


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
        nums = list(map(int, fh.read().split()))

    n, m, q = nums[0], nums[1], nums[2]
    adj = [[] for _ in range(n)]
    max_w = 0
    i = 3
    end = 3 + 3 * m
    while i < end:
        u = nums[i]
        v = nums[i + 1]
        w = nums[i + 2]
        if u != v:  # a self-loop can never shorten a path (w >= 0)
            adj[u].append((v << 40) | w)
            if w > max_w:
                max_w = w
        i += 3

    # Group query indices by source: source -> [(target, answer_index)]
    by_source = {}
    for idx in range(q):
        s = nums[i]
        t = nums[i + 1]
        i += 2
        lst = by_source.get(s)
        if lst is None:
            by_source[s] = [(t, idx)]
        else:
            lst.append((t, idx))

    answers = [-1] * q
    dist = [-1] * n  # -1 = unreached; doubles as the answer for unreachable
    is_target = bytearray(n)
    small_w = max_w <= 64

    for s, queries in by_source.items():
        targets = {t for t, _ in queries}
        for t in targets:
            is_target[t] = 1
        remaining = len(targets)
        touched = [s]
        dist[s] = 0

        if small_w:
            buckets = {0: [s]}
            heap = [0]
            while heap and remaining:
                d = heappop(heap)
                nodes = buckets[d]
                while nodes and remaining:
                    u = nodes.pop()
                    if dist[u] != d:
                        continue
                    if is_target[u]:
                        remaining -= 1
                        if not remaining:
                            break
                    for code in adj[u]:
                        nd = d + (code & MASK)
                        v = code >> 40
                        dv = dist[v]
                        if dv < 0 or nd < dv:
                            if dv < 0:
                                touched.append(v)
                            dist[v] = nd
                            b = buckets.get(nd)
                            if b is None:
                                buckets[nd] = [v]
                                heappush(heap, nd)
                            else:
                                b.append(v)
                del buckets[d]
        else:
            heap = [(0, s)]
            push = heappush
            pop = heappop
            while heap:
                d, u = pop(heap)
                if dist[u] != d:
                    continue
                if is_target[u]:
                    remaining -= 1
                    if not remaining:
                        break
                for code in adj[u]:
                    nd = d + (code & MASK)
                    v = code >> 40
                    dv = dist[v]
                    if dv < 0 or nd < dv:
                        if dv < 0:
                            touched.append(v)
                        dist[v] = nd
                        push(heap, (nd, v))

        for t, idx in queries:
            answers[idx] = dist[t]
        for t in targets:
            is_target[t] = 0
        for u in touched:
            dist[u] = -1

    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(map(str, answers)))
        fh.write("\n")


if __name__ == "__main__":
    main()
