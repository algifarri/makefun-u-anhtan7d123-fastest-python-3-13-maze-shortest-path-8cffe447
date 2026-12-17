# SPDX-License-Identifier: MIT
"""Fastest maze shortest-path solver (pure Python 3.13, stdlib only).

Reads the mazes of one test from /input/<id>.in (mazes separated by one
empty line) and writes one answer per maze to /output/<id>.out: the
fewest moves from S to E, or -1 when E cannot be reached.

Method, per maze:
  * The block is translated in C speed to a byte grid where open cells
    are 0 and everything else (walls, newlines, S, E) is nonzero, then
    padded with a wall row above and below.  With stride W = C + 1 the
    newline at each row end blocks left/right wrap, and the padding
    blocks up/down wrap, so neighbours are plain offsets +-1 and +-W
    with no bounds checks.
  * On large, not-too-dense mazes a capped greedy depth-first walk that
    always prefers the neighbour reducing the Manhattan distance to E
    runs first.  Exhausting it proves -1; reaching E in exactly the
    Manhattan distance proves that optimum; reaching E at all gives an
    upper bound.  The cap bounds the wasted work when it fails.
  * With an upper bound whose ellipse band (cells that could lie on a
    better path) is small against the grid, a bidirectional BFS pruned
    by that bound finishes the job.
  * Otherwise a level-synchronous bidirectional BFS expanding the
    smaller frontier, neighbours unrolled, answers the maze.  First
    contact between the two searches is optimal: a marked cell of the
    other side adjacent to an expanding cell is always in that side's
    current frontier, so da + db + 1 is the shortest distance.
"""
from os import environ, listdir

# '.' -> 0 (open), 'S' -> 2, 'E' -> 3; '#' and '\n' keep their byte
# values, which are nonzero and distinct from 2 and 3, i.e. walls.
TAB = bytes.maketrans(b".SE", b"\x00\x02\x03")


def greedy(g, W, s, e, er, ec, h0, nbytes):
    """Greedy DFS toward E.  Returns a path length, -1 if the whole
    region of S was exhausted (E unreachable), or None if the pop cap
    was hit first.  er/ec are E's coordinates in the padded grid."""
    vis = bytearray(len(g))
    vis[s] = 1
    stack = [(s, 0)]
    pops = 0
    cap = 2 * h0 + 200
    lim = nbytes // 3 + 200
    if cap > lim:
        cap = lim
    while stack:
        c, d = stack.pop()
        pops += 1
        if pops > cap:
            return None
        r, col = divmod(c, W)
        dx = ec - col
        dy = er - r
        horiz = 1 if dx > 0 else -1
        vert = W if dy > 0 else -W
        # Push in reverse preference order: the axis with more ground
        # to cover first, then the other axis, then the two retreats.
        if (dx if dx >= 0 else -dx) >= (dy if dy >= 0 else -dy):
            order = (-horiz, -vert, vert, horiz)
        else:
            order = (-vert, -horiz, horiz, vert)
        nd = d + 1
        for off in order:
            n = c + off
            if n == e:
                return nd
            if not g[n] and not vis[n]:
                vis[n] = 1
                stack.append((n, nd))
    return -1


def bidir(g, W, s, e):
    """Level-synchronous bidirectional BFS, smaller frontier first."""
    fa = [s]
    fb = [e]
    da = db = 0
    while fa and fb:
        if len(fa) <= len(fb):
            nxt = []
            ap = nxt.append
            for c in fa:
                n = c - 1
                v = g[n]
                if not v:
                    g[n] = 2
                    ap(n)
                elif v == 3:
                    return da + db + 1
                n = c + 1
                v = g[n]
                if not v:
                    g[n] = 2
                    ap(n)
                elif v == 3:
                    return da + db + 1
                n = c - W
                v = g[n]
                if not v:
                    g[n] = 2
                    ap(n)
                elif v == 3:
                    return da + db + 1
                n = c + W
                v = g[n]
                if not v:
                    g[n] = 2
                    ap(n)
                elif v == 3:
                    return da + db + 1
            fa = nxt
            da += 1
        else:
            nxt = []
            ap = nxt.append
            for c in fb:
                n = c - 1
                v = g[n]
                if not v:
                    g[n] = 3
                    ap(n)
                elif v == 2:
                    return da + db + 1
                n = c + 1
                v = g[n]
                if not v:
                    g[n] = 3
                    ap(n)
                elif v == 2:
                    return da + db + 1
                n = c - W
                v = g[n]
                if not v:
                    g[n] = 3
                    ap(n)
                elif v == 2:
                    return da + db + 1
                n = c + W
                v = g[n]
                if not v:
                    g[n] = 3
                    ap(n)
                elif v == 2:
                    return da + db + 1
            fb = nxt
            db += 1
    return -1


def pruned(g, W, s, e, sr, sc, er, ec, ub):
    """Bidirectional BFS that never enqueues a cell which cannot lie
    on a path shorter than the known upper bound ub: a neighbour at
    distance d + 1 with Manhattan distance h to the far end is kept
    only when d + 1 + h < ub.  In slack terms (ub - d - h of the
    expanding cell) a step toward the far end keeps the slack and a
    step away costs 2, so away steps need slack > 2.  Pruned cells
    stay open for the other side.  Exhaustion proves ub optimal."""
    fa = [s]
    fb = [e]
    # Packed (dx, dy) to the far end, each biased by 2048 into 12 bits.
    pa = [((ec - sc) + 2048) << 12 | ((er - sr) + 2048)]
    pb = [((sc - ec) + 2048) << 12 | ((sr - er) + 2048)]
    da = db = 0
    while fa and fb:
        if len(fa) <= len(fb):
            nxt = []
            ap = nxt.append
            pn = []
            pp = pn.append
            base = ub - da
            for c, code in zip(fa, pa):
                dx = (code >> 12) - 2048
                dy = (code & 4095) - 2048
                away = base - abs(dx) - abs(dy) > 2
                n = c - 1
                v = g[n]
                if not v:
                    if dx < 0 or away:
                        g[n] = 2
                        ap(n)
                        pp(code + 4096)
                elif v == 3:
                    r = da + db + 1
                    return r if r < ub else ub
                n = c + 1
                v = g[n]
                if not v:
                    if dx > 0 or away:
                        g[n] = 2
                        ap(n)
                        pp(code - 4096)
                elif v == 3:
                    r = da + db + 1
                    return r if r < ub else ub
                n = c - W
                v = g[n]
                if not v:
                    if dy < 0 or away:
                        g[n] = 2
                        ap(n)
                        pp(code + 1)
                elif v == 3:
                    r = da + db + 1
                    return r if r < ub else ub
                n = c + W
                v = g[n]
                if not v:
                    if dy > 0 or away:
                        g[n] = 2
                        ap(n)
                        pp(code - 1)
                elif v == 3:
                    r = da + db + 1
                    return r if r < ub else ub
            fa = nxt
            pa = pn
            da += 1
        else:
            nxt = []
            ap = nxt.append
            pn = []
            pp = pn.append
            base = ub - db
            for c, code in zip(fb, pb):
                dx = (code >> 12) - 2048
                dy = (code & 4095) - 2048
                away = base - abs(dx) - abs(dy) > 2
                n = c - 1
                v = g[n]
                if not v:
                    if dx < 0 or away:
                        g[n] = 3
                        ap(n)
                        pp(code + 4096)
                elif v == 2:
                    r = da + db + 1
                    return r if r < ub else ub
                n = c + 1
                v = g[n]
                if not v:
                    if dx > 0 or away:
                        g[n] = 3
                        ap(n)
                        pp(code - 4096)
                elif v == 2:
                    r = da + db + 1
                    return r if r < ub else ub
                n = c - W
                v = g[n]
                if not v:
                    if dy < 0 or away:
                        g[n] = 3
                        ap(n)
                        pp(code + 1)
                elif v == 2:
                    r = da + db + 1
                    return r if r < ub else ub
                n = c + W
                v = g[n]
                if not v:
                    if dy > 0 or away:
                        g[n] = 3
                        ap(n)
                        pp(code - 1)
                elif v == 2:
                    r = da + db + 1
                    return r if r < ub else ub
            fb = nxt
            pb = pn
            db += 1
    return ub


def solve(block):
    nl = block.find(b"\n")
    C = nl if nl >= 0 else len(block)
    W = C + 1
    s = block.find(b"S")
    e = block.find(b"E")
    sr, sc = divmod(s, W)
    er, ec = divmod(e, W)
    h0 = abs(er - sr) + abs(ec - sc)
    if h0 == 1:
        return 1
    g = bytearray(b"#" * W)
    g += block.translate(TAB)
    g += b"#" * W
    s += W
    e += W
    ub = None
    nbytes = len(block)
    if nbytes >= 4000:
        # Strided sample estimates wall density in C speed; dense
        # mazes (perfect mazes sit near 50% walls) skip the greedy
        # walk, which would only burn its cap there.
        samp = block[::997]
        if samp.count(b"#") * 100 <= 34 * len(samp):
            ub = greedy(g, W, s, e, er + 1, ec, h0, nbytes)
            if ub == -1 or ub == h0:
                return ub
    # Prune only when the ellipse of cells that could beat ub is
    # small against the grid; a wide band costs more per cell than
    # the plain search saves.
    if ub is not None and ub * ub * (ub * ub - h0 * h0) < nbytes * nbytes // 2:
        return pruned(g, W, s, e, sr, sc, er, ec, ub)
    return bidir(g, W, s, e)


def main():
    inp = environ.get("MAKEFUN_INPUT_DIR", "/input")
    out = environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = listdir(inp)[0]
    with open(inp + "/" + name, "rb") as fh:
        data = fh.read()
    answers = [solve(block) for block in data.split(b"\n\n")]
    stem = name[:-3] if name.endswith(".in") else name
    with open(out + "/" + stem + ".out", "wb") as fh:
        fh.write(("\n".join(map(str, answers)) + "\n").encode())


main()
