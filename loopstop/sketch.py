"""Turning any artifact into the vector the statistic consumes.

LoopStop touches the artifact only through inner products between updates, so
the whole extraction reduces to one recipe. An artifact is decomposed into a
set of parts, each part a name paired with a quantity, and the set is hashed
into a vector of fixed dimension, each quantity entering with the sign of its
name's hash.

Three kinds cover what a loop produces.

    text        a source file, a patch, prose      parts are runs of n tokens
                                                   (n = 1 in the paper), each
                                                   with the quantity one
    structured  JSON, a config, a syntax tree,     parts are root-to-leaf paths,
                a file tree                        each with its leaf's value
    numeric     a parameter vector                 parts are coordinate names,
                                                   each with its value as the quantity

A real artifact mixes them, and the decomposition handles that by carrying the
path down to a leaf and applying the leaf's own rule there.
"""
import hashlib
import re
import numpy as np

_TOK = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+|[^\sA-Za-z_0-9]")


def _h(key, salt=b""):
    # surrogatepass: a lone surrogate in a stored artifact (one TravelPlanner row) must hash, not raise
    d = hashlib.blake2b(salt + key.encode("utf-8", "surrogatepass"), digest_size=8).digest()
    n = int.from_bytes(d, "big")
    return n >> 1, 1.0 if (n & 1) else -1.0


def line_parts(s):
    """Whole lines of a piece of text, each carrying the quantity one. A coarser
    view than tokens, which keeps an edit inside one line from changing every
    coordinate the line's tokens occupy."""
    return [(l.strip(), 1.0) for l in (s or "").splitlines() if l.strip()]


def text_parts(s, n=1):
    """Token n-grams of a piece of text, each carrying the quantity one."""
    toks = _TOK.findall(s or "")
    if n == 1:
        return [(t, 1.0) for t in toks]
    return [(" ".join(toks[i:i + n]), 1.0) for i in range(max(0, len(toks) - n + 1))]


def numeric_parts(vec, names=None, scale=None):
    """Coordinates of a numeric artifact. Each coordinate is put through
    sign(z) log(1 + |z| / s) with s the coordinate's own scale, or one where
    that scale is zero, so a relative change of a given size is the same
    distance wherever the coordinate sits."""
    vec = np.asarray(vec, float).ravel()
    names = names or [f"c{i}" for i in range(len(vec))]
    scale = np.ones(len(vec)) if scale is None else np.abs(np.asarray(scale, float)).ravel()
    scale = np.where(scale > 0, scale, 1.0)
    z = np.sign(vec) * np.log1p(np.abs(vec) / scale)
    return list(zip(names, z.tolist()))


def structured_parts(obj, prefix="", n=1):
    """Root-to-leaf paths of a nested container, each step separated by a
    slash. A string leaf contributes its own token n-grams as one further step
    of the path, a number leaf contributes its value, and any other leaf
    contributes its printed form. Keys of a mapping are part of the path, the
    items of a list are named by their content and not by their index, and a
    list of numbers is a vector whose coordinates are named by their index."""
    out = []
    if isinstance(obj, dict):
        for k in sorted(obj):
            out += structured_parts(obj[k], f"{prefix}/{k}", n)
    elif isinstance(obj, (list, tuple)):
        if _all_numbers(obj):
            # a numeric vector, where the index is the coordinate's name
            out += numeric_parts(list(obj), names=[f"{prefix}[{i}]" for i in range(len(obj))])
        else:
            # a list of items is named by content and not by position, so an
            # insertion touches only the inserted item and a reordering costs
            # nothing, as with the tokens of a text
            for v in obj:
                out += structured_parts(v, f"{prefix}/[]", n)
    elif isinstance(obj, str):
        out += [(f"{prefix}/{p}", v) for p, v in text_parts(obj, n)]
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out += numeric_parts([float(obj)], names=[prefix])
    else:
        out.append((f"{prefix}={obj!r}", 1.0))
    return out


def sketch(parts, dim=256, salt=b"", normalize=False):
    """Hash a set of parts into `dim` coordinates, each quantity entering with the
    sign of its name's hash. The signs make the inner product of two sketches
    unbiased for the inner product of the exact quantity vectors, so a collision
    is as likely to cancel as to add."""
    v = np.zeros(dim)
    for key, val in parts:
        h, s = _h(key, salt)
        v[h % dim] += s * val
    if normalize:
        n = np.linalg.norm(v)
        if n > 0:
            v /= n
    return v


def embed(artifact, dim=256, kind=None, scale=None, names=None, n=1, salt=b"",
          normalize=None):
    """One artifact to one vector.

    `kind` is inferred when it is not given. `normalize` divides the sketch by
    its magnitude, which is what removes the size of the artifact from the update.
    Left unset it follows the parts, since counted parts (tokens, paths) make
    the magnitude grow with the size of the artifact and that size carries nothing
    about the quality, while numeric parts are values whose magnitude does.
    """
    if kind is None:
        if isinstance(artifact, str):
            kind = "text"
        elif isinstance(artifact, (dict, list, tuple)) and not _all_numbers(artifact):
            kind = "structured"
        else:
            kind = "numeric"
    if kind == "line":
        parts = line_parts(artifact)
        kind = "text"
    elif kind == "text":
        parts = text_parts(artifact, n)
    elif kind == "structured":
        parts = structured_parts(artifact, n=n)
    else:
        parts = numeric_parts(artifact, names=names, scale=scale)
    if normalize is None:
        normalize = kind in ("text", "structured")
    return sketch(parts, dim=dim, salt=salt, normalize=normalize)


def _all_numbers(x):
    try:
        return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x)
    except TypeError:
        return False


# ---------------------------------------------------------------- properties

def gram_from_distances(d2):
    """The inner products between consecutive updates, from squared distances
    between artifacts alone, by the polarization equality

        <x_{s+1}-x_s, x_{t+1}-x_t> = (D(s+1,t) + D(s,t+1) - D(s+1,t+1) - D(s,t)) / 2.

    `d2[i, j]` is the squared distance between artifact i and artifact j, and
    the result is the matrix of inner products between the updates.
    """
    d2 = np.asarray(d2, float)
    T = d2.shape[0] - 1
    G = np.zeros((T, T))
    for s in range(T):
        for t in range(T):
            G[s, t] = 0.5 * (d2[s + 1, t] + d2[s, t + 1] - d2[s + 1, t + 1] - d2[s, t])
    return G


def coherence_from_gram(G, lam=0.5):
    """The coherence computed from update inner products alone, with no
    embedding. Matches `detect.coherence` on the vectors that produced G."""
    T = G.shape[0]
    c = np.zeros(T)
    for t in range(T):
        w = lam ** np.arange(t, -1, -1)
        num = float(w @ G[:t + 1, :t + 1] @ w)
        den = float(np.sum(w) * np.sum(w * np.diag(G)[:t + 1]))
        c[t] = num / den if den > 0 else 0.0
    return c


# ----------------------------------------------- the update between two rounds
# The statistic touches an artifact only through inner products between updates,
# so the update is the only object that has to be defined, which is a weaker
# requirement than a sketch of the artifact and buys what a sketch cannot give.
# Summing what an alignment inserts and subtracting what it deletes returns the
# difference of the two sketches exactly, so an alignment never changes where a
# round went. It changes how large the round's update is, since content carried from
# one place to another is charged once as a deletion and once as an insertion
# while the difference of sketches cancels it and calls the round empty.

def diff_parts(before, after, kind=None, n=1):
    """What an alignment of the two artifacts inserts, deletes and carries.

    The third list holds the parts the alignment both inserted and deleted,
    which is content the round carried elsewhere without adding or removing it.
    """
    import difflib

    a = [k for k, _ in _named(before, kind, n)]
    b = [k for k, _ in _named(after, kind, n)]
    add, dele = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, a, b, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            dele += a[i1:i2]
        if tag in ("replace", "insert"):
            add += b[j1:j2]
    ca, cb = {}, {}
    for k in dele:
        ca[k] = ca.get(k, 0) + 1
    for k in add:
        cb[k] = cb.get(k, 0) + 1
    carried = []
    for k in set(ca) & set(cb):
        carried += [k] * min(ca[k], cb[k])
    return add, dele, carried, len(a), len(b)


def _kind_of(artifact, kind=None):
    if kind is not None:
        return kind
    if isinstance(artifact, str):
        return "text"
    if isinstance(artifact, (dict, list, tuple)) and not _all_numbers(artifact):
        return "structured"
    return "numeric"


def _named(artifact, kind=None, n=1):
    """The parts of an artifact in the order they occur, with the kind inferred."""
    kind = _kind_of(artifact, kind)
    if kind == "line":
        return line_parts(artifact)
    if kind == "text":
        return text_parts(artifact, n)
    if kind == "structured":
        return structured_parts(artifact, n=n)
    return numeric_parts(artifact)


def update(before, after, index, dim=256, kind=None, n=1, normalize=None):
    """The update of one round, u_t, from the two artifacts it lies between.

    The change is the difference of the two sets of parts, which is
    what the difference of two sketches gives and what an alignment gives when
    its insertions are summed and its deletions subtracted. On top of it, parts
    the alignment both inserted and deleted are hashed under a salt carrying the
    round index. Those are the content the round carried from one place to
    another, and the salt leaves them orthogonal to every other round, so they
    add to the magnitude of the round's update without adding to the distance
    between the ends of the path. That is what carrying a block elsewhere
    should contribute, namely a round that carried a great deal elsewhere and
    arrived nowhere.

    Parts whose quantity is a value rather than a count, which is what a numeric
    artifact produces, have no order to align, so the update is the difference of
    their quantities and nothing is added.
    """
    kind = _kind_of(after if after is not None else before, kind)
    pa, pb = _named(before, kind, n), _named(after, kind, n)
    ca, cb = {}, {}
    for k, v in pa:
        ca[k] = ca.get(k, 0.0) + v
    for k, v in pb:
        cb[k] = cb.get(k, 0.0) + v
    u = np.zeros(dim)
    for k in set(ca) | set(cb):
        d = cb.get(k, 0.0) - ca.get(k, 0.0)
        if d:
            h, sg = _h(k)
            u[h % dim] += sg * d
    # only a set of parts whose quantities are each the count one has an order
    # to align. Where a part's quantity is a value, a part of the same name on
    # both sides is the same part with a new quantity and not content carried elsewhere.
    counted = all(v == 1.0 for _, v in pa) and all(v == 1.0 for _, v in pb)
    if counted and kind in ("text", "line"):
        _, _, carried, na, nb = diff_parts(before, after, kind, n)
        salt = b"moved" + str(int(index)).encode()   # the salt is part of the sketch; keep it
        for k in carried:
            h, sg = _h(k, salt)
            u[h % dim] += sg
    if normalize is None:
        normalize = kind in ("text", "line", "structured")
    if normalize:
        # the size of an artifact of counted parts carries nothing about its
        # quality, so the update is taken relative to how large the artifact is
        u = u / np.sqrt(max(1.0, 0.5 * (len(pa) + len(pb))))
    return u


def path(artifacts, dim=256, **kw):
    """A path of artifacts as the accumulation of its updates.

    The statistic forms differences of the path, so any origin serves and the
    first round sits at zero.
    """
    x = np.zeros((len(artifacts), dim))
    for i in range(1, len(artifacts)):
        x[i] = x[i - 1] + update(artifacts[i - 1], artifacts[i], i, dim=dim, **kw)
    return x
