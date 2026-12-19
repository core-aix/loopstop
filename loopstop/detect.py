"""The coherence statistic, LoopStop, and every rule compared with it in the paper.

Nothing here touches the true quality. A rule takes the artifact path and
the accept indicator and returns the round at which it declares the loop
settled. Every constant LoopStop uses is in closed form.
"""
import numpy as np


# ------------------------------------------------------------- the statistic

def coherence(x, lam=0.8, floor=1e-300):
    """c_t = ||M_t||^2 / (z_t V_t) for t = 0..T-2, with

        M_t = sum_j lam^j u_{t-j},   V_t = sum_j lam^j ||u_{t-j}||^2,
        z_t = sum_j lam^j,           u_t = x_{t+1} - x_t.

    Also returns V_t / z_t, the mean squared magnitude of one round's update.
    """
    u = np.diff(np.asarray(x, float), axis=0)
    T, m = u.shape
    M = np.zeros(m)
    V = 0.0
    z = 0.0
    c = np.zeros(T)
    v = np.zeros(T)
    for t in range(T):
        M = lam * M + u[t]
        V = lam * V + float(u[t] @ u[t])
        z = lam * z + 1.0
        c[t] = float(M @ M) / (z * V + floor) if V > 0 else 0.0
        v[t] = V / z
    return c, v


def rest_level(lam, t=None):
    """w_t in the paper, the settled coherence: the expected coherence
    of a path whose updates share no direction. With no round index this is the
    limit c_0 = (1 - lam) / (1 + lam)."""
    c0 = (1.0 - lam) / (1.0 + lam)
    if t is None:
        return c0
    p = lam ** (np.asarray(t, float) + 1.0)
    return c0 * (1.0 + p) / (1.0 - p)


def progress_ratio(c, lam, t=None):
    """r_t = ||mu||^2 / tr(Sigma), the signal-to-noise ratio of the updates, inverted
    from c = (r + w_t) / (r + 1)."""
    w = rest_level(lam, t)
    return np.clip((c - w) / np.clip(1.0 - c, 1e-9, None), 0.0, None)


def effective_dimension(x, lo=1.0, hi=32.0, prior=2.0, n_prior=4.0):
    """m_t, the number of directions the updates spread over at each round, from
    the first two moments of the squared magnitude of the updates up to that round,
    since ||u||^2 has mean m s^2 and variance 2 m s^4 when the updates are isotropic
    in m directions. Only updates already seen enter m_t, so the estimate is
    available to a rule running online.
    """
    u = np.diff(np.asarray(x, float), axis=0)
    s = (u * u).sum(1)
    n = np.arange(1, len(s) + 1)
    m1 = np.cumsum(s) / n
    m2 = np.cumsum(s * s) / n
    var = np.clip(m2 - m1 ** 2, 1e-300, None)
    est = np.clip(np.where(m1 > 0, 2.0 * m1 ** 2 / var, prior), lo, hi)
    return (n_prior * prior + n * est) / (n_prior + n)


def normalized(x, lam=0.8):
    """y_t = c_t / w_t, which has mean one on a path whose updates share no direction."""
    c, v = coherence(x, lam)
    return c / rest_level(lam, np.arange(len(c))), c, v


def log_ratio(y, m, theta):
    """log of the settled density over the working density at y, for the two
    laws Gamma(m/2, 2/m) and Gamma(m/2, 2 theta/m)."""
    return 0.5 * m * (np.log(theta) - y * (1.0 - 1.0 / theta))


# -------------------------------------------------------------------- rules
# Each returns the round at which the loop is declared settled. A rule that
# never fires returns the horizon, so it pays for every round.

def fixed_budget(tr, n=20):
    return int(min(n, len(tr["q"]) - 1))


def patience(tr, k=10):
    a = tr["a"]
    run = 0
    for t in range(len(a)):
        run = run + 1 if a[t] == 0 else 0
        if run >= k:
            return t
    return len(a) - 1


def update_magnitude_patience(tr, k=10, rel=0.05):
    """Patience on the magnitude of the updates: stop after `k` rounds in a row
    whose update magnitude is at most `rel` times the largest seen so far."""
    u = np.linalg.norm(np.diff(np.asarray(tr["x"], float), axis=0), axis=1)
    run, big = 0, 0.0
    for t in range(len(u)):
        big = max(big, u[t])
        run = run + 1 if (big > 0 and u[t] <= rel * big) else 0
        if run >= k:
            return t + 1
    return len(tr["q"]) - 1


def cusum_admission(tr, drop=0.3, thresh=4.0, warm=5):
    a = tr["a"]
    warm = min(warm, len(a) - 1)
    nu0 = float(np.clip(a[:warm].mean(), 1e-3, 1 - 1e-3))
    nu1 = float(np.clip(drop * nu0, 1e-3, 1 - 1e-3))
    s = 0.0
    for t in range(warm, len(a)):
        s = max(0.0, s + (np.log(nu1 / nu0) if a[t] == 1
                          else np.log((1 - nu1) / (1 - nu0))))
        if s >= thresh:
            return t
    return len(a) - 1


def score(y, kappa):
    """The contribution of a round, kappa - y_t. Its mean is at least kappa - 1
    once the loop has settled, where the mean of y_t is at most one, and it is
    negative while the signal-to-noise ratio of the updates keeps the mean of y_t
    above kappa. No shape of the update law enters."""
    return kappa - y


def fixed_reference_stop(tr, lam=0.5, thresh=8.0, kappa=2.0, warm=3):
    """The earlier rule with a fixed reference value, on the round clock (an
    ablation in the paper). Each round adds kappa - y_t, the sum
    is floored at zero by Page's rule, and the loop stops when the sum crosses
    `thresh`."""
    y = normalized(tr["x"], lam)[0]
    s = 0.0
    for t in range(warm, len(y)):
        s = max(0.0, s + score(y[t], kappa))
        if s >= thresh:
            return t + 1
    return len(tr["q"]) - 1


def fixed_reference_stop_gamma(tr, lam=0.8, thresh=8.0, theta=6.0, warm=2, m=None):
    """The earlier form of `fixed_reference_stop`, whose score is the log
    likelihood ratio of two Gamma laws. Kept for the record and used by no reported number."""
    y = normalized(tr["x"], lam)[0]
    m = np.full(len(y), float(m)) if m else effective_dimension(tr["x"])
    s = 0.0
    for t in range(warm, len(y)):
        s = max(0.0, s + log_ratio(y[t], m[t], theta))
        if s >= thresh:
            return t + 1
    return len(tr["q"]) - 1


def bocpd(tr, lam=0.8, hazard=1 / 50.0, thresh=0.8, warm=2, cap=300, m=None):
    """Adams and MacKay's run-length filter on the same observation, with a
    Gamma emission whose mean is estimated inside the current run. It declares
    a settling once a young run holds the mass and its mean sits at the value a
    walk with no direction gives."""
    y = normalized(tr["x"], lam)[0]
    m = np.full(len(y), float(m)) if m else effective_dimension(tr["x"])
    T = len(y)
    logR = np.array([0.0])
    sums = np.array([0.0])
    ns = np.array([0.0])
    for t in range(T):
        est = np.clip(np.where(ns > 0, sums / np.maximum(ns, 1.0), 1.0), 1e-3, None)
        lp = 0.5 * m[t] * (-np.log(est) - y[t] / est)
        grow = logR + lp + np.log1p(-hazard)
        new = float(np.logaddexp.reduce(logR + lp + np.log(hazard)))
        logR = np.r_[new, grow]
        logR -= np.logaddexp.reduce(logR)
        sums = np.r_[0.0, sums + y[t]]
        ns = np.r_[0.0, ns + 1.0]
        if len(logR) > cap:
            logR, sums, ns = logR[:cap], sums[:cap], ns[:cap]
            logR -= np.logaddexp.reduce(logR)
        if t >= warm:
            k = min(len(ns) - 1, 15)
            if np.exp(logR)[:min(len(logR), 15)].sum() > thresh \
               and ns[1:k + 1].sum() > 0 \
               and sums[1:k + 1].sum() / ns[1:k + 1].sum() < 1.0:
                return t + 1
    return len(tr["q"]) - 1


def settle(tr, lam=0.8, hazard=1 / 60.0, thresh=0.99, theta=6.0, warm=2,
           m=None, use_admission=False, spike=0.5, adm_warm=8, revive=0.0,
           trace=False):
    """The Bayesian reading of `fixed_reference_stop`. A geometric prior on the
    round at which the updates stop sharing a direction turns the same per-round
    contribution into a posterior, and `use_admission` adds the applied indicator as a second
    channel. With `revive` at zero the settled state absorbs, which is the
    stopping rule. A positive `revive` lets the loop return to working, which
    turns the same recursion into a monitor whose posterior tracks instead of
    latching.
    """
    y = normalized(tr["x"], lam)[0]
    m = np.full(len(y), float(m)) if m else effective_dimension(tr["x"])
    T = len(y)
    a = tr["a"]
    nu0 = None
    n1 = n0 = 0.0
    pi = 0.0
    post = np.zeros(T)
    fired = len(tr["q"]) - 1
    got = False
    for t in range(T):
        if t < warm:
            post[t] = pi
            continue
        lr = log_ratio(y[t], m[t], theta)
        if use_admission:
            if t < adm_warm:
                n1 += a[t]
                n0 += 1 - a[t]
            else:
                if nu0 is None:
                    nu0 = float(np.clip(n1 / max(n1 + n0, 1.0), 1e-3, 1 - 1e-3))
                p1 = float(np.clip(spike * nu0 + (1 - spike) * nu0 / 2.0, 1e-6, 1 - 1e-6))
                lr += (np.log(p1) - np.log(nu0)) if a[t] == 1 \
                    else (np.log1p(-p1) - np.log1p(-nu0))
        pred = pi * (1 - revive) + (1 - pi) * hazard
        odds = pred / max(1 - pred, 1e-300) * np.exp(np.clip(lr, -700, 700))
        pi = odds / (1.0 + odds) if np.isfinite(odds) else 1.0
        post[t] = pi
        if not got and t >= warm and pi >= thresh:
            fired, got = t + 1, True
            if not trace:
                break
    if trace:
        return fired, post, y
    return int(fired)




# ------------------------------------------------------------ a family of views
# Choosing one view is a choice the loop cannot make for us, so the rule is
# run over a family of views at once (Algorithm 2, Appendix D of the paper).
# The hypothesis is that no view of the family shows a common direction, and
# the round's contribution is therefore the smallest that any view offers.

def accumulating(view_parts):
    """Whether a view only ever adds. `view_parts[t]` maps a part's name to its
    quantity at round t. A view that changes at some round and never lowers the
    quantity of a name can only keep growing, so its coherence never reaches the
    settled coherence and the rule could never fire while it is admitted. Returned as
    the first round at which the view is known to remove something, or None."""
    changed = False
    for a, b in zip(view_parts[:-1], view_parts[1:]):
        keys = set(a) | set(b)
        if any(abs(b.get(k, 0.0) - a.get(k, 0.0)) > 1e-12 for k in keys):
            changed = True
        if any(b.get(k, 0.0) < a.get(k, 0.0) - 1e-12 for k in keys):
            return False
    return changed


def unconditional(x, a, n_min=10, thresh=0.5):
    """Whether a view changes without regard to the loop's decision. The share of
    a view's change that the accept decision accounts for is

        1 - (mean ||u||^2 on rejected rounds) / (mean ||u||^2 on accepted rounds),

    which is one for what the evaluator gates and zero for what it does not.
    Returns None when the loop rejected too little for the share to be defined,
    in which case the view is kept."""
    u = np.linalg.norm(np.diff(np.asarray(x, float), axis=0), axis=1) ** 2
    acc, rej = u[np.asarray(a)[1:] == 1], u[np.asarray(a)[1:] == 0]
    if len(rej) < n_min or acc.mean() <= 0:
        return None
    return float(np.clip(1 - rej.mean() / acc.mean(), 0.0, 1.0)) < thresh


def admissible(views, parts, a, thresh=0.5):
    """The two admission checks of Algorithm 2 (Appendix D). A view is dropped when it only
    ever adds, or when it changes without regard to the loop's decision."""
    keep = []
    for k, (x, p) in enumerate(zip(views, parts)):
        if accumulating(p):
            continue
        if unconditional(x, a, thresh=thresh):
            continue
        keep.append(k)
    return keep or list(range(len(views)))


def family_test(trs, lam=0.5, thresh=8.0, kappa=2.0, warm=3, horizon=None,
                admit=None, trace=False):
    """`trs` is a list of views of one trajectory, all sharing its rounds. Each
    round contributes the smallest per-view score over the admitted views, so a
    view that still shows a direction holds the rule back. `admit` is a
    boolean per view, and a view left out is one the first admission check
    found to only ever add. An earlier form, used by no reported number."""
    keep = [i for i in range(len(trs)) if (admit is None or admit[i])] or list(range(len(trs)))
    ys = [normalized(trs[i], lam)[0] for i in keep]
    T = min(len(y) for y in ys)
    horizon = horizon or T + 1
    total, out, fired, got = 0.0, np.zeros(T), horizon - 1, False
    for t in range(warm, T):
        step = min(score(y[t], kappa) for y in ys)
        total = max(0.0, total + step)
        out[t] = total
        if not got and total >= thresh:
            fired, got = t + 1, True
            if not trace:
                break
    return (fired, out) if trace else int(fired)


def selection_price(k, m, theta, s_grid=None):
    """The amount the mean per-round contribution falls when the family has `k`
    members, from the bound

        E max_k Y_k  <=  inf_s [ log k - (m/2) log(1 - 2s/m) ] / s,

    with each Y_k of mean one under no common direction."""
    s_grid = s_grid if s_grid is not None else np.linspace(1e-4, 0.499 * m, 4000)
    bound = np.min((np.log(max(k, 1)) - (m / 2) * np.log1p(-2 * s_grid / m)) / s_grid)
    return 0.5 * m * (1 - 1 / theta) * max(bound - 1.0, 0.0)


# ------------------------------------------------- earlier forms of the rule
# The forms that preceded Algorithm 1, kept for the record and used by no
# reported number. Each sees only the artifact path and the accept indicator,
# keeps constant memory per round, and has one free threshold named in its
# docstring.

def change_coherence(x, lam=0.5, floor=1e-300):
    """The coherence on the change clock. Rounds whose update is zero, which are
    the rejected rounds of a gated loop, are left out of every sum, so under
    no common direction the mean of c_k after k changes is w_k of `rest_level`
    whatever the share of rejections. Returns, per round t = 0..T-2, the coherence over the
    changes seen so far, the number of changes so far, and whether round t
    changed the artifact."""
    u = np.diff(np.asarray(x, float), axis=0)
    T, m = u.shape
    M = np.zeros(m)
    V = z = 0.0
    k = 0
    c = np.zeros(T)
    n = np.zeros(T, int)
    changed = np.zeros(T, bool)
    for t in range(T):
        s = float(u[t] @ u[t])
        if s > 0:
            M = lam * M + u[t]
            V = lam * V + s
            z = lam * z + 1.0
            k += 1
            changed[t] = True
        c[t] = float(M @ M) / (z * V + floor) if V > 0 else 0.0
        n[t] = k
    return c, n, changed


def fixed_reference_stop_changes(tr, lam=0.5, thresh=8.0, kappa=2.0, warm=3):
    """`fixed_reference_stop` on the change clock. Sees the artifact path only (a zero
    update is a rejected round, so the accept indicator is implied). The
    statistic y_k = c_k / w_k is formed over the k changes seen so far, and the
    Page sum adds kappa - y_k on each round that changed the artifact and nothing
    on a round that did not, after `warm` changes. One free threshold: `thresh`."""
    c, n, changed = change_coherence(tr["x"], lam)
    s = 0.0
    for t in range(len(c)):
        if not changed[t] or n[t] <= warm:
            continue
        y = c[t] / rest_level(lam, n[t] - 1)
        s = max(0.0, s + score(y, kappa))
        if s >= thresh:
            return t + 1
    return len(tr["q"]) - 1


def fixed_reference_stop_changes_round_clock(tr, lam=0.5, thresh=8.0, kappa=2.0, warm=3):
    """Memory in changes, clock in rounds. Sees the artifact path only. The
    statistic y_k is the change-clock coherence over the k changes seen so far,
    and every round after the `warm`-th change adds kappa - y_k, a rejected
    round repeating the value the last change left. One free threshold:
    `thresh`."""
    c, n, changed = change_coherence(tr["x"], lam)
    s = 0.0
    for t in range(len(c)):
        if n[t] <= warm:
            continue
        y = c[t] / rest_level(lam, n[t] - 1)
        s = max(0.0, s + score(y, kappa))
        if s >= thresh:
            return t + 1
    return len(tr["q"]) - 1


def fixed_reference_stop_changes_rate(tr, lam=0.5, thresh=8.0, kappa=2.0, warm=3,
                                    rate_warm=5, rate_lam=0.8):
    """The change-clock rule with a rejection channel weighted by the fall of
    the accept rate. Sees the artifact path and the accept indicator. A
    change adds kappa - y_k as in `fixed_reference_stop_changes`; a rejected round adds
    (kappa - y_k) * max(0, 1 - nu_t / nu_0), where nu_0 is the accept rate
    over the first `rate_warm` rounds and nu_t the decay-weighted recent
    accept rate, so rejections count in full once the evaluator has stopped
    accepting what it used to, and not at all in a loop whose accept rate has
    not changed. One free threshold: `thresh`."""
    a = np.asarray(tr["a"], float)
    c, n, changed = change_coherence(tr["x"], lam)
    nu0 = float(np.clip(a[:rate_warm].mean(), 1e-3, 1.0))
    nu = nu0
    s = 0.0
    for t in range(len(c)):
        if t >= rate_warm:
            nu = rate_lam * nu + (1 - rate_lam) * a[t]
        if n[t] <= warm:
            continue
        y = c[t] / rest_level(lam, n[t] - 1)
        w = 1.0 if changed[t] else max(0.0, 1.0 - nu / nu0)
        s = max(0.0, s + w * score(y, kappa))
        if s >= thresh:
            return t + 1
    return len(tr["q"]) - 1


def rate_scores(a, drop=0.3, rate_warm=5):
    """Per-round log likelihood ratio of the accept indicator under a settled
    accept rate nu_1 = drop * nu_0 against the working rate nu_0, where nu_0
    is the Laplace estimate of the accept rate over the first `rate_warm`
    rounds. Rounds inside the warm-up score zero. A loop that applies every
    proposal has nu_0 near one, so each of its accepted rounds scores about
    log(drop): the channel then only ever falls, and never fires on its own."""
    a = np.asarray(a, float)
    n = min(rate_warm, len(a))
    nu0 = float(np.clip((a[:n].sum() + 1.0) / (n + 2.0), 1e-3, 1 - 1e-3))
    nu1 = float(np.clip(drop * nu0, 1e-3, 1 - 1e-3))
    s = np.where(a == 1, np.log(nu1 / nu0), np.log((1 - nu1) / (1 - nu0)))
    s[:n] = 0.0
    return s


def fixed_reference_stop_two_channel(tr, lam=0.5, thresh=8.0, kappa=2.0, warm=3,
                                     drop=0.3, rate_warm=5, trace=False):
    """Two Page sums, one threshold. Sees the artifact path and the accept
    indicator. The change channel (`"move"` in `channels`) is
    `fixed_reference_stop_changes`: on each change after the `warm`-th it adds
    kappa - y_k with y_k the change-clock coherence. The rate
    channel is `cusum_admission` on the accept indicator with `rate_scores`.
    The loop stops at the first round on which either sum reaches `thresh`,
    the one free threshold: settled changes fire the first, an evaluator that
    has stopped accepting fires the second, and a loop that applies every
    proposal can only fire the first."""
    c, n, changed = change_coherence(tr["x"], lam)
    r = rate_scores(tr["a"], drop, rate_warm)
    s_move = s_rate = 0.0
    out = np.zeros((len(c), 2))
    fired = len(tr["q"]) - 1
    got = False
    for t in range(len(c)):
        s_rate = max(0.0, s_rate + r[t])
        if changed[t] and n[t] > warm:
            y = c[t] / rest_level(lam, n[t] - 1)
            s_move = max(0.0, s_move + score(y, kappa))
        out[t] = (s_move, s_rate)
        if not got and max(s_move, s_rate) >= thresh:
            fired, got = t + 1, True
            if not trace:
                break
    return (fired, out) if trace else int(fired)


# ------------------------------------------------ the rule at one fixed setting
# The constants of Algorithm 1 from its two settings, and the two-channel rule
# that preceded it, whose accept channel Algorithm 1 replaced by the scoring of
# the unchanged rounds.

def settings_from(mem, delay):
    """The constants of Algorithm 1 from its two settings, a memory `mem` in
    changes and a tolerated delay `delay` in rounds (Appendix E of the paper):

        lam    = (mem - 1) / (mem + 1)          weights average `mem` changes
        kappa  = (mem + 1) / 2                  mean of y at signal-to-noise ratio 1
        thresh = ((mem - 1) delay - (mem + 1)) / 2   Lambda*, delay bound equal to `delay`
        warm   = mem                            the warm-up is the mem-th change

    The slope rho = mem / 2 is a convention and is set by the callers.
    """
    return dict(lam=(mem - 1.0) / (mem + 1.0), kappa=(mem + 1.0) / 2.0,
                thresh=((mem - 1.0) * delay - (mem + 1.0)) / 2.0, warm=int(mem))


def stop_rule(tr, mem=3, delay=4, drop=0.3, rate_warm="moves",
              channels=("move", "rate"), trace=False):
    """The two-channel rule at a setting given by three quantities. Sees the
    artifact path and the accept indicator.

    `mem` and `delay` are counts of changes and fix the change channel through
    `settings_from`. `drop` is the factor by which the accept rate must fall
    for the accept channel to count a round as settled: its per-round score
    is the log likelihood ratio of the accept indicator under a rate
    drop * nu_0 against nu_0, with nu_0 the Laplace-smoothed accept rate over
    the warm-up. With `rate_warm` = "moves" both channels share one warm-up,
    the rounds up to the `mem`-th change, and nu_0 is the accept rate over
    them; an integer gives the accept channel its own warm-up in rounds. Both
    channels are Page sums against the one threshold of `settings_from`, and
    the loop stops when any channel in `channels` reaches it."""
    s = settings_from(mem, delay)
    lam, kappa, thresh, warm = s["lam"], s["kappa"], s["thresh"], s["warm"]
    a = np.asarray(tr["a"], float)
    c, n, changed = change_coherence(tr["x"], lam)
    T = len(c)
    if rate_warm == "moves":
        hit = np.flatnonzero(n >= warm)
        r0 = int(hit[0]) + 1 if len(hit) else T
    else:
        r0 = int(rate_warm)
    r0 = min(r0, len(a))
    nu0 = float(np.clip((a[:r0].sum() + 1.0) / (r0 + 2.0), 1e-3, 1 - 1e-3))
    nu1 = float(np.clip(drop * nu0, 1e-3, 1 - 1e-3))
    s_move = s_rate = 0.0
    out = np.zeros((T, 2))
    fired, got = len(tr["q"]) - 1, False
    for t in range(T):
        if "rate" in channels and t >= r0:
            s_rate = max(0.0, s_rate + (np.log(nu1 / nu0) if a[t] == 1
                                        else np.log((1 - nu1) / (1 - nu0))))
        if "move" in channels and changed[t] and n[t] > warm:
            y = c[t] / rest_level(lam, n[t] - 1)
            s_move = max(0.0, s_move + score(y, kappa))
        out[t] = (s_move, s_rate)
        if not got and max(s_move, s_rate) >= thresh:
            fired, got = t + 1, True
            if not trace:
                break
    return (fired, out) if trace else int(fired)


# ------------------------------------------------ rules that adapt the stopping
# round to the loop: Algorithm 1 (adapt_stop), its family form (adapt_family),
# and the candidates examined on the way to it. Each sees only the artifact
# path and the accept indicator, keeps constant memory per round, and names its
# settings in its docstring.

def demonstrated_peak(y, lam):
    """P_k, the largest coherence the loop has shown by change k, in the units of
    `normalized`: the running maximum of a decay-weighted mean of y over the
    changes, floored at one, the value of a walk with no direction.

        ybar_k = lam ybar_{k-1} + (1 - lam) y_k,    P_k = max(1, max_{j<=k} ybar_j)

    `y` is the sequence of change-clock statistics and the return has the same
    length. The floor is what makes the quantity a *demonstration*: a loop whose
    updates never pointed anywhere reports P = 1 and has shown nothing."""
    out = np.ones(len(y))
    b = None
    p = 1.0
    for k, v in enumerate(y):
        b = v if b is None else lam * b + (1.0 - lam) * v
        p = max(p, b)
        out[k] = p
    return out


def adapt_stop(tr, mem=5, delay=4, rho=None, quiet=True, trace=False,
               early=None, warm_rounds=None, pre="longest", pre_runs=None,
               pre_floor=None, pre_first=True, pre_change="reset"):
    """Algorithm 1 of the paper, LoopStop. Sees the artifact path and nothing else:
    a rejected round is a zero update, so the accept decision enters through it.

    Two settings, a memory `mem` counted in changes and a tolerated delay
    `delay` counted in rounds. Every other constant follows from them
    (Appendix E of the paper):

        lam = (mem-1)/(mem+1),  kappa = (mem+1)/2,  rho = mem/2,
        Lam* = ((mem-1) delay - (mem+1))/2,  warm-up at the mem-th change.

    One Page sum over the rounds of the loop, started at zero, floored at zero
    and stopped at Lam*. A round that changed the artifact is the k-th change.
    Its statistic y_k is the coherence formed over the changes so far
    (`change_coherence`) divided by the settled coherence w_{k-1}
    (`rest_level`), the value a path with no common direction takes. The
    smoothed statistic is ybar = y at the first change and
    ybar = lam ybar + (1 - lam) y at every later one, the demonstrated peak
    y* is the largest ybar at any change from the mem-th on, floored at one,
    and from the (mem+1)-th change on the round scores

        kappa_k - y_k,   kappa_k = min(kappa, 1 + rho (y* - 1)),

    the reference value of Section 3.3. A change up to and including the
    mem-th resets the sum to zero and records the gap since the last change.

    A round that changed nothing after the warm-up is a change of magnitude
    zero: it fades the smoothed statistic toward one, ybar = lam ybar +
    (1 - lam), and scores kappa - min(ybar, kappa), which is zero while the
    recent changes still share a direction and kappa - 1 once that direction
    has faded. Before the warm-up an unchanged round adds 1/(2 max(G_k, D)),
    with G_k the longest gap in rounds between the changes so far, counted
    from round 0 with G_0 = 0, so that a loop which stops changing after
    fewer than mem changes is stopped R_k = 2 Lam* max(G_k, D) rounds after
    its last change, and a loop that never changes at round 2 Lam* D.
    There is no separate check on the accept decisions.

    The remaining keywords are probes of earlier forms of the rule, kept for
    the record (`analysis/prewarm_probe.py` probes the `pre` forms); every one defaults to
    the algorithm above and none is used by a reported number:

        quiet        False leaves the unchanged rounds out of the algorithm
                     altogether (the ablation of the paper's appendix).
        early        how an unchanged round before the warm-up is scored:
                     None (the pace above), "kappa" (the fixed kappa), "one"
                     (the value 1); "kappa0" and "one0" score such rounds only
                     while the loop has made no change at all.
        warm_rounds  the unchanged rounds also score kappa from this round on,
                     whatever the number of changes (None: never).
        pre          "longest" (the algorithm, G_k the longest gap), "mean"
                     (the mean gap, the round of the last change over the
                     number of changes) or None (nothing scored before the
                     warm-up); pre_runs and pre_floor replace 2 Lam* and D in
                     R_k, pre_first=False scores nothing before the first
                     change, and pre_change="leave" lets a change before the
                     warm-up leave the sum instead of resetting it.

    A loop whose evaluator accepts each proposal independently at rate nu is
    stopped before its warm-up with probability at most mem (1-nu)^(2 Lam* D)
    (Theorem E.1 of the paper).
    """
    s = settings_from(mem, delay)
    lam, kappa, thresh, warm = s["lam"], s["kappa"], s["thresh"], s["warm"]
    rho = mem / 2.0 if rho is None else rho
    c, n, changed = change_coherence(tr["x"], lam)
    T = len(c)
    total, peak, smooth = 0.0, 1.0, None
    # the pre-warm-up evidence: the round of the last change, the longest gap
    # so far, the rejected rounds since the last change and the sum at its start
    runs = 2.0 * thresh if pre_runs is None else float(pre_runs)
    floor = float(delay) if pre_floor is None else float(pre_floor)
    t_last, gap_max, run, base = 0, 0, 0, 0.0
    # the trace: the sum, the demonstrated peak, the round's contribution to the sum
    # (after the reset at zero) and whether the round changed the artifact
    out = np.zeros((T, 4))
    fired, got = len(tr["q"]) - 1, False
    for t in range(T):
        # update t is the one round t + 1 left, so the round of the update is t + 1
        warmed = n[t] >= warm
        before = total
        by_round = warm_rounds is not None and t + 1 >= warm_rounds
        if changed[t]:
            y = c[t] / rest_level(lam, n[t] - 1)
            smooth = y if smooth is None else lam * smooth + (1.0 - lam) * y
            if warmed:
                peak = max(peak, smooth)
            if n[t] > warm:
                total = max(0.0, total + min(kappa, 1.0 + rho * (peak - 1.0)) - y)
            elif pre is not None:
                gap_max = max(gap_max, t + 1 - t_last)
                t_last, run = t + 1, 0
                if pre_change == "reset" or warmed:
                    total = 0.0
                base = total
        elif quiet and pre is not None and not warmed and (n[t] > 0 or pre_first):
            if pre == "longest":
                gap = gap_max
            elif pre == "mean":
                gap = t_last / n[t] if n[t] else 0.0
            else:
                raise ValueError(pre)
            need = runs * max(gap, floor)
            run += 1
            total = base + thresh * run / need
            if run >= need:
                total = max(total, thresh)
        elif quiet and warmed:
            # a round that changed nothing is a change of magnitude zero: it enters the
            # smoothed statistic at the value one and scores the fixed reference value
            # kappa minus the direction the changes still show, so rejected rounds
            # count only as much direction as the loop has lost
            smooth = lam * smooth + (1.0 - lam) * 1.0
            total = max(0.0, total + kappa - min(smooth, kappa))
        elif quiet and (by_round or early == "kappa" or (early == "kappa0" and n[t] == 0)):
            total = max(0.0, total + kappa)
        elif quiet and (early == "one" or (early == "one0" and n[t] == 0)):
            total = max(0.0, total + 1.0)
        out[t] = (total, peak, total - before, float(bool(changed[t])))
        if not got and total >= thresh:
            fired, got = t + 1, True
            if not trace:
                break
    return (fired, out) if trace else int(fired)


def adapt_stop_rounds(tr, mem=5, delay=4, rho=None, quiet=True, trace=False, pace="rate"):
    """A form of Algorithm 1 with no warm-up, in which every round scores from the
    first on. It is not the rule of the paper and is used by no reported number
    (`results.CLOCK` selects it for comparison). Sees the artifact path and
    nothing else.

    The same two settings as `adapt_stop`, a memory `mem` in changes and a
    tolerated delay `delay` in rounds, with the same derived constants:

        lam = (mem-1)/(mem+1),  kappa = (mem+1)/2,  rho = mem/2,
        Lam* = ((mem-1) delay - (mem+1))/2.

    The direction statistic y_k is the coherence of the path over the changes so
    far, as before, since an update exists only when the artifact changed. Everything
    that acts is on rounds and there is no warm-up: the smoothed statistic ybar
    starts at the first change and is updated at every round after it, by y on a
    round that changed the artifact and by the value one on a round that
    did not; the demonstrated peak is the largest ybar seen; and every round from
    the first scores, a changed round kappa_k - y with
    kappa_k = min(kappa, 1 + rho (P - 1)), an unchanged round kappa - min(ybar,
    kappa), with ybar taken as one while the loop has not changed at all. The
    number of changes enters nowhere, so a loop that never changes is stopped
    Lam*/(kappa-1) rounds after its warm-up and a loop that changes rarely is
    judged on the direction of the changes it made, whenever they came. The loop
    stops when the sum reaches Lam*.
    """
    s = settings_from(mem, delay)
    lam, kappa, thresh, warm = s["lam"], s["kappa"], s["thresh"], s["warm"]
    rho = mem / 2.0 if rho is None else rho
    c, n, changed = change_coherence(tr["x"], lam)
    T = len(c)
    total, peak, smooth = 0.0, 1.0, None
    # the loop's change rate over rounds, smoothed with the same memory, and its
    # longest gap so far, both durations and not counts: with pace="rate" an
    # unchanged round counts as that share of a change of no magnitude, floored at one
    # change per longest gap or per tolerated delay, so that a loop that rarely
    # changes is judged at its own pace and a loop that never changes still stops
    rate, gap_max, t_last = 1.0, 0, 0
    # the trace: the sum, the demonstrated peak, the round's contribution to the sum
    # (after the reset at zero) and whether the round changed the artifact
    out = np.zeros((T, 4))
    fired, got = len(tr["q"]) - 1, False
    for t in range(T):
        # update t is the one round t + 1 left, so the round of the update is t + 1.
        # There is no warm-up: the rule scores from the first round on whatever
        # history the loop has
        warmed = True
        rate = lam * rate + (1.0 - lam) * float(bool(changed[t]))
        before = total
        if changed[t]:
            gap_max, t_last = max(gap_max, t + 1 - t_last), t + 1
            y = c[t] / rest_level(lam, n[t] - 1)
            smooth = y if smooth is None else lam * smooth + (1.0 - lam) * y
            if warmed:
                peak = max(peak, smooth)
                total = max(0.0, total + min(kappa, 1.0 + rho * (peak - 1.0)) - y)
        else:
            # within the tolerated delay of the last change an unchanged round counts
            # as the loop's rate of change; past it, every further unchanged round
            # counts as a whole change of magnitude zero, which is what tolerating a
            # delay of D rounds means (under the rate alone the evaluator scenarios of
            # the controllers stopped 40 rounds after their peak)
            share = (1.0 if t + 1 - t_last > delay else rate) if pace == "rate" else 1.0
            if smooth is not None:
                smooth = smooth + share * (1.0 - lam) * (1.0 - smooth)
            if warmed and quiet:
                total = max(0.0, total + share * (kappa - min(1.0 if smooth is None else smooth, kappa)))
        out[t] = (total, peak, total - before, float(bool(changed[t])))
        if not got and total >= thresh:
            fired, got = t + 1, True
            if not trace:
                break
    return (fired, out) if trace else int(fired)


def two_channel_stop(tr, mem=3, delay=4, rho=1.5, drop=0.3,
                     channels=("move", "rate"), trace=False):
    """The change-clock rule with the reference value it stops against set by the
    common direction the loop's updates have actually shown. Sees the artifact
    path and the accept indicator; nothing else.

    Two Page sums against one threshold, as in `stop_rule`, with the constants
    of `settings_from` at a memory `mem` and a tolerated delay `delay`, both
    counted in changes:

        lam = (mem-1)/(mem+1),  kappa = (mem+1)/2,
        Lam* = ((mem-1) delay - (mem+1))/2,  warm = mem changes.

    *Change channel* (`"move"` in `channels`). On the change clock, y_k = c_k / w_k
    as in `change_coherence`, and each change after the warm-up adds

        kappa_k - y_k,   kappa_k = min(kappa, 1 + rho (P_k - 1)),

    with P_k the demonstrated peak of `demonstrated_peak`. This is the one
    change from `stop_rule`, whose reference value is the constant kappa. A
    loop whose updates have pointed somewhere (P_k at or above 1 + (kappa-1)/rho)
    is tested at the paper's kappa and is stopped as soon as its updates stop
    pointing there; a loop whose updates never pointed anywhere (P_k = 1) is
    tested at kappa_k = 1, the weakest reference value whose score still has a
    non-negative mean under no common direction, and takes far longer to stop. The
    stopping round therefore tracks P_k, which is observable online.

    *Accept channel.* `stop_rule`'s, unchanged: the log likelihood ratio of a
    settled accept rate `drop` * nu_0 against the working rate nu_0, with nu_0
    the Laplace-smoothed accept rate over the shared warm-up, the rounds up to
    the `mem`-th change.

    Settings: `mem` and `delay` in changes and `drop` as in `stop_rule`, plus
    `rho`, the one free threshold, which says how much of the demonstrated peak
    a loop must lose to count as settled. `rho` large recovers `stop_rule` on
    every loop that ever showed direction."""
    s = settings_from(mem, delay)
    lam, kappa, thresh, warm = s["lam"], s["kappa"], s["thresh"], s["warm"]
    a = np.asarray(tr["a"], float)
    c, n, changed = change_coherence(tr["x"], lam)
    T = len(c)
    hit = np.flatnonzero(n >= warm)
    r0 = min(int(hit[0]) + 1 if len(hit) else T, len(a))
    nu0 = float(np.clip((a[:r0].sum() + 1.0) / (r0 + 2.0), 1e-3, 1 - 1e-3))
    nu1 = float(np.clip(drop * nu0, 1e-3, 1 - 1e-3))
    s_move = s_rate = 0.0
    p = 1.0
    b = None
    out = np.zeros((T, 3))
    fired, got = len(tr["q"]) - 1, False
    for t in range(T):
        if "rate" in channels and t >= r0:
            s_rate = max(0.0, s_rate + (np.log(nu1 / nu0) if a[t] == 1
                                        else np.log((1 - nu1) / (1 - nu0))))
        if changed[t]:
            y = c[t] / rest_level(lam, n[t] - 1)
            b = y if b is None else lam * b + (1.0 - lam) * y
            if n[t] >= warm:
                p = max(p, b)
            if "move" in channels and n[t] > warm:
                s_move = max(0.0, s_move + min(kappa, 1.0 + rho * (p - 1.0)) - y)
        out[t] = (s_move, s_rate, p)
        if not got and max(s_move, s_rate) >= thresh:
            fired, got = t + 1, True
            if not trace:
                break
    return (fired, out) if trace else int(fired)


def scale_stop(tr, mem=3, delay=6, rho=0.5):
    """A rule on the magnitude of the updates alone. Sees the artifact path only.
    With gbar_t the decay-weighted mean update magnitude at memory `mem` and Q_t its
    running maximum, each round after the warm-up adds 1 - gbar_t / (rho Q_t)
    to a Page sum and the loop stops when the sum reaches `delay`. The score is
    one on a round whose updates have died away and 1 - 1/rho on a round still changing
    at the largest scale the loop has used, so the sum is a number of rounds
    whose update magnitude has fallen to a fraction `rho` of the loop's own peak, and
    `delay` is a tolerated delay in such rounds. Settings: `mem`, `delay`,
    `rho`. An earlier candidate, used by no reported number: it adapts on the
    ARC-AGI family but gives up more on the cruise-control family than
    `adapt_stop`."""
    lam = (mem - 1.0) / (mem + 1.0)
    u = np.linalg.norm(np.diff(np.asarray(tr["x"], float), axis=0), axis=1)
    g = z = 0.0
    q = 0.0
    s = 0.0
    for t in range(len(u)):
        g = lam * g + u[t]
        z = lam * z + 1.0
        gb = g / z
        if t >= mem:
            q = max(q, gb)
        if t > mem and q > 0:
            s = max(0.0, s + 1.0 - gb / (rho * q))
            if s >= delay:
                return t + 1
    return len(tr["q"]) - 1


def selfref_stop(tr, mem=3, delay=6, rho=0.5, channels=("move", "rate")):
    """The fully self-referential rule: the change channel's score is
    1 - y_k / (rho P_k), with no absolute reference value at all, so a loop
    whose coherence never falls below a fraction `rho` of its own peak is never
    stopped by it. The accept channel is `stop_rule`'s. Sees the artifact
    path and the accept indicator. Settings: `mem`, `delay` (the threshold, a
    number of settled changes), `rho`. An earlier candidate, used by no reported
    number: dropping the fixed reference value costs the cruise-control and
    cart-pole families more than it gains on ARC-AGI."""
    lam = (mem - 1.0) / (mem + 1.0)
    warm = int(mem)
    a = np.asarray(tr["a"], float)
    c, n, changed = change_coherence(tr["x"], lam)
    T = len(c)
    hit = np.flatnonzero(n >= warm)
    r0 = min(int(hit[0]) + 1 if len(hit) else T, len(a))
    nu0 = float(np.clip((a[:r0].sum() + 1.0) / (r0 + 2.0), 1e-3, 1 - 1e-3))
    nu1 = float(np.clip(rho * nu0, 1e-3, 1 - 1e-3))
    s_move = s_rate = 0.0
    p = 0.0
    thresh = float(delay)
    for t in range(T):
        if "rate" in channels and t >= r0:
            s_rate = max(0.0, s_rate + (np.log(nu1 / nu0) if a[t] == 1
                                        else np.log((1 - nu1) / (1 - nu0))))
            if s_rate >= thresh * np.log(1.0 / rho):
                return t + 1
        if changed[t]:
            y = c[t] / rest_level(lam, n[t] - 1)
            if n[t] >= warm:
                p = max(p, y)
            if "move" in channels and n[t] > warm and p > 0:
                s_move = max(0.0, s_move + 1.0 - y / (rho * p))
                if s_move >= thresh:
                    return t + 1
    return len(tr["q"]) - 1


def adapt_family(views, a, horizon, mem=5, delay=4, rho=None, parts=None,
                 n_min=10, share=0.5, admit=None, trace=False):
    """Algorithm 2 of the paper (Appendix D): `adapt_stop` run over a family of
    candidate views of one trajectory at once. `views` is a list of artifact paths sharing the
    loop's rounds, `a` is the accept indicator, `horizon` the number of rounds,
    and `parts`, when given, the per-round part dictionaries of each view, for
    the first admission check.

    Every view carries its own change clock, coherence, smoothed statistic and
    demonstrated peak, formed exactly as in `adapt_stop`. A round's
    contribution is the smallest contribution that any admitted view offers:
    on a round where some admitted view changed and is past its warm-up,
    min_j (kappa_k - y_k) over those views; on a round where no admitted view
    changed, kappa - min(max_j ybar_j, kappa) once every admitted view is past
    its warm-up, with each view's smoothed statistic faded toward one as in
    `adapt_stop`, so the view that still shows the most direction holds the
    rule back; and before that, 1/(2 max(G, D)) with G the longest gap so far
    between rounds on which some admitted view changed, a change resetting the
    sum, as in `adapt_stop`. There is no separate check on the accept
    decisions, as in Algorithm 1.

    The two admission checks are run online, on the rounds seen so far, so the
    admitted set at round t is a function of the observations up to t, as
    Assumption 1 of the paper requires. A view is dropped while it has made at
    least `mem` changes and has never lowered the quantity of any part (such a
    view never reaches the settled coherence), and it is admitted again the first time it
    removes a part. A view is also dropped once the loop has rejected at least
    `n_min` proposals and the share of the view's change that the accept
    decision accounts for, 1 - mean ||u||^2 on rejected rounds / mean ||u||^2
    on accepted rounds, is below `share`, since such a view changes without regard
    to the loop's decision. If every view is dropped, all are kept. `admit`, a
    boolean per view, removes a view from the family outright and is kept for
    the earlier probes."""
    s = settings_from(mem, delay)
    lam, kappa, thresh, warm = s["lam"], s["kappa"], s["thresh"], s["warm"]
    rho = mem / 2.0 if rho is None else rho
    a = np.asarray(a, float)
    keep0 = [i for i in range(len(views)) if (admit is None or admit[i])] \
        or list(range(len(views)))
    st = [change_coherence(views[i], lam) for i in keep0]
    X = [np.asarray(views[i], float) for i in keep0]
    P = None if parts is None else [parts[i] for i in keep0]
    T = min(len(c) for c, _, _ in st)
    J = len(keep0)
    smooth = [None] * J
    peak = [1.0] * J
    lowered = [False] * J            # whether the view has ever lowered a part so far
    rej_sq, acc_sq = [[] for _ in range(J)], [[] for _ in range(J)]
    total, t_last, gap_max, run, base = 0.0, 0, 0, 0, 0.0
    out = np.zeros((T, 3))
    fired, got = horizon - 1, False
    for t in range(T):
        # the admission checks, on the rounds up to t (update t is the one round
        # t + 1 left)
        for j in range(J):
            sq = float(np.sum((X[j][t + 1] - X[j][t]) ** 2))
            if t + 1 < len(a):
                (acc_sq if a[t + 1] == 1 else rej_sq)[j].append(sq)
            if P is not None and not lowered[j] and t + 1 < len(P[j]):
                b0, b1 = P[j][t], P[j][t + 1]
                if any(b1.get(k, 0.0) < b0.get(k, 0.0) - 1e-12 for k in set(b0) | set(b1)):
                    lowered[j] = True
        admitted = []
        for j, (c, n, chg) in enumerate(st):
            grows = P is not None and n[t] >= warm and not lowered[j]
            uncond = False
            if len(rej_sq[j]) >= n_min and acc_sq[j] and np.mean(acc_sq[j]) > 0:
                uncond = float(np.clip(1 - np.mean(rej_sq[j]) / np.mean(acc_sq[j]), 0, 1)) < share
            if not grows and not uncond:
                admitted.append(j)
        admitted = admitted or list(range(J))
        # the statistics of every view that changed this round
        for j, (c, n, chg) in enumerate(st):
            if chg[t]:
                y = c[t] / rest_level(lam, n[t] - 1)
                smooth[j] = y if smooth[j] is None else lam * smooth[j] + (1.0 - lam) * y
                if n[t] >= warm:
                    peak[j] = max(peak[j], smooth[j])
        changed = [j for j in admitted if st[j][2][t]]
        warmed = all(st[j][1][t] >= warm for j in admitted)
        past = [j for j in changed if st[j][1][t] > warm]
        before = total
        if past:
            total = max(0.0, total + min(min(kappa, 1.0 + rho * (peak[j] - 1.0))
                                         - st[j][0][t] / rest_level(lam, st[j][1][t] - 1)
                                         for j in past))
        elif changed:
            # a change before the warm-up of some admitted view: the gap clock
            gap_max = max(gap_max, t + 1 - t_last)
            t_last, run, total = t + 1, 0, 0.0
            base = total
        elif warmed:
            for j in admitted:
                if smooth[j] is not None:
                    smooth[j] = lam * smooth[j] + (1.0 - lam) * 1.0
            top = max(smooth[j] for j in admitted if smooth[j] is not None)
            total = max(0.0, total + kappa - min(top, kappa))
        else:
            need = 2.0 * thresh * max(gap_max, float(delay))
            run += 1
            total = base + thresh * run / need
            if run >= need:
                total = max(total, thresh)
        out[t] = (total, len(admitted), total - before)
        if not got and total >= thresh:
            fired, got = t + 1, True
            if not trace:
                break
    return (fired, out) if trace else int(fired)
