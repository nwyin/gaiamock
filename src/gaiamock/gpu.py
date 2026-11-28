'''
Portable FP64 JAX GPU/TPU backend for Gaia epoch astrometry likelihoods, on-GPU rejection
sampling, multi-star batching, and amortized block-shared eccentricity evaluation.

Runs on NVIDIA CUDA, AMD ROCm, Google TPU, or CPU whenever `jax` is installed, with zero
compiled GPU extensions. Ill-conditioned or ultra-high-SNR draws (typically <1%) fall back
automatically to the exact C Gram-Schmidt solver so results match GSL to machine precision.
'''
import numpy as np

_JAX_STATE = None
_DEFAULT_BLOCK_SIZE = 128
_STAR_BATCH_BUCKETS = (1, 2, 4, 8, 16, 32)
_SAMPLE_CHUNK_BUCKETS = (1024, 4096, 16384, 65536)
_MAX_LNL_BYTES = 256 * 1024 * 1024
_DEFAULT_MAX_BAD_EXTRACT = 4096


def _import_jax():
    try:
        import jax
        jax.config.update('jax_enable_x64', True)
        import jax.numpy as jnp
        return jax, jnp
    except ImportError as exc:
        raise ImportError(
            'backend="gpu" requires JAX. Install with `pip install jax` (or `jax[cuda12]` for NVIDIA GPUs).'
        ) from exc


def _load_jax():
    global _JAX_STATE
    if _JAX_STATE is not None:
        return _JAX_STATE

    jax, jnp = _import_jax()
    pi = np.pi
    two_pi = 2.0 * np.pi
    en = jnp.arange(13, dtype=jnp.float64) * (pi / 12.0)
    sin_en = jnp.sin(en)
    cos_en = jnp.cos(en)

    def short_sin(x):
        x2 = x * x
        p = 1.0 / 6227020800.0 - x2 * (1.0 / 1307674368000.0)
        p = 1.0 / 39916800.0 - x2 * p
        p = 1.0 / 362880.0 - x2 * p
        p = 1.0 / 5040.0 - x2 * p
        p = 1.0 / 120.0 - x2 * p
        p = 1.0 / 6.0 - x2 * p
        return x * (1.0 - x2 * p)

    def kepler_spline_table(e):
        bounds = en - e * sin_en
        d1 = 1.0 / (1.0 - e * cos_en)
        d2 = -0.5 * e * sin_en * d1 * d1 * d1
        idx = 1.0 / (bounds[1:] - bounds[:-1])
        a1, a2 = d1[:-1], d2[:-1]
        b0 = idx * (-a2 - idx * (a1 - idx * (pi / 12.0)))
        b1 = idx * (-2.0 * a2 - idx * (a1 - d1[1:]))
        b2 = idx * (d2[1:] - a2)
        c3 = b2 - 4.0 * b1 + 10.0 * b0
        c4 = (-2.0 * b2 + 7.0 * b1 - 15.0 * b0) * idx
        c5 = (b2 - 3.0 * b1 + 6.0 * b0) * idx * idx
        ome = jnp.maximum(1.0 - e, 1e-15)
        sq_ome = jnp.sqrt(ome)
        sq_e2 = jnp.sqrt(jnp.maximum(1.0 - e * e, 0.0))
        return bounds, a1, a2, c3, c4, c5, ome, sq_ome, sq_e2

    def kepler_eval_with_table(a_arr, P, phi_p, e, table):
        bounds, a1, a2, c3, c4, c5, ome, sq_ome, _ = table
        mi = a_arr / P - phi_p
        m = mi - two_pi * jnp.floor(mi / two_pi)
        lower = m > pi
        m = jnp.where(lower, two_pi - m, m)

        k = jnp.clip(jnp.sum(m[:, None] > bounds[None, 1:12], axis=1), 0, 11)
        x = m - bounds[k]
        e_poly = en[k] + x * (a1[k] + x * (a2[k] + x * (c3[k] + x * (c4[k] + x * c5[k]))))

        chi = m / (sq_ome * ome)
        lam = jnp.sqrt(8.0 + 9.0 * chi * chi)
        s_cb = jnp.cbrt(lam + 3.0 * chi)
        s2 = s_cb * s_cb
        sigma = 6.0 * chi / (2.0 + s2 + 4.0 / s2)
        sig2 = sigma * sigma
        den_c = sig2 + 2.0
        poly_c = sig2 * (sig2 * (sig2 + 25.0) + 340.0) + 840.0
        series = (sig2 + 20.0) / (60.0 * den_c) + sig2 * ome * poly_c / (1400.0 * den_c * den_c * den_c)
        e_corner = sigma * (1.0 + sig2 * ome * series) * sq_ome

        ea = jnp.where(2.0 * m + (1.0 - e) <= 0.2, e_corner, e_poly)
        near0 = ea <= (pi / 4.0)
        nearpi = ea >= (3.0 * pi / 4.0)
        arg = jnp.where(near0, ea, jnp.where(nearpi, pi - ea, 0.5 * pi - ea))
        s_val = short_sin(arg)
        c_val = jnp.sqrt(jnp.maximum(1.0 - s_val * s_val, 0.0))
        sin_e = jnp.where(near0 | nearpi, s_val, c_val)
        cos_e = jnp.where(near0, c_val, jnp.where(nearpi, -c_val, s_val))

        num = m - ea + e * sin_e
        den = 1.0 - e * cos_e
        es, ec = e * sin_e, e * cos_e
        de = num * (den * den + 0.5 * num * es) / (den * den * den + num * (den * es + num * ec / 6.0))
        q = de * de / 6.0
        cd, sd = 1.0 - 3.0 * q, de * (1.0 - q)
        s2_rot = sin_e * cd + cos_e * sd
        c2_rot = cos_e * cd - sin_e * sd
        s_e = jnp.where(lower, -s2_rot, s2_rot)
        c_e = c2_rot

        is_zero = e == 0.0
        return jnp.where(is_zero, jnp.cos(mi), c_e), jnp.where(is_zero, jnp.sin(mi), s_e)

    def kepler_orvara(a_arr, P, phi_p, e):
        return kepler_eval_with_table(a_arr, P, phi_p, e, kepler_spline_table(e))

    def schur_lnL_xy(W, s2, sc, c2, rr0, x, y):
        ax = x @ W
        ay = y @ W
        xx, xy, yy = x * x, x * y, y * y
        h0, h1, h2 = jnp.dot(xx, s2), jnp.dot(xy, s2), jnp.dot(yy, s2)
        h3, h4, h5 = jnp.dot(xx, sc), jnp.dot(xy, sc), jnp.dot(yy, sc)
        h6, h7, h8 = jnp.dot(xx, c2), jnp.dot(xy, c2), jnp.dot(yy, c2)

        H = jnp.array([[h0, h1, h3, h4], [h1, h2, h4, h5], [h3, h4, h6, h7], [h4, h5, h7, h8]])
        G = jnp.stack([ax[:5], ay[:5], ax[5:10], ay[5:10]], axis=1)
        b = jnp.array([ax[10], ay[10], ax[11], ay[11]])
        S = H - G.T @ G
        dh = jnp.diag(H)

        l00_sq = S[0, 0]
        ok0 = (dh[0] > 0.0) & (l00_sq > 1e-4 * dh[0])
        l00 = jnp.sqrt(jnp.where(ok0, l00_sq, 1.0))

        l10 = S[1, 0] / l00
        l11_sq = S[1, 1] - l10 * l10
        ok1 = (dh[1] > 0.0) & (l11_sq > 1e-4 * dh[1])
        l11 = jnp.sqrt(jnp.where(ok1, l11_sq, 1.0))

        l20 = S[2, 0] / l00
        l21 = (S[2, 1] - l20 * l10) / l11
        l22_sq = S[2, 2] - l20 * l20 - l21 * l21
        ok2 = (dh[2] > 0.0) & (l22_sq > 1e-4 * dh[2])
        l22 = jnp.sqrt(jnp.where(ok2, l22_sq, 1.0))

        l30 = S[3, 0] / l00
        l31 = (S[3, 1] - l30 * l10) / l11
        l32 = (S[3, 2] - l30 * l20 - l31 * l21) / l22
        l33_sq = S[3, 3] - l30 * l30 - l31 * l31 - l32 * l32
        ok3 = (dh[3] > 0.0) & (l33_sq > 1e-4 * dh[3])
        l33 = jnp.sqrt(jnp.where(ok3, l33_sq, 1.0))

        z0 = b[0] / l00
        z1 = (b[1] - l10 * z0) / l11
        z2 = (b[2] - l20 * z0 - l21 * z1) / l22
        z3 = (b[3] - l30 * z0 - l31 * z1 - l32 * z2) / l33
        chi2 = rr0 - (z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3)
        ok = ok0 & ok1 & ok2 & ok3 & (chi2 >= 1e-6 * rr0)
        return jnp.where(ok, -0.5 * chi2, jnp.nan)

    def lnL_one(a_arr, W, s2, sc, c2, rr0, P, phi_p, e):
        table = kepler_spline_table(e)
        c_e, s_e = kepler_eval_with_table(a_arr, P, phi_p, e, table)
        x = c_e - e
        y = table[8] * s_e
        return schur_lnL_xy(W, s2, sc, c2, rr0, x, y)

    def lnL_with_table(a_arr, W, s2, sc, c2, rr0, P, phi_p, e, table):
        c_e, s_e = kepler_eval_with_table(a_arr, P, phi_p, e, table)
        x = c_e - e
        y = table[8] * s_e
        return schur_lnL_xy(W, s2, sc, c2, rr0, x, y)

    def chi2_qr_jax(Q, r0, sw, cw, x, y):
        '''Exact 4-column modified Gram-Schmidt fallback matching C ws_chi2_all().'''
        cols = (x * sw, y * sw, x * cw, y * cw)
        res = r0
        basis = []
        for col in cols:
            nrm0 = jnp.sqrt(jnp.dot(col, col))
            v = col
            for _ in range(2):
                v = v - Q.T @ (Q @ v)
            for _ in range(2):
                for u in basis:
                    v = v - jnp.dot(u, v) * u
            nn = jnp.sqrt(jnp.dot(v, v))
            ok = (nrm0 > 0.0) & (nn > 1e-10 * nrm0)
            u = jnp.where(ok, v / jnp.where(ok, nn, 1.0), 0.0)
            res = res - jnp.dot(u, res) * u
            basis.append(u)
        return jnp.dot(res, res), res

    # Legacy single-star flat kernel (kept for exact compatibility)
    batch_fn = jax.jit(jax.vmap(lnL_one, in_axes=(None, None, None, None, None, None, 0, 0, 0)))
    # Multi-star flat kernel: (S, N)
    batch_flat_star = jax.jit(
        jax.vmap(
            lambda a_arr, W, s2, sc, c2, rr0, phi_shift, P, phi_p, e: jax.vmap(
                lambda p, ph, ec: lnL_one(a_arr, W, s2, sc, c2, rr0, p, ph + phi_shift, ec),
                in_axes=(0, 0, 0),
            )(P, phi_p, e),
            in_axes=(0, 0, 0, 0, 0, 0, 0, None, None, None),
        )
    )
    # Multi-star blocked kernel using shared spline table per block: (S, n_blocks, block_size)
    batch_blocked_star = jax.jit(
        jax.vmap(
            lambda a_arr, W, s2, sc, c2, rr0, phi_shift, P_blk, phi_blk, e_blk, tbl_blk: jax.vmap(
                lambda P_b, phi_b, e_scalar, tbl: jax.vmap(
                    lambda p, ph: lnL_with_table(
                        a_arr, W, s2, sc, c2, rr0, p, ph + phi_shift, e_scalar, tbl
                    ),
                    in_axes=(0, 0),
                )(P_b, phi_b),
                in_axes=(0, 0, 0, 0),
            )(P_blk, phi_blk, e_blk, tbl_blk),
            in_axes=(0, 0, 0, 0, 0, 0, 0, None, None, None, None),
        )
    )
    build_tables_fn = jax.jit(jax.vmap(kepler_spline_table))

    def qr_lnL_one(a_arr, Q, r0, sw, cw, P, phi_p, e):
        tbl = kepler_spline_table(e)
        cE, sE = kepler_eval_with_table(a_arr, P, phi_p, e, tbl)
        chi2, _ = chi2_qr_jax(Q, r0, sw, cw, cE - e, tbl[8] * sE)
        return -0.5 * chi2

    qr_indexed_fn = jax.jit(
        lambda a_b, Q_b, r0_b, sw_b, cw_b, shifts, P_f, phi_f, ecc_f, rows, cols: jax.vmap(
            lambda r, c: qr_lnL_one(
                a_b[r], Q_b[r], r0_b[r], sw_b[r], cw_b[r], P_f[c], phi_f[c] + shifts[r], ecc_f[c]
            )
        )(rows, cols)
    )

    def reduce_and_reject(lnL, valid_mask, key, max_draws, top_k):
        finite = valid_mask & jnp.isfinite(lnL)
        safe = jnp.where(finite, lnL, -jnp.inf)
        n_valid = jnp.sum(valid_mask, axis=1, dtype=jnp.float64)
        max_lnL = jnp.max(safe, axis=1)
        has_any = jnp.isfinite(max_lnL)
        shift = safe - jnp.where(has_any, max_lnL, 0.0)[:, None]
        w = jnp.where(finite, jnp.exp(shift), 0.0)
        sum_w = jnp.sum(w, axis=1)
        sum_w2 = jnp.sum(w * w, axis=1)
        log_sum_w = max_lnL + jnp.log(jnp.maximum(sum_w, 1e-300))
        log_evidence = jnp.where(has_any & (n_valid > 0), log_sum_w - jnp.log(jnp.maximum(n_valid, 1.0)), -jnp.inf)
        ess = jnp.where(sum_w2 > 0.0, (sum_w * sum_w) / sum_w2, 0.0)

        k1, k2 = jax.random.split(key)
        u = jax.random.uniform(k1, shape=lnL.shape, dtype=jnp.float64, minval=1e-300, maxval=1.0)
        accepted = finite & (jnp.log(u) < shift)
        n_accepted = jnp.sum(accepted, axis=1)

        prio = jnp.where(
            accepted,
            jax.random.uniform(k2, shape=lnL.shape, dtype=jnp.float64, minval=0.0, maxval=1.0),
            -1.0,
        )
        _, post_idx = jax.lax.top_k(prio, max_draws)
        top_vals, top_idx = jax.lax.top_k(safe, top_k)
        return max_lnL, log_evidence, ess, n_accepted, post_idx, top_vals, top_idx

    reduce_reject_fn = jax.jit(reduce_and_reject, static_argnums=(3, 4))

    _JAX_STATE = {
        'jax': jax,
        'jnp': jnp,
        'kepler_spline_table': kepler_spline_table,
        'kepler_eval_with_table': kepler_eval_with_table,
        'kepler_orvara': kepler_orvara,
        'schur_lnL_xy': schur_lnL_xy,
        'chi2_qr_jax': chi2_qr_jax,
        'batch_fn': batch_fn,
        'batch_flat_star': batch_flat_star,
        'batch_blocked_star': batch_blocked_star,
        'build_tables_fn': build_tables_fn,
        'qr_indexed_fn': qr_indexed_fn,
        'reduce_reject_fn': reduce_reject_fn,
    }
    return _JAX_STATE


def has_gpu_accelerator():
    try:
        st = _load_jax()
        return any(d.platform in ('gpu', 'tpu') for d in st['jax'].devices())
    except Exception:
        return False


def _bucket_n_obs(n):
    '''Round n_obs up to a fixed bucket size so XLA compiles only a handful of shapes across stars.'''
    n = max(1, int(n))
    step = 32 if n <= 256 else (128 if n <= 1024 else 256)
    return ((n + step - 1) // step) * step


def _bucket_size(n, choices):
    for c in choices:
        if n <= c:
            return c
    return choices[-1]


def _build_full_workspace(t_ast_yr, psi, plx_factor, ast_obs, ast_err):
    t = np.asarray(t_ast_yr, dtype=np.float64)
    psi = np.asarray(psi, dtype=np.float64)
    pf = np.asarray(plx_factor, dtype=np.float64)
    y = np.asarray(ast_obs, dtype=np.float64)
    err = np.asarray(ast_err, dtype=np.float64)
    n = len(t)
    assert n >= 1, 'Need at least 1 astrometric epoch.'
    assert len(psi) == n and len(pf) == n and len(y) == n and len(err) == n, 'Epoch array lengths must match.'
    assert np.all(np.isfinite(err)) and np.all(err > 0.0), 'ast_err must be strictly positive and finite.'

    n_pad = _bucket_n_obs(n)
    iw = 1.0 / err
    a = np.zeros(n_pad, dtype=np.float64)
    a[:n] = 2.0 * np.pi * t * 365.25
    sw_n, cw_n, r0_n = np.sin(psi) * iw, np.cos(psi) * iw, y * iw

    Q = np.zeros((5, n_pad), dtype=np.float64)
    nq = 0
    for col in (sw_n, t * sw_n, cw_n, t * cw_n, pf * iw):
        v = col.copy()
        nrm0 = np.linalg.norm(v)
        for _ in range(2):
            for k in range(nq):
                v -= np.dot(Q[k, :n], v) * Q[k, :n]
        nrm = np.linalg.norm(v)
        if nrm0 > 0.0 and (nrm / nrm0) > 1e-10:
            Q[nq, :n] = v / nrm
            nq += 1
    for _ in range(2):
        for k in range(nq):
            r0_n -= np.dot(Q[k, :n], r0_n) * Q[k, :n]

    sw = np.zeros(n_pad, dtype=np.float64)
    cw = np.zeros(n_pad, dtype=np.float64)
    r0 = np.zeros(n_pad, dtype=np.float64)
    sw[:n], cw[:n], r0[:n] = sw_n, cw_n, r0_n

    W = np.zeros((n_pad, 12), dtype=np.float64)
    for k in range(nq):
        W[:n, k] = Q[k, :n] * sw_n
        W[:n, 5 + k] = Q[k, :n] * cw_n
    W[:n, 10] = r0_n * sw_n
    W[:n, 11] = r0_n * cw_n

    s2 = np.zeros(n_pad, dtype=np.float64)
    sc = np.zeros(n_pad, dtype=np.float64)
    c2 = np.zeros(n_pad, dtype=np.float64)
    s2[:n], sc[:n], c2[:n] = sw_n * sw_n, sw_n * cw_n, cw_n * cw_n
    tspan = float((np.max(t) - np.min(t)) * 365.25)
    return a, sw, cw, Q, r0, W, s2, sc, c2, float(np.dot(r0_n, r0_n)), tspan


def _build_workspace(t_ast_yr, psi, plx_factor, ast_obs, ast_err):
    a, _, _, _, _, W, s2, sc, c2, rr0, _ = _build_full_workspace(t_ast_yr, psi, plx_factor, ast_obs, ast_err)
    return a, W, s2, sc, c2, rr0


class PriorBank:
    '''
    Device-resident FP64 prior draw bank `(P, ecc, phi_p)` for multi-star rejection sampling.

    When `block_size > 1`, draws share one eccentricity per block of `block_size` independent
    `(P, phi_p)` draws and precompute the 12-piece orvara spline table once per block in VRAM.
    '''

    def __init__(self, P, ecc, phi_p, *, block_size=1, n_samples=None):
        st = _load_jax()
        jnp = st['jnp']

        P_np = np.ascontiguousarray(P, dtype=np.float64)
        ecc_np = np.ascontiguousarray(ecc, dtype=np.float64)
        phi_np = np.ascontiguousarray(phi_p, dtype=np.float64)
        assert P_np.ndim == 1 and ecc_np.ndim == 1 and phi_np.ndim == 1
        assert len(P_np) == len(ecc_np) == len(phi_np)

        self.n_samples = int(len(P_np) if n_samples is None else n_samples)
        assert 0 <= self.n_samples <= len(P_np)
        self.block_size = int(block_size)
        assert self.block_size >= 1

        self.P_host = P_np[:self.n_samples]
        self.ecc_host = ecc_np[:self.n_samples]
        self.phi_host = phi_np[:self.n_samples]

        if self.block_size == 1:
            self.n_blocks = self.n_samples
            self.n_padded = self.n_samples
            self.P_dev = jnp.asarray(self.P_host)
            self.ecc_dev = jnp.asarray(self.ecc_host)
            self.phi_dev = jnp.asarray(self.phi_host)
            self.valid_mask_dev = jnp.ones(self.n_samples, dtype=bool)
            self.tables_dev = None
            return

        B = self.block_size
        n_blocks = (max(self.n_samples, 1) + B - 1) // B if self.n_samples > 0 else 0
        n_padded = n_blocks * B
        P_pad = np.full(n_padded, 100.0, dtype=np.float64)
        phi_pad = np.zeros(n_padded, dtype=np.float64)
        e_blk = np.zeros(n_blocks, dtype=np.float64)

        if self.n_samples > 0:
            P_pad[:self.n_samples] = self.P_host
            phi_pad[:self.n_samples] = self.phi_host
            for b in range(n_blocks):
                lo = b * B
                hi = min(lo + B, self.n_samples)
                eb = self.ecc_host[lo:hi]
                assert np.all(eb == eb[0]), (
                    f'Block {b} has non-constant eccentricity; use PriorBank.generate(block_size={B}).'
                )
                e_blk[b] = eb[0]

        self.n_blocks = n_blocks
        self.n_padded = n_padded
        self.P_dev = jnp.asarray(P_pad.reshape(n_blocks, B))
        self.phi_dev = jnp.asarray(phi_pad.reshape(n_blocks, B))
        self.ecc_dev = jnp.asarray(e_blk)
        self.valid_mask_dev = jnp.arange(n_padded) < self.n_samples
        if n_blocks > 0:
            self.tables_dev = st['build_tables_fn'](self.ecc_dev)
        else:
            self.tables_dev = None

    @classmethod
    def generate(cls, n_samples, P_range=(10.0, 10000.0), block_size=_DEFAULT_BLOCK_SIZE, seed=0):
        '''Generate `(P, ecc, phi_p)` draws on host and upload once to GPU VRAM.'''
        n_samples = int(n_samples)
        block_size = int(block_size)
        assert n_samples >= 0 and block_size >= 1
        assert len(P_range) == 2 and 0.0 < P_range[0] < P_range[1]

        rng = np.random.default_rng(seed)
        if n_samples == 0:
            empty = np.empty(0, dtype=np.float64)
            return cls(empty, empty, empty, block_size=block_size, n_samples=0)

        P = 1.0 / rng.uniform(1.0 / P_range[1], 1.0 / P_range[0], n_samples)
        phi_p = rng.uniform(0.0, 2.0 * np.pi, n_samples)
        if block_size == 1:
            ecc = rng.uniform(0.0, 1.0, n_samples)
        else:
            n_blocks = (n_samples + block_size - 1) // block_size
            e_blk = rng.uniform(0.0, 1.0, n_blocks)
            ecc = np.repeat(e_blk, block_size)[:n_samples]
        return cls(P, ecc, phi_p, block_size=block_size, n_samples=n_samples)

    @classmethod
    def from_samples(cls, samples, block_size=1):
        '''Wrap an existing `(P, ecc, phi_p)` tuple into a GPU-resident `PriorBank`.'''
        P, ecc, phi_p = samples
        return cls(P, ecc, phi_p, block_size=block_size)


def _get_default_c_fallback():
    try:
        from .gaiamock import get_astrometric_likelihoods_worker
        return get_astrometric_likelihoods_worker
    except Exception:
        return None


def _eval_flat_bank_batch(st, ws_batch, phi_shifts, bank, chunk_size):
    jnp = st['jnp']
    S = len(phi_shifts)
    N = bank.n_samples
    if N == 0:
        return jnp.empty((S, 0), dtype=jnp.float64)

    a_b, W_b, s2_b, sc_b, c2_b, rr0_b = ws_batch
    csize = _bucket_size(min(N, max(1, int(chunk_size))), _SAMPLE_CHUNK_BUCKETS)
    out_chunks = []
    P_pad = jnp.full(csize, 100.0, dtype=jnp.float64)
    phi_pad = jnp.zeros(csize, dtype=jnp.float64)
    e_pad = jnp.zeros(csize, dtype=jnp.float64)

    for start in range(0, N, csize):
        end = min(start + csize, N)
        m = end - start
        if m == csize:
            res = st['batch_flat_star'](
                a_b, W_b, s2_b, sc_b, c2_b, rr0_b, phi_shifts,
                bank.P_dev[start:end], bank.phi_dev[start:end], bank.ecc_dev[start:end],
            )
            out_chunks.append(res)
        else:
            p_c = P_pad.at[:m].set(bank.P_dev[start:end])
            ph_c = phi_pad.at[:m].set(bank.phi_dev[start:end])
            e_c = e_pad.at[:m].set(bank.ecc_dev[start:end])
            res = st['batch_flat_star'](
                a_b, W_b, s2_b, sc_b, c2_b, rr0_b, phi_shifts, p_c, ph_c, e_c,
            )
            out_chunks.append(res[:, :m])
    return out_chunks[0] if len(out_chunks) == 1 else jnp.concatenate(out_chunks, axis=1)


def _eval_blocked_bank_batch(st, ws_batch, phi_shifts, bank, chunk_size):
    jnp = st['jnp']
    jax = st['jax']
    S = len(phi_shifts)
    B = bank.block_size
    n_blk = bank.n_blocks
    if n_blk == 0:
        return jnp.empty((S, 0), dtype=jnp.float64)

    a_b, W_b, s2_b, sc_b, c2_b, rr0_b = ws_batch
    c_blocks = max(1, int(chunk_size) // B)
    c_blocks = min(c_blocks, max(1, ((n_blk + 31) // 32) * 32))
    out_chunks = []

    for start in range(0, n_blk, c_blocks):
        end = min(start + c_blocks, n_blk)
        m = end - start
        if m == c_blocks:
            tbl_c = jax.tree_util.tree_map(lambda arr: arr[start:end], bank.tables_dev)
            res = st['batch_blocked_star'](
                a_b, W_b, s2_b, sc_b, c2_b, rr0_b, phi_shifts,
                bank.P_dev[start:end], bank.phi_dev[start:end], bank.ecc_dev[start:end], tbl_c,
            )
            out_chunks.append(res.reshape(S, m * B))
        else:
            pad_b = c_blocks - m
            p_c = jnp.pad(bank.P_dev[start:end], ((0, pad_b), (0, 0)), constant_values=100.0)
            ph_c = jnp.pad(bank.phi_dev[start:end], ((0, pad_b), (0, 0)), constant_values=0.0)
            e_c = jnp.pad(bank.ecc_dev[start:end], (0, pad_b), constant_values=0.0)
            tbl_c = jax.tree_util.tree_map(
                lambda arr: jnp.concatenate(
                    [arr[start:end], jnp.repeat(arr[start:start + 1], pad_b, axis=0)], axis=0
                ),
                bank.tables_dev,
            )
            res = st['batch_blocked_star'](
                a_b, W_b, s2_b, sc_b, c2_b, rr0_b, phi_shifts, p_c, ph_c, e_c, tbl_c,
            )
            out_chunks.append(res[:, :m, :].reshape(S, m * B))
    return (out_chunks[0] if len(out_chunks) == 1 else jnp.concatenate(out_chunks, axis=1))[:, :bank.n_samples]


def _pack_star_bucket(st, star_items, pad_to):
    jnp = st['jnp']
    s_real = len(star_items)
    assert s_real >= 1 and pad_to >= s_real
    ws_list = [item[1] for item in star_items]
    while len(ws_list) < pad_to:
        ws_list.append(ws_list[0])
    a_b = jnp.asarray(np.stack([w[0] for w in ws_list]))
    W_b = jnp.asarray(np.stack([w[5] for w in ws_list]))
    s2_b = jnp.asarray(np.stack([w[6] for w in ws_list]))
    sc_b = jnp.asarray(np.stack([w[7] for w in ws_list]))
    c2_b = jnp.asarray(np.stack([w[8] for w in ws_list]))
    rr0_b = jnp.asarray(np.array([w[9] for w in ws_list], dtype=np.float64))
    return a_b, W_b, s2_b, sc_b, c2_b, rr0_b


def _apply_gpu_qr_fallback(st, lnL_dev, star_items, s_pad, shifts_dev, P_flat, phi_flat, ecc_flat):
    jnp = st['jnp']
    s_real = len(star_items)
    n_samps = len(P_flat)
    if s_real == 0 or n_samps == 0:
        return lnL_dev
    bad_mask = ~jnp.isfinite(lnL_dev[:s_real, :n_samps])
    n_bad_total = int(jnp.sum(bad_mask))
    if n_bad_total == 0:
        return lnL_dev

    ws_list = [item[1] for item in star_items]
    while len(ws_list) < s_pad:
        ws_list.append(ws_list[0])
    a_b = jnp.asarray(np.stack([w[0] for w in ws_list]))
    sw_b = jnp.asarray(np.stack([w[1] for w in ws_list]))
    cw_b = jnp.asarray(np.stack([w[2] for w in ws_list]))
    Q_b = jnp.asarray(np.stack([w[3] for w in ws_list]))
    r0_b = jnp.asarray(np.stack([w[4] for w in ws_list]))

    pad_bad = _bucket_size(n_bad_total, (256, 1024, 4096, 16384))
    if n_bad_total > 16384:
        pad_bad = ((n_bad_total + 16383) // 16384) * 16384
    rows, cols = jnp.nonzero(bad_mask, size=pad_bad, fill_value=0)
    csize = min(pad_bad, 16384)
    for start in range(0, pad_bad, csize):
        end = start + csize
        r_c = rows[start:end]
        c_c = cols[start:end]
        vals = st['qr_indexed_fn'](a_b, Q_b, r0_b, sw_b, cw_b, shifts_dev, P_flat, phi_flat, ecc_flat, r_c, c_c)
        valid_c = jnp.arange(start, end) < n_bad_total
        safe_vals = jnp.where(valid_c, vals, lnL_dev[r_c, c_c])
        lnL_dev = lnL_dev.at[r_c, c_c].set(safe_vals)
    return lnL_dev


def _apply_c_fallback_to_lnL(st, lnL_dev, star_items, shifts_sub, bank, fallback_fn):
    jnp = st['jnp']
    jax = st['jax']
    s_real = len(star_items)
    n_samps = bank.n_samples
    if s_real == 0 or n_samps == 0 or fallback_fn is None:
        return lnL_dev

    bad_mask = ~jnp.isfinite(lnL_dev[:s_real, :n_samps])
    n_bad = np.asarray(jnp.sum(bad_mask, axis=1), dtype=np.int64)
    if int(np.max(n_bad)) == 0:
        return lnL_dev

    all_rows, all_cols, all_vals = [], [], []
    for local_i in range(s_real):
        nb = int(n_bad[local_i])
        if nb == 0:
            continue
        if nb <= _DEFAULT_MAX_BAD_EXTRACT:
            _, top_b = jax.lax.top_k(bad_mask[local_i].astype(jnp.int32), min(nb, n_samps))
            bad_idx = np.asarray(top_b[:nb], dtype=np.int64)
        else:
            bad_idx = np.flatnonzero(np.asarray(bad_mask[local_i], dtype=bool))
        star_data = star_items[local_i][2]
        phi_shifted = (bank.phi_host[bad_idx] + float(shifts_sub[local_i])) % (2.0 * np.pi)
        c_vals = fallback_fn(*star_data, (bank.P_host[bad_idx], bank.ecc_host[bad_idx], phi_shifted))
        all_rows.append(np.full(len(bad_idx), local_i, dtype=np.int32))
        all_cols.append(bad_idx.astype(np.int32))
        all_vals.append(np.asarray(c_vals, dtype=np.float64))
    if all_vals:
        lnL_dev = lnL_dev.at[
            jnp.asarray(np.concatenate(all_rows)),
            jnp.asarray(np.concatenate(all_cols)),
        ].set(jnp.asarray(np.concatenate(all_vals), dtype=jnp.float64))
    return lnL_dev


def _group_stars_by_bucket(stars):
    buckets = {}
    for idx, star in enumerate(stars):
        ws = _build_full_workspace(*star)
        n_pad = len(ws[0])
        buckets.setdefault(n_pad, []).append((idx, ws, star))
    return buckets


def _resolve_phi_shifts(n_stars, randomize_phase, phi_shifts, seed):
    if phi_shifts is not None:
        arr = np.asarray(phi_shifts, dtype=np.float64)
        assert arr.shape == (n_stars,), f'Expected phi_shifts shape ({n_stars},), got {arr.shape}.'
        return arr
    if not randomize_phase:
        return np.zeros(n_stars, dtype=np.float64)
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 2.0 * np.pi, n_stars)


def get_astrometric_likelihoods_batch_gpu(stars, prior_bank, *, phi_shifts=None,
                                          star_batch_size=16, chunk_size=65536, fallback_fn=None):
    '''
    Evaluate exact FP64 log-likelihood arrays for multiple stars sharing a GPU `PriorBank`.
    Stars are grouped by `N_obs` bucket and evaluated via `vmap` across stars and samples.
    '''
    st = _load_jax()
    jnp = st['jnp']
    if not isinstance(prior_bank, PriorBank):
        prior_bank = PriorBank.from_samples(prior_bank)
    n_stars = len(stars)
    if n_stars == 0:
        return []
    shifts_all = _resolve_phi_shifts(n_stars, False, phi_shifts, 0)
    if prior_bank.n_samples == 0:
        return [np.empty(0, dtype=np.float64) for _ in range(n_stars)]
    if fallback_fn is None:
        fallback_fn = _get_default_c_fallback()

    P_flat = prior_bank.P_dev.reshape(-1)[:prior_bank.n_samples]
    phi_flat = prior_bank.phi_dev.reshape(-1)[:prior_bank.n_samples]
    ecc_flat = (
        prior_bank.ecc_dev
        if prior_bank.block_size == 1
        else jnp.repeat(prior_bank.ecc_dev, prior_bank.block_size)[:prior_bank.n_samples]
    )
    results = [None] * n_stars
    max_sub = max(1, min(int(star_batch_size), _MAX_LNL_BYTES // max(8, 8 * prior_bank.n_samples)))
    buckets = _group_stars_by_bucket(stars)
    for items in buckets.values():
        for start in range(0, len(items), max_sub):
            sub = items[start:start + max_sub]
            s_real = len(sub)
            s_pad = _bucket_size(s_real, _STAR_BATCH_BUCKETS) if s_real <= 32 else s_real
            ws_b = _pack_star_bucket(st, sub, s_pad)
            shifts_sub = np.array([shifts_all[it[0]] for it in sub], dtype=np.float64)
            shifts_pad = np.pad(shifts_sub, (0, s_pad - s_real), mode='constant')
            shifts_dev = jnp.asarray(shifts_pad)

            if prior_bank.block_size == 1:
                lnL_dev = _eval_flat_bank_batch(st, ws_b, shifts_dev, prior_bank, chunk_size)
            else:
                lnL_dev = _eval_blocked_bank_batch(st, ws_b, shifts_dev, prior_bank, chunk_size)
            lnL_dev = _apply_gpu_qr_fallback(st, lnL_dev, sub, s_pad, shifts_dev, P_flat, phi_flat, ecc_flat)
            lnL_dev = _apply_c_fallback_to_lnL(st, lnL_dev, sub, shifts_sub, prior_bank, fallback_fn)
            lnL_host = np.asarray(lnL_dev[:s_real, :prior_bank.n_samples], dtype=np.float64)
            for local_i, (orig_idx, _, _) in enumerate(sub):
                results[orig_idx] = lnL_host[local_i]
    return results


def get_astrometric_likelihoods_gpu(t_ast_yr, psi, plx_factor, ast_obs, ast_err, samples,
                                    chunk_size=65536, fallback_fn=None, ecc_block_size=None):
    '''
    Evaluate rejection-sampling log-likelihoods on a JAX accelerator (GPU/TPU) in FP64.
    Accepts either `(P, ecc, phi_p)` arrays or a GPU-resident `PriorBank`.
    '''
    if isinstance(samples, PriorBank):
        if fallback_fn is None:
            fallback_fn = _get_default_c_fallback()
        return get_astrometric_likelihoods_batch_gpu(
            [(t_ast_yr, psi, plx_factor, ast_obs, ast_err)],
            samples,
            phi_shifts=np.zeros(1, dtype=np.float64),
            star_batch_size=1,
            chunk_size=chunk_size,
            fallback_fn=fallback_fn,
        )[0]

    st = _load_jax()
    jnp = st['jnp']
    P, ecc, phi_p = (np.ascontiguousarray(x, dtype=np.float64) for x in samples)
    n = len(P)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if ecc_block_size is not None and ecc_block_size > 1:
        bank = PriorBank(P, ecc, phi_p, block_size=ecc_block_size)
        return get_astrometric_likelihoods_batch_gpu(
            [(t_ast_yr, psi, plx_factor, ast_obs, ast_err)],
            bank,
            phi_shifts=np.zeros(1, dtype=np.float64),
            star_batch_size=1,
            chunk_size=chunk_size,
            fallback_fn=fallback_fn,
        )[0]

    a, W, s2, sc, c2, rr0 = _build_workspace(t_ast_yr, psi, plx_factor, ast_obs, ast_err)
    a_j, W_j, s2_j, sc_j, c2_j = map(jnp.asarray, (a, W, s2, sc, c2))
    rr0_j = jnp.float64(rr0)
    batch_fn = st['batch_fn']

    out = np.empty(n, dtype=np.float64)
    csize = max(1, int(chunk_size))
    p_pad = np.empty(csize, dtype=np.float64)
    phi_pad = np.empty(csize, dtype=np.float64)
    e_pad = np.empty(csize, dtype=np.float64)

    for start in range(0, n, csize):
        end = min(start + csize, n)
        m = end - start
        if m == csize:
            res = batch_fn(a_j, W_j, s2_j, sc_j, c2_j, rr0_j,
                           jnp.asarray(P[start:end]), jnp.asarray(phi_p[start:end]), jnp.asarray(ecc[start:end]))
            out[start:end] = np.asarray(res)
        else:
            p_pad[:m], p_pad[m:] = P[start:end], 100.0
            phi_pad[:m], phi_pad[m:] = phi_p[start:end], 0.0
            e_pad[:m], e_pad[m:] = ecc[start:end], 0.0
            res = batch_fn(a_j, W_j, s2_j, sc_j, c2_j, rr0_j,
                           jnp.asarray(p_pad), jnp.asarray(phi_pad), jnp.asarray(e_pad))
            out[start:end] = np.asarray(res[:m])

    bad = np.where(~np.isfinite(out))[0]
    if len(bad) > 0 and fallback_fn is not None:
        out[bad] = fallback_fn(t_ast_yr, psi, plx_factor, ast_obs, ast_err, (P[bad], ecc[bad], phi_p[bad]))
    return out


def rejection_sample_batch_gpu(stars, prior_bank, *, seed=0, randomize_phase=True, phi_shifts=None,
                               top_k=64, max_posterior_draws=4096, star_batch_size=16,
                               chunk_size=65536, fallback_fn=None):
    '''
    Run end-to-end on-GPU rejection sampling across a batch of stars sharing `prior_bank`.

    Likelihood evaluation, exact `logsumexp` evidence, ESS, top-K selection, and rejection
    `log(u) < lnL - max_lnL` all run on GPU so only surviving posterior draws and compact
    summary statistics cross PCIe to host memory.
    '''
    st = _load_jax()
    jax, jnp = st['jax'], st['jnp']
    if not isinstance(prior_bank, PriorBank):
        prior_bank = PriorBank.from_samples(prior_bank)
    n_stars = len(stars)
    if n_stars == 0:
        return []
    assert prior_bank.n_samples > 0, 'PriorBank must contain at least 1 sample.'
    assert top_k >= 1 and max_posterior_draws >= 1

    if fallback_fn is None:
        fallback_fn = _get_default_c_fallback()
    shifts_all = _resolve_phi_shifts(n_stars, randomize_phase, phi_shifts, seed)
    n_samps = prior_bank.n_samples
    k_eff = min(int(top_k), n_samps)
    m_eff = min(int(max_posterior_draws), n_samps)
    max_sub = max(1, min(int(star_batch_size), _MAX_LNL_BYTES // max(8, 8 * n_samps)))
    valid_1d = jnp.ones(n_samps, dtype=bool)
    P_flat = prior_bank.P_dev.reshape(-1)[:n_samps]
    phi_flat = prior_bank.phi_dev.reshape(-1)[:n_samps]
    ecc_flat = (
        prior_bank.ecc_dev
        if prior_bank.block_size == 1
        else jnp.repeat(prior_bank.ecc_dev, prior_bank.block_size)[:n_samps]
    )

    results = [None] * n_stars
    base_key = jax.random.PRNGKey(int(seed) + 17)
    buckets = _group_stars_by_bucket(stars)

    for items in buckets.values():
        for start in range(0, len(items), max_sub):
            sub = items[start:start + max_sub]
            s_real = len(sub)
            s_pad = _bucket_size(s_real, _STAR_BATCH_BUCKETS) if s_real <= 32 else s_real
            ws_b = _pack_star_bucket(st, sub, s_pad)
            shifts_sub = np.array([shifts_all[it[0]] for it in sub], dtype=np.float64)
            shifts_pad = np.pad(shifts_sub, (0, s_pad - s_real), mode='constant')
            shifts_dev = jnp.asarray(shifts_pad)

            if prior_bank.block_size == 1:
                lnL_dev = _eval_flat_bank_batch(st, ws_b, shifts_dev, prior_bank, chunk_size)
            else:
                lnL_dev = _eval_blocked_bank_batch(st, ws_b, shifts_dev, prior_bank, chunk_size)
            lnL_dev = _apply_gpu_qr_fallback(st, lnL_dev, sub, s_pad, shifts_dev, P_flat, phi_flat, ecc_flat)
            lnL_dev = _apply_c_fallback_to_lnL(st, lnL_dev, sub, shifts_sub, prior_bank, fallback_fn)

            batch_key = jax.random.fold_in(base_key, sub[0][0])
            valid_mat = jnp.broadcast_to(valid_1d, (s_pad, n_samps))
            max_lnL, log_ev, ess, n_acc, post_idx, top_vals, top_idx = st['reduce_reject_fn'](
                lnL_dev, valid_mat, batch_key, m_eff, k_eff
            )

            # Gather only surviving draws & top-K on GPU before transferring to CPU
            post_P = P_flat[post_idx[:s_real]]
            post_ecc = ecc_flat[post_idx[:s_real]]
            post_phi = jnp.mod(phi_flat[post_idx[:s_real]] + shifts_dev[:s_real, None], 2.0 * np.pi)
            post_lnL = jnp.take_along_axis(lnL_dev[:s_real], post_idx[:s_real], axis=1)

            top_P = P_flat[top_idx[:s_real]]
            top_ecc = ecc_flat[top_idx[:s_real]]
            top_phi = jnp.mod(phi_flat[top_idx[:s_real]] + shifts_dev[:s_real, None], 2.0 * np.pi)

            (
                max_lnL_h, log_ev_h, ess_h, n_acc_h,
                post_P_h, post_ecc_h, post_phi_h, post_lnL_h,
                top_P_h, top_ecc_h, top_phi_h, top_vals_h,
            ) = jax.device_get((
                max_lnL[:s_real], log_ev[:s_real], ess[:s_real], n_acc[:s_real],
                post_P, post_ecc, post_phi, post_lnL,
                top_P, top_ecc, top_phi, top_vals[:s_real],
            ))

            for local_i, (orig_idx, _, _) in enumerate(sub):
                n_keep = min(int(n_acc_h[local_i]), m_eff)
                results[orig_idx] = {
                    'P': np.asarray(post_P_h[local_i, :n_keep], dtype=np.float64),
                    'ecc': np.asarray(post_ecc_h[local_i, :n_keep], dtype=np.float64),
                    'phi_p': np.asarray(post_phi_h[local_i, :n_keep], dtype=np.float64),
                    'lnL': np.asarray(post_lnL_h[local_i, :n_keep], dtype=np.float64),
                    'n_accepted': int(n_acc_h[local_i]),
                    'n_samples': n_samps,
                    'max_lnL': float(max_lnL_h[local_i]),
                    'log_evidence': float(log_ev_h[local_i]),
                    'ess': float(ess_h[local_i]),
                    'phi_shift': float(shifts_sub[local_i]),
                    'top_k': {
                        'P': np.asarray(top_P_h[local_i], dtype=np.float64),
                        'ecc': np.asarray(top_ecc_h[local_i], dtype=np.float64),
                        'phi_p': np.asarray(top_phi_h[local_i], dtype=np.float64),
                        'lnL': np.asarray(top_vals_h[local_i], dtype=np.float64),
                    },
                }
    return results


def rejection_sample_gpu(t_ast_yr, psi, plx_factor, ast_obs, ast_err, prior_bank, **kwargs):
    '''Single-star wrapper around `rejection_sample_batch_gpu()`.'''
    return rejection_sample_batch_gpu([(t_ast_yr, psi, plx_factor, ast_obs, ast_err)], prior_bank, **kwargs)[0]
