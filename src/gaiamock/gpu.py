'''
Optional portable GPU/TPU backend for low-SNR rejection-sampling likelihoods using JAX (FP64).

Runs on NVIDIA CUDA, AMD ROCm, Google TPU, or CPU whenever `jax` is installed, with zero
compiled GPU extensions. Ill-conditioned or ultra-high-SNR samples (typically <1%) fall back
automatically to the exact C Gram-Schmidt solver so results match GSL to machine precision.

Supports both single-star evaluation (`get_astrometric_likelihoods_gpu`) and multi-star
bucketed batch evaluation / streaming Stage 1B screening sharing a device-resident
`PriorBank` (`get_astrometric_likelihoods_batch_gpu`, `screen_astrometric_likelihoods_batch_gpu`).
'''
import numpy as np

_JAX_STATE = None
_STAR_BATCH_BUCKETS = (1, 4, 8, 16, 32, 64)
_CHUNK_BUCKETS = (1024, 2048, 4096, 8192, 16384, 32768, 65536)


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

    def kepler_orvara(a_arr, P, phi_p, e):
        bounds = en - e * sin_en
        d1 = 1.0 / (1.0 - e * cos_en)
        d2 = -0.5 * e * sin_en * d1 * d1 * d1
        idx = 1.0 / (bounds[1:] - bounds[:-1])
        a1, a2 = d1[:-1], d2[:-1]
        b0 = idx * (-a2 - idx * (a1 - idx * (pi / 12.0)))
        b1 = idx * (-2.0 * a2 - idx * (a1 - d1[1:]))
        b2 = idx * (d2[1:] - a2)
        c0 = en[:-1]
        c3 = b2 - 4.0 * b1 + 10.0 * b0
        c4 = (-2.0 * b2 + 7.0 * b1 - 15.0 * b0) * idx
        c5 = (b2 - 3.0 * b1 + 6.0 * b0) * idx * idx

        mi = a_arr / P - phi_p
        m = mi - two_pi * jnp.floor(mi / two_pi)
        lower = m > pi
        m = jnp.where(lower, two_pi - m, m)

        k = jnp.clip(jnp.sum(m[:, None] > bounds[None, 1:12], axis=1), 0, 11)
        x = m - bounds[k]
        e_poly = c0[k] + x * (a1[k] + x * (a2[k] + x * (c3[k] + x * (c4[k] + x * c5[k]))))

        ome = jnp.maximum(1.0 - e, 1e-15)
        sq_ome = jnp.sqrt(ome)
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

    def lnL_one(a_arr, W, s2, sc, c2, rr0, P, phi_p, e):
        c_e, s_e = kepler_orvara(a_arr, P, phi_p, e)
        x = c_e - e
        y = jnp.sqrt(jnp.maximum(1.0 - e * e, 0.0)) * s_e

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

    def lnL_star_chunk(star_tup, P, phi_p, e):
        a_arr, W, s2, sc, c2, rr0, phi_shift = star_tup
        return jax.vmap(
            lambda p, ph, ec: lnL_one(a_arr, W, s2, sc, c2, rr0, p, ph + phi_shift, ec),
            in_axes=(0, 0, 0),
        )(P, phi_p, e)

    def scan_stars(a_b, W_b, s2_b, sc_b, c2_b, rr0_b, shifts, P, phi_p, e):
        def body(_, star_tup):
            return None, lnL_star_chunk(star_tup, P, phi_p, e)
        _, res = jax.lax.scan(body, None, (a_b, W_b, s2_b, sc_b, c2_b, rr0_b, shifts))
        return res

    batch_fn = jax.jit(jax.vmap(lnL_one, in_axes=(None, None, None, None, None, None, 0, 0, 0)))
    batch_star_fn = jax.jit(scan_stars)

    def _reduce_online(m, s1, s2, best_idx, chunk_lnL, valid_mask, start):
        finite = valid_mask & jnp.isfinite(chunk_lnL)
        safe = jnp.where(finite, chunk_lnL, -jnp.inf)
        chunk_max = jnp.max(safe, axis=1)
        chunk_arg = jnp.argmax(safe, axis=1) + start

        m_new = jnp.maximum(m, chunk_max)
        has_new = jnp.isfinite(m_new)
        m_ref = jnp.where(has_new, m_new, 0.0)

        scale_old = jnp.where(jnp.isfinite(m), jnp.exp(m - m_ref), 0.0)
        w_chunk = jnp.where(finite, jnp.exp(safe - m_ref[:, None]), 0.0)
        s1_new = s1 * scale_old + jnp.sum(w_chunk, axis=1)
        s2_new = s2 * (scale_old * scale_old) + jnp.sum(w_chunk * w_chunk, axis=1)

        take_chunk = chunk_max > m
        best_idx_new = jnp.where(take_chunk, chunk_arg, best_idx)
        return m_new, s1_new, s2_new, best_idx_new

    reduce_chunk_fn = jax.jit(_reduce_online)

    def _reduce_topk(top_vals, top_idx, chunk_lnL, valid_mask, start, k):
        safe = jnp.where(valid_mask & jnp.isfinite(chunk_lnL), chunk_lnL, -jnp.inf)
        c_vals, c_loc = jax.lax.top_k(safe, k)
        c_idx = c_loc + start
        merged_vals = jnp.concatenate([top_vals, c_vals], axis=1)
        merged_idx = jnp.concatenate([top_idx, c_idx], axis=1)
        new_vals, sel = jax.lax.top_k(merged_vals, k)
        new_idx = jnp.take_along_axis(merged_idx, sel, axis=1)
        return new_vals, new_idx

    reduce_topk_fn = jax.jit(_reduce_topk, static_argnums=(5,))

    _JAX_STATE = (jax, jnp, batch_fn, batch_star_fn, reduce_chunk_fn, reduce_topk_fn)
    return _JAX_STATE


def has_gpu_accelerator():
    try:
        jax, _, _, _, _, _ = _load_jax()
        return any(d.platform in ('gpu', 'tpu') for d in jax.devices())
    except Exception:
        return False


def _bucket_n_obs(n):
    '''Round n_obs up to a fixed bucket size so XLA compiles only a handful of shapes across stars.'''
    n = max(1, int(n))
    step = 32 if n <= 256 else (128 if n <= 1024 else 256)
    return ((n + step - 1) // step) * step


def _bucket_choice(val, choices):
    for c in choices:
        if val <= c:
            return c
    return choices[-1]


def _choose_chunk_size(n_samples, s_pad, n_pad, requested_chunk):
    del s_pad  # lax.scan evaluates one star's chunk at a time in VRAM
    cap = int(requested_chunk) if n_pad <= 256 else min(int(requested_chunk), 16384)
    cap = max(_CHUNK_BUCKETS[0], cap)
    if n_samples <= cap:
        return _bucket_choice(n_samples, _CHUNK_BUCKETS)
    best = _CHUNK_BUCKETS[0]
    for c in _CHUNK_BUCKETS:
        if c <= cap:
            best = c
    return best


def _build_workspace(t_ast_yr, psi, plx_factor, ast_obs, ast_err):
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
    sw, cw, r0 = np.sin(psi) * iw, np.cos(psi) * iw, y * iw
    Q = np.zeros((5, n), dtype=np.float64)
    nq = 0
    for col in (sw, t * sw, cw, t * cw, pf * iw):
        v = col.copy()
        nrm0 = np.linalg.norm(v)
        for _ in range(2):
            for k in range(nq):
                v -= np.dot(Q[k], v) * Q[k]
        nrm = np.linalg.norm(v)
        if nrm0 > 0.0 and (nrm / nrm0) > 1e-10:
            Q[nq] = v / nrm
            nq += 1
    for _ in range(2):
        for k in range(nq):
            r0 -= np.dot(Q[k], r0) * Q[k]
    W = np.zeros((n_pad, 12), dtype=np.float64)
    for k in range(nq):
        W[:n, k] = Q[k] * sw
        W[:n, 5 + k] = Q[k] * cw
    W[:n, 10] = r0 * sw
    W[:n, 11] = r0 * cw
    s2 = np.zeros(n_pad, dtype=np.float64)
    sc = np.zeros(n_pad, dtype=np.float64)
    c2 = np.zeros(n_pad, dtype=np.float64)
    s2[:n], sc[:n], c2[:n] = sw * sw, sw * cw, cw * cw
    return a, W, s2, sc, c2, float(np.dot(r0, r0))


class PriorBank:
    '''
    Device-resident FP64 prior bank `(P, ecc, phi_p)` shared across stars in GPU batch calls.

    Uploading the prior once to accelerator memory removes repeated host-to-device transfers
    when evaluating or screening thousands of stars against the same prior ensemble.
    '''

    def __init__(self, P, ecc, phi_p):
        _, jnp, _, _, _, _ = _load_jax()
        self.P_host = np.ascontiguousarray(P, dtype=np.float64)
        self.ecc_host = np.ascontiguousarray(ecc, dtype=np.float64)
        self.phi_host = np.ascontiguousarray(phi_p, dtype=np.float64)
        assert self.P_host.ndim == 1 and self.ecc_host.ndim == 1 and self.phi_host.ndim == 1
        assert len(self.P_host) == len(self.ecc_host) == len(self.phi_host)

        self.n_samples = len(self.P_host)
        self.P_dev = jnp.asarray(self.P_host)
        self.ecc_dev = jnp.asarray(self.ecc_host)
        self.phi_dev = jnp.asarray(self.phi_host)

    @classmethod
    def generate(cls, n_samples, P_range=(10.0, 10000.0), seed=0):
        '''Draw uniform-in-frequency `(P, ecc, phi_p)` prior samples and upload once to device.'''
        n_samples = int(n_samples)
        assert n_samples >= 0
        assert len(P_range) == 2 and 0.0 < P_range[0] < P_range[1]
        if n_samples == 0:
            empty = np.empty(0, dtype=np.float64)
            return cls(empty, empty, empty)

        rng = np.random.default_rng(seed)
        P = 1.0 / rng.uniform(1.0 / P_range[1], 1.0 / P_range[0], n_samples)
        ecc = rng.uniform(0.0, 1.0, n_samples)
        phi_p = rng.uniform(0.0, 2.0 * np.pi, n_samples)
        return cls(P, ecc, phi_p)

    @classmethod
    def from_samples(cls, samples):
        '''Wrap an existing `(P, ecc, phi_p)` tuple into a device-resident `PriorBank`.'''
        P, ecc, phi_p = samples
        return cls(P, ecc, phi_p)


def _resolve_phi_shifts(n_stars, phi_shifts, randomize_phase, seed):
    if phi_shifts is not None:
        arr = np.asarray(phi_shifts, dtype=np.float64)
        assert arr.shape == (n_stars,), f'Expected phi_shifts shape ({n_stars},), got {arr.shape}.'
        return arr
    if not randomize_phase:
        return np.zeros(n_stars, dtype=np.float64)
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 2.0 * np.pi, n_stars)


def _get_default_c_fallback():
    try:
        from .gaiamock import get_astrometric_likelihoods_worker
        return get_astrometric_likelihoods_worker
    except Exception:
        return None


def _group_stars_by_bucket(stars):
    buckets = {}
    for idx, star in enumerate(stars):
        ws = _build_workspace(*star)
        n_pad = len(ws[0])
        buckets.setdefault(n_pad, []).append((idx, ws, star))
    return buckets


def _pack_star_bucket(jnp, sub, s_pad):
    ws_list = [item[1] for item in sub]
    while len(ws_list) < s_pad:
        ws_list.append(ws_list[0])
    a_b = jnp.asarray(np.stack([w[0] for w in ws_list]))
    W_b = jnp.asarray(np.stack([w[1] for w in ws_list]))
    s2_b = jnp.asarray(np.stack([w[2] for w in ws_list]))
    sc_b = jnp.asarray(np.stack([w[3] for w in ws_list]))
    c2_b = jnp.asarray(np.stack([w[4] for w in ws_list]))
    rr0_b = jnp.asarray(np.array([w[5] for w in ws_list], dtype=np.float64))
    return a_b, W_b, s2_b, sc_b, c2_b, rr0_b


def _pad_chunk_slices(jnp, bank, start, end, csize):
    m = end - start
    if m == csize:
        return (
            bank.P_dev[start:end],
            bank.phi_dev[start:end],
            bank.ecc_dev[start:end],
            m,
        )
    pad = csize - m
    p_c = jnp.pad(bank.P_dev[start:end], (0, pad), constant_values=100.0)
    ph_c = jnp.pad(bank.phi_dev[start:end], (0, pad), constant_values=0.0)
    e_c = jnp.pad(bank.ecc_dev[start:end], (0, pad), constant_values=0.0)
    return p_c, ph_c, e_c, m


def _merge_fallback_into_online(m_old, s1_old, s2_old, b_old, c_vals, bad_idx):
    fin = np.isfinite(c_vals)
    if not np.any(fin):
        return m_old, s1_old, s2_old, b_old
    v_fin = c_vals[fin]
    i_fin = bad_idx[fin]
    b_arg = int(np.argmax(v_fin))
    m_c = float(v_fin[b_arg])
    m_new = max(m_old, m_c)
    scale_old = float(np.exp(m_old - m_new)) if np.isfinite(m_old) else 0.0
    w_c = np.exp(v_fin - m_new)
    s1_new = s1_old * scale_old + float(np.sum(w_c))
    s2_new = s2_old * (scale_old * scale_old) + float(np.sum(w_c * w_c))
    b_new = int(i_fin[b_arg]) if m_c > m_old else b_old
    return m_new, s1_new, s2_new, b_new


def _merge_fallback_into_topk(tk_vals, tk_idx, c_vals, bad_idx, k_eff):
    fin = np.isfinite(c_vals)
    if not np.any(fin):
        return tk_vals, tk_idx
    merged_v = np.concatenate([tk_vals, c_vals[fin]])
    merged_i = np.concatenate([tk_idx, bad_idx[fin]])
    order = np.argsort(merged_v)[::-1][:k_eff]
    return merged_v[order], merged_i[order]


def get_astrometric_likelihoods_batch_gpu(stars, prior_bank, *, phi_shifts=None,
                                          randomize_phase=False, seed=0,
                                          star_batch_size=8, chunk_size=65536, fallback_fn=None):
    '''
    Evaluate exact FP64 log-likelihood arrays for multiple stars sharing a GPU `PriorBank`.

    Stars are grouped by `N_obs` bucket and evaluated via `lax.scan` over stars with a
    1D `vmap` across samples, eliminating repeated host-to-device prior transfers.
    '''
    _, jnp, _, batch_star_fn, _, _ = _load_jax()
    if not isinstance(prior_bank, PriorBank):
        prior_bank = PriorBank.from_samples(prior_bank)

    n_stars = len(stars)
    if n_stars == 0:
        return []
    shifts_all = _resolve_phi_shifts(n_stars, phi_shifts, randomize_phase, seed)
    if prior_bank.n_samples == 0:
        return [np.empty(0, dtype=np.float64) for _ in range(n_stars)]
    if fallback_fn is None:
        fallback_fn = _get_default_c_fallback()

    s_batch_max = max(1, int(star_batch_size))
    n_samps = prior_bank.n_samples
    results = [None] * n_stars
    buckets = _group_stars_by_bucket(stars)

    for n_pad, items in buckets.items():
        for s_start in range(0, len(items), s_batch_max):
            sub = items[s_start:s_start + s_batch_max]
            s_real = len(sub)
            s_pad = _bucket_choice(s_real, _STAR_BATCH_BUCKETS) if s_real <= _STAR_BATCH_BUCKETS[-1] else s_real
            a_b, W_b, s2_b, sc_b, c2_b, rr0_b = _pack_star_bucket(jnp, sub, s_pad)
            shifts_sub = np.array([shifts_all[it[0]] for it in sub], dtype=np.float64)
            shifts_dev = jnp.asarray(np.pad(shifts_sub, (0, s_pad - s_real), mode='constant'))

            csize = _choose_chunk_size(n_samps, s_pad, n_pad, chunk_size)
            out_host = np.empty((s_real, n_samps), dtype=np.float64)
            for c_start in range(0, n_samps, csize):
                c_end = min(c_start + csize, n_samps)
                p_c, ph_c, e_c, m = _pad_chunk_slices(jnp, prior_bank, c_start, c_end, csize)
                chunk_dev = batch_star_fn(a_b, W_b, s2_b, sc_b, c2_b, rr0_b, shifts_dev, p_c, ph_c, e_c)
                out_host[:, c_start:c_end] = np.asarray(chunk_dev[:s_real, :m], dtype=np.float64)

            for local_i, (orig_idx, _, star_data) in enumerate(sub):
                row = out_host[local_i]
                if fallback_fn is not None:
                    bad = np.flatnonzero(~np.isfinite(row))
                    if len(bad) > 0:
                        phi_shifted = (prior_bank.phi_host[bad] + shifts_sub[local_i]) % (2.0 * np.pi)
                        row[bad] = fallback_fn(
                            *star_data, (prior_bank.P_host[bad], prior_bank.ecc_host[bad], phi_shifted)
                        )
                results[orig_idx] = row
    return results


def screen_astrometric_likelihoods_batch_gpu(stars, prior_bank, *, phi_shifts=None,
                                             randomize_phase=False, seed=0,
                                             star_batch_size=8, chunk_size=65536,
                                             top_k=0, fallback_fn=None):
    '''
    Stream Stage 1B rejection-sampling reductions across many stars on GPU without
    downloading the full `(N_stars, N_samples)` likelihood matrix to host RAM.

    Returns a dict of length-`N_stars` NumPy arrays: `max_lnL`, `best_P`, `best_ecc`,
    `best_phi_p`, `chi2_5par`, `delta_chi2`, `log_evidence`, `ess`, `n_fallback`, plus
    `top_k_lnL`, `top_k_P`, `top_k_ecc`, `top_k_phi_p` when `top_k > 0`.
    '''
    _, jnp, _, batch_star_fn, reduce_chunk_fn, reduce_topk_fn = _load_jax()
    if not isinstance(prior_bank, PriorBank):
        prior_bank = PriorBank.from_samples(prior_bank)

    n_stars = len(stars)
    n_samps = prior_bank.n_samples
    top_k = int(top_k)
    assert 0 <= top_k <= 1024, 'top_k must be in [0, 1024].'
    k_eff = min(top_k, n_samps) if (top_k > 0 and n_samps > 0) else 0

    out = {
        'max_lnL': np.full(n_stars, -np.inf, dtype=np.float64),
        'best_P': np.full(n_stars, np.nan, dtype=np.float64),
        'best_ecc': np.full(n_stars, np.nan, dtype=np.float64),
        'best_phi_p': np.full(n_stars, np.nan, dtype=np.float64),
        'chi2_5par': np.empty(n_stars, dtype=np.float64),
        'delta_chi2': np.full(n_stars, -np.inf, dtype=np.float64),
        'log_evidence': np.full(n_stars, -np.inf, dtype=np.float64),
        'ess': np.zeros(n_stars, dtype=np.float64),
        'n_fallback': np.zeros(n_stars, dtype=np.int64),
    }
    if top_k > 0:
        out['top_k_lnL'] = np.full((n_stars, k_eff), -np.inf, dtype=np.float64)
        out['top_k_P'] = np.full((n_stars, k_eff), np.nan, dtype=np.float64)
        out['top_k_ecc'] = np.full((n_stars, k_eff), np.nan, dtype=np.float64)
        out['top_k_phi_p'] = np.full((n_stars, k_eff), np.nan, dtype=np.float64)

    if n_stars == 0:
        return out

    shifts_all = _resolve_phi_shifts(n_stars, phi_shifts, randomize_phase, seed)
    buckets = _group_stars_by_bucket(stars)
    if n_samps == 0:
        for items in buckets.values():
            for orig_idx, ws, _ in items:
                out['chi2_5par'][orig_idx] = ws[5]
        return out

    if fallback_fn is None:
        fallback_fn = _get_default_c_fallback()

    s_batch_max = max(1, int(star_batch_size))
    for n_pad, items in buckets.items():
        for s_start in range(0, len(items), s_batch_max):
            sub = items[s_start:s_start + s_batch_max]
            s_real = len(sub)
            s_pad = _bucket_choice(s_real, _STAR_BATCH_BUCKETS) if s_real <= _STAR_BATCH_BUCKETS[-1] else s_real
            a_b, W_b, s2_b, sc_b, c2_b, rr0_b = _pack_star_bucket(jnp, sub, s_pad)
            shifts_sub = np.array([shifts_all[it[0]] for it in sub], dtype=np.float64)
            shifts_dev = jnp.asarray(np.pad(shifts_sub, (0, s_pad - s_real), mode='constant'))

            csize = _choose_chunk_size(n_samps, s_pad, n_pad, chunk_size)
            col_idx = jnp.arange(csize, dtype=jnp.int32)
            m_run = jnp.full(s_pad, -jnp.inf, dtype=jnp.float64)
            s1_run = jnp.zeros(s_pad, dtype=jnp.float64)
            s2_run = jnp.zeros(s_pad, dtype=jnp.float64)
            best_run = jnp.zeros(s_pad, dtype=jnp.int32)
            if k_eff > 0:
                tk_vals = jnp.full((s_pad, k_eff), -jnp.inf, dtype=jnp.float64)
                tk_idx = jnp.zeros((s_pad, k_eff), dtype=jnp.int32)

            bad_lists = [[] for _ in range(s_real)]
            for c_start in range(0, n_samps, csize):
                c_end = min(c_start + csize, n_samps)
                p_c, ph_c, e_c, m = _pad_chunk_slices(jnp, prior_bank, c_start, c_end, csize)
                chunk_dev = batch_star_fn(a_b, W_b, s2_b, sc_b, c2_b, rr0_b, shifts_dev, p_c, ph_c, e_c)

                bad_mask = ~jnp.isfinite(chunk_dev[:s_real, :m])
                if int(jnp.sum(bad_mask)) > 0:
                    bad_host = np.asarray(bad_mask, dtype=bool)
                    for local_i in range(s_real):
                        loc = np.flatnonzero(bad_host[local_i])
                        if len(loc) > 0:
                            bad_lists[local_i].append(c_start + loc)

                valid_mask = (col_idx < m)[None, :]
                m_run, s1_run, s2_run, best_run = reduce_chunk_fn(
                    m_run, s1_run, s2_run, best_run, chunk_dev, valid_mask, c_start
                )
                if k_eff > 0:
                    tk_vals, tk_idx = reduce_topk_fn(tk_vals, tk_idx, chunk_dev, valid_mask, c_start, k_eff)

            m_h = np.array(m_run[:s_real], dtype=np.float64, copy=True)
            s1_h = np.array(s1_run[:s_real], dtype=np.float64, copy=True)
            s2_h = np.array(s2_run[:s_real], dtype=np.float64, copy=True)
            b_h = np.array(best_run[:s_real], dtype=np.int64, copy=True)
            if k_eff > 0:
                tk_v_h = np.array(tk_vals[:s_real], dtype=np.float64, copy=True)
                tk_i_h = np.array(tk_idx[:s_real], dtype=np.int64, copy=True)

            for local_i, (orig_idx, ws, star_data) in enumerate(sub):
                rr0 = ws[5]
                out['chi2_5par'][orig_idx] = rr0
                if bad_lists[local_i]:
                    bad_idx = np.concatenate(bad_lists[local_i]).astype(np.int64)
                    out['n_fallback'][orig_idx] = len(bad_idx)
                    if fallback_fn is not None:
                        phi_shifted = (prior_bank.phi_host[bad_idx] + shifts_sub[local_i]) % (2.0 * np.pi)
                        c_vals = np.asarray(
                            fallback_fn(
                                *star_data,
                                (prior_bank.P_host[bad_idx], prior_bank.ecc_host[bad_idx], phi_shifted),
                            ),
                            dtype=np.float64,
                        )
                        m_h[local_i], s1_h[local_i], s2_h[local_i], b_h[local_i] = _merge_fallback_into_online(
                            float(m_h[local_i]), float(s1_h[local_i]), float(s2_h[local_i]),
                            int(b_h[local_i]), c_vals, bad_idx,
                        )
                        if k_eff > 0:
                            tk_v_h[local_i], tk_i_h[local_i] = _merge_fallback_into_topk(
                                tk_v_h[local_i], tk_i_h[local_i], c_vals, bad_idx, k_eff
                            )

                if np.isfinite(m_h[local_i]) and s1_h[local_i] > 0.0:
                    bi = int(b_h[local_i])
                    out['max_lnL'][orig_idx] = m_h[local_i]
                    out['best_P'][orig_idx] = prior_bank.P_host[bi]
                    out['best_ecc'][orig_idx] = prior_bank.ecc_host[bi]
                    out['best_phi_p'][orig_idx] = (prior_bank.phi_host[bi] + shifts_sub[local_i]) % (2.0 * np.pi)
                    out['delta_chi2'][orig_idx] = 2.0 * m_h[local_i] + rr0
                    out['log_evidence'][orig_idx] = m_h[local_i] + np.log(s1_h[local_i]) - np.log(n_samps)
                    out['ess'][orig_idx] = (s1_h[local_i] * s1_h[local_i]) / s2_h[local_i] if s2_h[local_i] > 0.0 else 0.0
                if k_eff > 0:
                    ti = tk_i_h[local_i]
                    tv = tk_v_h[local_i]
                    fin = np.isfinite(tv)
                    out['top_k_lnL'][orig_idx, fin] = tv[fin]
                    out['top_k_P'][orig_idx, fin] = prior_bank.P_host[ti[fin]]
                    out['top_k_ecc'][orig_idx, fin] = prior_bank.ecc_host[ti[fin]]
                    out['top_k_phi_p'][orig_idx, fin] = (
                        prior_bank.phi_host[ti[fin]] + shifts_sub[local_i]
                    ) % (2.0 * np.pi)
    return out


def get_astrometric_likelihoods_gpu(t_ast_yr, psi, plx_factor, ast_obs, ast_err, samples,
                                    chunk_size=65536, fallback_fn=None):
    '''
    Evaluate rejection-sampling log-likelihoods on a JAX accelerator (GPU/TPU) in FP64.
    Accepts either `(P, ecc, phi_p)` arrays or a GPU-resident `PriorBank`.
    Pads partial tail chunks to `chunk_size` so XLA compiles only once per `n_obs`.
    '''
    _, jnp, batch_fn, _, _, _ = _load_jax()
    if isinstance(samples, PriorBank):
        P, ecc, phi_p = samples.P_host, samples.ecc_host, samples.phi_host
        n = samples.n_samples
        use_bank = True
    else:
        P, ecc, phi_p = (np.ascontiguousarray(x, dtype=np.float64) for x in samples)
        n = len(P)
        use_bank = False

    if n == 0:
        return np.empty(0, dtype=np.float64)

    a, W, s2, sc, c2, rr0 = _build_workspace(t_ast_yr, psi, plx_factor, ast_obs, ast_err)
    a_j, W_j, s2_j, sc_j, c2_j = map(jnp.asarray, (a, W, s2, sc, c2))
    rr0_j = jnp.float64(rr0)

    out = np.empty(n, dtype=np.float64)
    csize = max(1, int(chunk_size))
    p_pad = None if use_bank else np.empty(csize, dtype=np.float64)
    phi_pad = None if use_bank else np.empty(csize, dtype=np.float64)
    e_pad = None if use_bank else np.empty(csize, dtype=np.float64)

    for start in range(0, n, csize):
        end = min(start + csize, n)
        m = end - start
        if use_bank:
            p_c, ph_c, e_c, _ = _pad_chunk_slices(jnp, samples, start, end, csize)
            res = batch_fn(a_j, W_j, s2_j, sc_j, c2_j, rr0_j, p_c, ph_c, e_c)
            out[start:end] = np.asarray(res[:m])
        elif m == csize:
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
