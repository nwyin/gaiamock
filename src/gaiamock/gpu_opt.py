'''
Batched FP64 JAX GPU/TPU global orbit optimizer (`periodogram_multistart_v2`).

Ports the multi-stage `astfit_v2_search` pipeline from `kepler_solve_astrometry.c` to
batched FP64 JAX across stars sharing an `N_obs` bucket:
  1. Uniform-in-frequency circular periodogram.
  2. Top-12 local minima + neighbor frequencies / harmonics + long-period anchors.
  3. 4096-entry Kepler lookup table eccentric seed grid + top-12 exact rescore per seed.
  4. Batched multi-start Levenberg-Marquardt in `(ln P, e cos phi_p, e sin phi_p)` with
     analytic Golub-Pereyra variable-projection Jacobian (including the exact e -> 0 limit).
  5. Tight final Nelder-Mead polish on each star's winning solution.
'''
import numpy as np

from .gpu import _STAR_BATCH_BUCKETS, _bucket_size, _build_full_workspace, _load_jax

_GRID_NT = 4096
_GRID_E = (0.2, 0.4, 0.6, 0.8, 0.95)
_GRID_N_RESCORE = 12
_N_PEAKS = 12
_N_DENSE_PEAKS = 4
_ANCHOR_MIN_OVER_T = 0.25
_ANCHOR_DLNP = 0.08
_N_PHASE_PEAK = 36
_N_PHASE_ANCHOR = 18
_LM_N_CIRC = 8
_LM_N_ECC = 12
_LM_MAX_ITER = 60
_LM_MAX_STEPS = 160
_LM_ATOL = 1e-4
_FINAL_STEP_SCALE = 0.015
_FINAL_NM_MAX_ITER = 400
_FINAL_NM_FTOL = 1e-7
_FINAL_NM_XTOL = 1e-8

_OPT_STATE = None


def _build_kepler_lookup_tables():
    '''Build exact FP64 4096-interval (X, Y) lookup tables matching C grid_tables_init().'''
    M = 2.0 * np.pi * np.arange(_GRID_NT + 1, dtype=np.float64) / _GRID_NT
    X = np.empty((len(_GRID_E), _GRID_NT + 1), dtype=np.float64)
    Y = np.empty((len(_GRID_E), _GRID_NT + 1), dtype=np.float64)
    for ie, e in enumerate(_GRID_E):
        sq = np.sqrt(1.0 - e * e)
        sin_m = np.sin(M)
        E = M + (-0.5 * e * e * e + e + (e * e + 1.5 * np.cos(M) * e * e * e) * np.cos(M)) * sin_m
        # Refine to 1e-15 with Newton-Raphson
        for _ in range(30):
            d = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
            E -= d
            if np.max(np.abs(d)) < 1e-15:
                break
        X[ie] = np.cos(E) - e
        Y[ie] = sq * np.sin(E)
    return X, Y


def _load_opt_jax():
    global _OPT_STATE
    if _OPT_STATE is not None:
        return _OPT_STATE

    st = _load_jax()
    jax, jnp = st['jax'], st['jnp']
    kepler_spline_table = st['kepler_spline_table']
    kepler_eval_with_table = st['kepler_eval_with_table']
    chi2_qr_jax = st['chi2_qr_jax']

    grid_X_np, grid_Y_np = _build_kepler_lookup_tables()
    grid_X = jnp.asarray(grid_X_np)
    grid_Y = jnp.asarray(grid_Y_np)
    grid_e_arr = jnp.asarray(_GRID_E, dtype=jnp.float64)
    grid_tables = st['build_tables_fn'](grid_e_arr)

    def _cholesky_4x4(S, threshold):
        l00_sq = S[0, 0]
        ok0 = l00_sq > threshold[0]
        l00 = jnp.sqrt(jnp.where(ok0, l00_sq, 1.0))

        l10 = S[1, 0] / l00
        l11_sq = S[1, 1] - l10 * l10
        ok1 = l11_sq > threshold[1]
        l11 = jnp.sqrt(jnp.where(ok1, l11_sq, 1.0))

        l20 = S[2, 0] / l00
        l21 = (S[2, 1] - l20 * l10) / l11
        l22_sq = S[2, 2] - l20 * l20 - l21 * l21
        ok2 = l22_sq > threshold[2]
        l22 = jnp.sqrt(jnp.where(ok2, l22_sq, 1.0))

        l30 = S[3, 0] / l00
        l31 = (S[3, 1] - l30 * l10) / l11
        l32 = (S[3, 2] - l30 * l20 - l31 * l21) / l22
        l33_sq = S[3, 3] - l30 * l30 - l31 * l31 - l32 * l32
        ok3 = l33_sq > threshold[3]
        l33 = jnp.sqrt(jnp.where(ok3, l33_sq, 1.0))

        Lc = jnp.array([
            [l00, 0.0, 0.0, 0.0],
            [l10, l11, 0.0, 0.0],
            [l20, l21, l22, 0.0],
            [l30, l31, l32, l33],
        ])
        return Lc, ok0 & ok1 & ok2 & ok3

    def _solve_lower_4(Lc, b):
        y0 = b[0] / Lc[0, 0]
        y1 = (b[1] - Lc[1, 0] * y0) / Lc[1, 1]
        y2 = (b[2] - Lc[2, 0] * y0 - Lc[2, 1] * y1) / Lc[2, 2]
        y3 = (b[3] - Lc[3, 0] * y0 - Lc[3, 1] * y1 - Lc[3, 2] * y2) / Lc[3, 3]
        return jnp.array([y0, y1, y2, y3])

    def _solve_upper_4(Lc, y):
        b3 = y[3] / Lc[3, 3]
        b2 = (y[2] - Lc[3, 2] * b3) / Lc[2, 2]
        b1 = (y[1] - Lc[2, 1] * b2 - Lc[3, 1] * b3) / Lc[1, 1]
        b0 = (y[0] - Lc[1, 0] * b1 - Lc[2, 0] * b2 - Lc[3, 0] * b3) / Lc[0, 0]
        return jnp.array([b0, b1, b2, b3])

    def _schur_chi2_xy(W, s2, sc, c2, rr0, x, y, thresh_scale=1e-4, diag_ref='H'):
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
        ref = dh if diag_ref == 'H' else jnp.diag(S)
        Lc, ok_chol = _cholesky_4x4(S, thresh_scale * ref)
        ok = ok_chol & jnp.all(ref > 0.0)
        z = _solve_lower_4(Lc, b)
        chi2 = rr0 - jnp.dot(z, z)
        return jnp.where(ok, chi2, jnp.nan), ok

    def circular_chi2_schur(ws, P):
        a, _, _, _, _, W, s2, sc, c2, rr0 = ws
        mi = a / P
        return _schur_chi2_xy(W, s2, sc, c2, rr0, jnp.cos(mi), jnp.sin(mi))

    def circular_chi2_exact(ws, P):
        chi2_s, ok = circular_chi2_schur(ws, P)
        a, sw, cw, Q, r0, _, _, _, _, _ = ws
        mi = a / P
        chi2_q, _ = chi2_qr_jax(Q, r0, sw, cw, jnp.cos(mi), jnp.sin(mi))
        return jnp.where(ok, chi2_s, chi2_q)

    def grid_chi2_approx(ws, P, phi_p, ie):
        a, _, _, _, _, W, s2, sc, c2, rr0 = ws
        u = a / (2.0 * np.pi * P) - phi_p / (2.0 * np.pi)
        u = u - jnp.floor(u)
        x_idx = u * _GRID_NT
        k = jnp.clip(jnp.floor(x_idx).astype(jnp.int32), 0, _GRID_NT - 1)
        f = x_idx - k
        xt = grid_X[ie]
        yt = grid_Y[ie]
        X = xt[k] + f * (xt[k + 1] - xt[k])
        Y = yt[k] + f * (yt[k + 1] - yt[k])
        chi2, ok = _schur_chi2_xy(W, s2, sc, c2, rr0, X, Y, thresh_scale=1e-9, diag_ref='S')
        return chi2, ok

    def exact_chi2_with_grid_table_schur(ws, P, phi_p, ie):
        a, _, _, _, _, W, s2, sc, c2, rr0 = ws
        e = grid_e_arr[ie]
        tbl = jax.tree_util.tree_map(lambda arr: arr[ie], grid_tables)
        cE, sE = kepler_eval_with_table(a, P, phi_p, e, tbl)
        X = cE - e
        Y = tbl[8] * sE
        return _schur_chi2_xy(W, s2, sc, c2, rr0, X, Y)

    def exact_chi2_with_grid_table(ws, P, phi_p, ie):
        a, sw, cw, Q, r0, W, s2, sc, c2, rr0 = ws
        e = grid_e_arr[ie]
        tbl = jax.tree_util.tree_map(lambda arr: arr[ie], grid_tables)
        cE, sE = kepler_eval_with_table(a, P, phi_p, e, tbl)
        X = cE - e
        Y = tbl[8] * sE
        chi2_s, ok = _schur_chi2_xy(W, s2, sc, c2, rr0, X, Y)
        chi2_q, _ = chi2_qr_jax(Q, r0, sw, cw, X, Y)
        return jnp.where(ok, chi2_s, chi2_q)

    def exact_chi2_general(ws, P, phi_p, ecc):
        a, sw, cw, Q, r0, W, s2, sc, c2, rr0 = ws
        tbl = kepler_spline_table(ecc)
        cE, sE = kepler_eval_with_table(a, P, phi_p, ecc, tbl)
        X = cE - ecc
        Y = tbl[8] * sE
        chi2_s, ok = _schur_chi2_xy(W, s2, sc, c2, rr0, X, Y)
        chi2_q, _ = chi2_qr_jax(Q, r0, sw, cw, X, Y)
        return jnp.where(ok, chi2_s, chi2_q)

    def hk_clamp(q, L, U):
        q0 = jnp.clip(q[0], jnp.log(L[0]), jnp.log(U[0]))
        e = jnp.hypot(q[1], q[2])
        too_hi = e > U[2]
        too_lo = e < L[2]
        scale_hi = U[2] / jnp.maximum(e, 1e-30)
        scale_lo = L[2] / jnp.maximum(e, 1e-30)
        q1 = jnp.where(too_hi, q[1] * scale_hi, jnp.where(too_lo, jnp.where(e > 0.0, q[1] * scale_lo, L[2]), q[1]))
        q2 = jnp.where(too_hi, q[2] * scale_hi, jnp.where(too_lo, jnp.where(e > 0.0, q[2] * scale_lo, 0.0), q[2]))
        return jnp.array([q0, q1, q2])

    def lm_state_eval(ws, L, U, q):
        a, sw, cw, Q, r0, _, _, _, _, _ = ws
        ecc = jnp.hypot(q[1], q[2])
        in_bounds = (
            (q[0] >= jnp.log(L[0])) & (q[0] <= jnp.log(U[0]))
            & (ecc >= L[2] - 1e-12) & (ecc <= U[2] + 1e-12)
        )
        P = jnp.exp(q[0])
        phi_p = jnp.arctan2(q[2], q[1])
        ecc_c = jnp.clip(ecc, 0.0, 0.999999999999)
        tbl = kepler_spline_table(ecc_c)
        cE, sE = kepler_eval_with_table(a, P, phi_p, ecc_c, tbl)
        X = cE - ecc_c
        Y = tbl[8] * sE

        B = jnp.stack([X * sw, Y * sw, X * cw, Y * cw], axis=1)
        G = Q @ B
        H = B.T @ B
        b = B.T @ r0
        S = H - G.T @ G
        dh = jnp.diag(H)
        Lc, ok_chol = _cholesky_4x4(S, 1e-4 * dh)
        schur_ok = in_bounds & ok_chol & jnp.all(dh > 0.0)

        # Regularized Cholesky for normal-equation direction when Schur threshold trips
        S_reg = S + jnp.diag(1e-8 * jnp.maximum(dh, 1e-12))
        Lc_reg, _ = _cholesky_4x4(S_reg, jnp.full(4, 1e-30))
        Lc_use = jnp.where(schur_ok, Lc, Lc_reg)

        y_sol = _solve_lower_4(Lc_use, b)
        beta = _solve_upper_4(Lc_use, y_sol)
        gam = G @ beta
        r_schur = r0 - B @ beta + Q.T @ gam
        chi2_schur = jnp.dot(r_schur, r_schur)

        chi2_qr, r_qr = chi2_qr_jax(Q, r0, sw, cw, X, Y)
        chi2 = jnp.where(in_bounds, jnp.where(schur_ok, chi2_schur, chi2_qr), jnp.inf)
        r = jnp.where(schur_ok, r_schur, r_qr)
        return chi2, (schur_ok, P, phi_p, ecc_c, cE, sE, B, G, Lc_use, beta, r)

    def lm_normal_analytic(ws, P, phi_p, e, cE, sE, B, G, Lc, beta, r):
        '''
        Analytic Golub-Pereyra normal equations `(A = J^T J, g = J^T r)` in `(ln P, h, k)`.
        Handles both `e > 1e-8` (exact C `lm_state_normal` port) and the smooth `e -> 0` limit.
        '''
        a, sw, cw, Q, _, _, _, _, _, _ = ws
        Uc = beta[0] * sw + beta[2] * cw
        Vc = beta[1] * sw + beta[3] * cw
        mlp = -a / P

        small_e = e <= 1e-8
        e_safe = jnp.where(small_e, 1.0, e)
        sq = jnp.sqrt(jnp.maximum(1.0 - e * e, 1e-30))
        eosq = e_safe / sq

        D = 1.0 / (1.0 - e * cE)
        dXM = -sE * D
        dYM = sq * cE * D
        dXe = sE * dXM - 1.0
        dYe = sE * dYM - eosq * sE
        dX0 = dXM * mlp
        dY0 = dYM * mlp
        dX1 = -dXM
        dY1 = -dYM

        # Exact e -> 0 limit directly in (h, k) where rotation-in-span(B) drops out of P_perp & B^T r
        M = a / P - phi_p
        cp, sp = jnp.cos(phi_p), jnp.sin(phi_p)
        c2m, s2m = jnp.cos(2.0 * M), jnp.sin(2.0 * M)
        dXe_0 = -1.5 + 0.5 * c2m
        dYe_0 = 0.5 * s2m
        dXpe_0 = 0.5 * s2m
        dYpe_0 = -1.5 - 0.5 * c2m
        dXh_0 = cp * dXe_0 - sp * dXpe_0
        dYh_0 = cp * dYe_0 - sp * dYpe_0
        dXk_0 = sp * dXe_0 + cp * dXpe_0
        dYk_0 = sp * dYe_0 + cp * dYpe_0

        ie = 1.0 / e_safe
        dXh_hi = cp * dXe - sp * ie * dX1
        dYh_hi = cp * dYe - sp * ie * dY1
        dXk_hi = sp * dXe + cp * ie * dX1
        dYk_hi = sp * dYe + cp * ie * dY1

        dXh = jnp.where(small_e, dXh_0, dXh_hi)
        dYh = jnp.where(small_e, dYh_0, dYh_hi)
        dXk = jnp.where(small_e, dXk_0, dXk_hi)
        dYk = jnp.where(small_e, dYk_0, dYk_hi)

        d0 = Uc * dX0 + Vc * dY0
        d1 = Uc * dXh + Vc * dYh
        d2 = Uc * dXk + Vc * dYk
        Dvec = jnp.stack([d0, d1, d2], axis=1)  # (n_pad, 3)

        Qd = Q @ Dvec       # (5, 3)
        Bd = B.T @ Dvec     # (4, 3)
        rs = r * sw
        rc = r * cw
        Dr0 = jnp.array([jnp.dot(dX0, rs), jnp.dot(dY0, rs), jnp.dot(dX0, rc), jnp.dot(dY0, rc)])
        Dr1 = jnp.array([jnp.dot(dXh, rs), jnp.dot(dYh, rs), jnp.dot(dXh, rc), jnp.dot(dYh, rc)])
        Dr2 = jnp.array([jnp.dot(dXk, rs), jnp.dot(dYk, rs), jnp.dot(dXk, rc), jnp.dot(dYk, rc)])
        Dr = jnp.stack([Dr0, Dr1, Dr2], axis=1)  # (4, 3)

        V = Bd - G.T @ Qd
        z = jax.vmap(lambda col: _solve_lower_4(Lc, col), in_axes=1, out_axes=1)(V)
        w = jax.vmap(lambda col: _solve_lower_4(Lc, col), in_axes=1, out_axes=1)(Dr)

        A = Dvec.T @ Dvec - Qd.T @ Qd - z.T @ z + w.T @ w
        g = -(beta @ Dr)
        return 0.5 * (A + A.T), g

    def lm_normal_equations(ws, state):
        _, P, phi_p, ecc_c, cE, sE, B, G, Lc, beta, r = state
        return lm_normal_analytic(ws, P, phi_p, ecc_c, cE, sE, B, G, Lc, beta, r)

    def _chol_solve_3x3(A, g, lam):
        M = A + jnp.diag(lam * (jnp.diag(A) + 1e-12))
        l00_sq = M[0, 0]
        ok0 = l00_sq > 0.0
        l00 = jnp.sqrt(jnp.where(ok0, l00_sq, 1.0))
        l10 = M[1, 0] / l00
        l11_sq = M[1, 1] - l10 * l10
        ok1 = l11_sq > 0.0
        l11 = jnp.sqrt(jnp.where(ok1, l11_sq, 1.0))
        l20 = M[2, 0] / l00
        l21 = (M[2, 1] - l20 * l10) / l11
        l22_sq = M[2, 2] - l20 * l20 - l21 * l21
        ok2 = l22_sq > 0.0
        l22 = jnp.sqrt(jnp.where(ok2, l22_sq, 1.0))

        y0 = -g[0] / l00
        y1 = (-g[1] - l10 * y0) / l11
        y2 = (-g[2] - l20 * y0 - l21 * y1) / l22
        d2 = y2 / l22
        d1 = (y1 - l21 * d2) / l11
        d0 = (y0 - l10 * d1 - l20 * d2) / l00
        return jnp.array([d0, d1, d2]), ok0 & ok1 & ok2

    def lm_single_start(ws, L, U, x0, valid, max_iter, atol):
        q0 = hk_clamp(jnp.array([jnp.log(x0[0]), x0[2] * jnp.cos(x0[1]), x0[2] * jnp.sin(x0[1])]), L, U)
        f0, st0 = lm_state_eval(ws, L, U, q0)
        A0, g0 = lm_normal_equations(ws, st0)
        done0 = (~valid) | (~jnp.isfinite(f0))
        init = (q0, f0, st0, A0, g0, jnp.float64(1e-3), jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0), done0)

        def cond_fn(carry):
            _, _, _, _, _, _, _, _, _, steps, done = carry
            return (steps < _LM_MAX_STEPS) & (~done)

        def body_fn(carry):
            q, f, st_cur, A, g, lam, it, tr, small, steps, done = carry
            d, ok_chol = _chol_solve_3x3(A, g, lam)
            dh = jnp.hypot(d[1], d[2])
            s = jnp.minimum(1.0, jnp.where(jnp.abs(d[0]) > 0.5, 0.5 / jnp.abs(d[0]), 1.0))
            s = jnp.minimum(s, jnp.where(dh > 0.3, 0.3 / dh, 1.0))
            qn = hk_clamp(q + s * d, L, U)
            fn, st_tri = jax.lax.cond(
                ok_chol,
                lambda: lm_state_eval(ws, L, U, qn),
                lambda: (jnp.inf, st_cur),
            )
            accept = ok_chol & (fn < f)

            def on_accept(_):
                A_n, g_n = lm_normal_equations(ws, st_tri)
                small_n = jnp.where((f - fn) < atol, small + 1, 0)
                it_n = it + 1
                done_n = (it_n >= max_iter) | (small_n >= 2) | (~jnp.isfinite(fn))
                return (qn, fn, st_tri, A_n, g_n, jnp.maximum(lam / 3.0, 1e-12), it_n, jnp.int32(0), small_n, steps + 1, done_n)

            def on_reject(_):
                lam_n = jnp.where(ok_chol, lam * 4.0, lam * 10.0)
                tr_n = tr + 1
                done_n = tr_n >= 10
                return (q, f, st_cur, A, g, lam_n, it, tr_n, small, steps + 1, done_n)

            return jax.lax.cond(accept, on_accept, on_reject, operand=None)

        q_fin, f_fin, *_ = jax.lax.while_loop(cond_fn, body_fn, init)
        return q_fin, f_fin

    def _sort_simplex(s, f):
        order = jnp.argsort(f)
        return s[order], f[order]

    def nelder_mead_hk(ws, L, U, q0, T, step_scale, max_iter, ftol, xtol):
        p0 = jnp.exp(q0[0])
        steps = jnp.array([jnp.minimum(0.05, step_scale * p0 / T), 0.08, 0.08])
        s0 = hk_clamp(q0, L, U)
        verts = [s0]
        for i in range(3):
            vi = s0.at[i].add(steps[i])
            vi = hk_clamp(vi, L, U)
            vi_m = hk_clamp(s0.at[i].add(-steps[i]), L, U)
            vi = jnp.where(vi[i] == s0[i], vi_m, vi)
            verts.append(vi)
        s_init = jnp.stack(verts, axis=0)

        def obj(q):
            e = jnp.hypot(q[1], q[2])
            ok = (q[0] >= jnp.log(L[0])) & (q[0] <= jnp.log(U[0])) & (e >= L[2] - 1e-12) & (e <= U[2] + 1e-12)
            c2 = exact_chi2_general(ws, jnp.exp(q[0]), jnp.arctan2(q[2], q[1]), jnp.clip(e, 0.0, 0.999999999999))
            return jnp.where(ok, c2, jnp.inf)

        f_init = jax.vmap(obj)(s_init)
        s_init, f_init = _sort_simplex(s_init, f_init)

        def cond_fn(carry):
            s, f, it, done = carry
            return (it < max_iter) & (~done)

        def body_fn(carry):
            s, f, it, _ = carry
            xspread = jnp.max(jnp.abs(s[1:] - s[0]))
            converged = (jnp.abs(f[3] - f[0]) < ftol) & (xspread < xtol)

            def step_nm(_):
                cen = jnp.mean(s[:3], axis=0)
                xr = hk_clamp(cen + (cen - s[3]), L, U)
                fr = obj(xr)

                def case_best(_):
                    xe = hk_clamp(cen + 2.0 * (xr - cen), L, U)
                    fe = obj(xe)
                    x_use = jnp.where(fe < fr, xe, xr)
                    f_use = jnp.where(fe < fr, fe, fr)
                    return s.at[3].set(x_use), f.at[3].set(f_use)

                def case_mid(_):
                    return s.at[3].set(xr), f.at[3].set(fr)

                def case_contract(_):
                    from_v = jnp.where(fr < f[3], xr, s[3])
                    xc = hk_clamp(cen + 0.5 * (from_v - cen), L, U)
                    fc = obj(xc)

                    def shrink(_):
                        s_sh = jax.vmap(lambda row: hk_clamp(s[0] + 0.5 * (row - s[0]), L, U))(s[1:])
                        f_sh = jax.vmap(obj)(s_sh)
                        return s.at[1:].set(s_sh), f.at[1:].set(f_sh)

                    return jax.lax.cond(fc < f[3], lambda _: (s.at[3].set(xc), f.at[3].set(fc)), shrink, operand=None)

                s_new, f_new = jax.lax.cond(
                    fr < f[0],
                    case_best,
                    lambda _: jax.lax.cond(fr < f[2], case_mid, case_contract, operand=None),
                    operand=None,
                )
                s_new, f_new = _sort_simplex(s_new, f_new)
                return (s_new, f_new, it + 1, jnp.bool_(False))

            return jax.lax.cond(
                converged,
                lambda _: (s, f, it, jnp.bool_(True)),
                step_nm,
                operand=None,
            )

        s_fin, f_fin, _, _ = jax.lax.while_loop(cond_fn, body_fn, (s_init, f_init, jnp.int32(0), jnp.bool_(False)))
        return s_fin[0], f_fin[0]

    def run_v2_batch_kernel(ws_b, T_b, L, U, P_pg, valid_pg, ng_b, na_max_anchor):
        '''Execute Stages 1-5 of periodogram_multistart_v2 on a batch of stars `(S, ...)` in FP64.'''
        S, ng_pad = P_pg.shape

        # Stage 1: Circular periodogram (fast Schur first, exact QR fallback only if any ~ok)
        chi2_pg, ok_pg = jax.vmap(
            lambda ws, p_row: jax.vmap(lambda p: circular_chi2_schur(ws, p))(p_row)
        )(ws_b, P_pg)
        all_ok_pg = jnp.all(ok_pg | (~valid_pg))

        def fix_pg(c):
            chi2_qr_all = jax.vmap(
                lambda ws, p_row: jax.vmap(lambda p: circular_chi2_exact(ws, p))(p_row)
            )(ws_b, P_pg)
            return jnp.where(ok_pg | (~valid_pg), c, chi2_qr_all)

        chi2_pg = jax.lax.cond(all_ok_pg, lambda c: c, fix_pg, chi2_pg)

        # Stage 2: Deepest local minima, neighbor frequencies + harmonics, long-period anchors
        c_masked = jnp.where(valid_pg & jnp.isfinite(chi2_pg), chi2_pg, jnp.inf)
        idx_pg = jnp.arange(ng_pad)[None, :]
        prev_c = jnp.concatenate([jnp.full((S, 1), jnp.inf), c_masked[:, :-1]], axis=1)
        next_c = jnp.concatenate([c_masked[:, 1:], jnp.full((S, 1), jnp.inf)], axis=1)
        is_min = valid_pg & jnp.isfinite(chi2_pg) & ((idx_pg == 0) | (c_masked < prev_c)) & (
            (idx_pg == (ng_b[:, None] - 1)) | (c_masked <= next_c)
        )
        neg_top12, idx12 = jax.lax.top_k(jnp.where(is_min, -c_masked, -jnp.inf), _N_PEAKS)
        peak_chi2 = -neg_top12
        peak_valid = jnp.isfinite(peak_chi2)
        peak_P = jnp.take_along_axis(P_pg, idx12, axis=1)

        offsets = jnp.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0])
        f0 = 1.0 / peak_P[:, :_N_DENSE_PEAKS]  # (S, 4)
        f_neigh = f0[:, :, None] + offsets[None, None, :] / T_b[:, None, None]
        p_neigh = jnp.where(f_neigh > 0.0, 1.0 / jnp.maximum(f_neigh, 1e-30), -1.0)
        p_harm = jnp.stack([2.0 * peak_P[:, :_N_DENSE_PEAKS], 3.0 * peak_P[:, :_N_DENSE_PEAKS]], axis=2)
        p_extra = jnp.concatenate([p_neigh, p_harm], axis=2).reshape(S, 32)
        v_extra = (
            jnp.repeat(peak_valid[:, :_N_DENSE_PEAKS], 8, axis=1)
            & (p_extra >= L[0])
            & (p_extra <= U[0])
        )
        dense_P = jnp.concatenate([peak_P, p_extra], axis=1)  # (S, 44)
        dense_valid = jnp.concatenate([peak_valid, v_extra], axis=1)

        lo = jnp.maximum(L[0], _ANCHOR_MIN_OVER_T * T_b)
        hi = U[0]
        na_s = jnp.where(hi > lo, jnp.maximum(1, jnp.ceil(jnp.log(hi / lo) / _ANCHOR_DLNP).astype(jnp.int32)), -1)
        a_idx = jnp.arange(na_max_anchor)[None, :]
        anchor_valid = (hi > lo)[:, None] & (a_idx <= na_s[:, None])
        anchor_P = jnp.where(
            anchor_valid,
            jnp.exp(jnp.log(lo)[:, None] + (jnp.log(hi) - jnp.log(lo))[:, None] * a_idx / jnp.maximum(na_s[:, None], 1)),
            L[0],
        )

        # Stage 3: Eccentric grid (approx lookup -> top-12 exact rescore per seed period)
        ecc_valid = (grid_e_arr >= L[2]) & (grid_e_arr <= U[2])

        def eval_seed_group(seed_P, seed_v, n_phase):
            phases = L[1] + (U[1] - L[1]) * jnp.arange(n_phase, dtype=jnp.float64) / float(n_phase)
            ie_idx = jnp.arange(len(_GRID_E), dtype=jnp.int32)
            # Shape: (S, n_seeds, 5, n_phase)
            approx_c2, approx_ok = jax.vmap(
                lambda ws, p_row: jax.vmap(
                    lambda p: jax.vmap(
                        lambda ie: jax.vmap(lambda ph: grid_chi2_approx(ws, p, ph, ie))(phases)
                    )(ie_idx)
                )(p_row)
            )(ws_b, seed_P)

            n_seeds_g = seed_P.shape[1]
            cell_ok_bound = seed_v[:, :, None, None] & ecc_valid[None, None, :, None]
            # Keep failed approx Cholesky cells competitive over out-of-bounds (-inf) so fallback can rescore them
            rank_score = jnp.where(
                cell_ok_bound,
                jnp.where(approx_ok, -approx_c2, -1e30),
                -jnp.inf,
            ).reshape(S, n_seeds_g, len(_GRID_E) * n_phase)

            top_scores, top_flat = jax.lax.top_k(rank_score, _GRID_N_RESCORE)
            top_ie = top_flat // n_phase
            top_ip = top_flat % n_phase
            top_phi = phases[top_ip]
            top_valid = jnp.isfinite(top_scores)

            exact_c2_s, ok_ex = jax.vmap(
                lambda ws, p_row, ph_mat, ie_mat: jax.vmap(
                    lambda p, ph_r, ie_r: jax.vmap(
                        lambda ph, ie: exact_chi2_with_grid_table_schur(ws, p, ph, ie)
                    )(ph_r, ie_r)
                )(p_row, ph_mat, ie_mat)
            )(ws_b, seed_P, top_phi, top_ie)

            def fix_exact_grid(c):
                exact_qr = jax.vmap(
                    lambda ws, p_row, ph_mat, ie_mat: jax.vmap(
                        lambda p, ph_r, ie_r: jax.vmap(
                            lambda ph, ie: exact_chi2_with_grid_table(ws, p, ph, ie)
                        )(ph_r, ie_r)
                    )(p_row, ph_mat, ie_mat)
                )(ws_b, seed_P, top_phi, top_ie)
                return jnp.where(ok_ex | (~top_valid), c, exact_qr)

            exact_c2 = jax.lax.cond(jnp.all(ok_ex | (~top_valid)), lambda c: c, fix_exact_grid, exact_c2_s)
            exact_c2 = jnp.where(top_valid & jnp.isfinite(exact_c2), exact_c2, jnp.inf)

            best_cell = jnp.argmin(exact_c2, axis=2)
            best_c2 = jnp.take_along_axis(exact_c2, best_cell[:, :, None], axis=2)[:, :, 0]
            best_phi = jnp.take_along_axis(top_phi, best_cell[:, :, None], axis=2)[:, :, 0]
            best_ecc = grid_e_arr[jnp.take_along_axis(top_ie, best_cell[:, :, None], axis=2)[:, :, 0]]
            return best_c2, seed_P, best_phi, best_ecc

        c2_d, p_d, ph_d, e_d = eval_seed_group(dense_P, dense_valid, _N_PHASE_PEAK)
        c2_a, p_a, ph_a, e_a = eval_seed_group(anchor_P, anchor_valid, _N_PHASE_ANCHOR)

        all_c2 = jnp.concatenate([c2_d, c2_a], axis=1)
        all_P = jnp.concatenate([p_d, p_a], axis=1)
        all_ph = jnp.concatenate([ph_d, ph_a], axis=1)
        all_e = jnp.concatenate([e_d, e_a], axis=1)

        _, top_ecc_idx = jax.lax.top_k(-all_c2, _LM_N_ECC)
        ecc_starts = jnp.stack([
            jnp.take_along_axis(all_P, top_ecc_idx, axis=1),
            jnp.take_along_axis(all_ph, top_ecc_idx, axis=1),
            jnp.take_along_axis(all_e, top_ecc_idx, axis=1),
        ], axis=2)  # (S, 12, 3)

        circ_starts = jnp.stack([
            peak_P[:, :_LM_N_CIRC],
            jnp.full((S, _LM_N_CIRC), L[1], dtype=jnp.float64),
            jnp.full((S, _LM_N_CIRC), jnp.maximum(L[2], 0.0), dtype=jnp.float64),
        ], axis=2)  # (S, 8, 3)

        starts = jnp.concatenate([circ_starts, ecc_starts], axis=1)  # (S, 20, 3)
        starts_valid = jnp.concatenate([
            peak_valid[:, :_LM_N_CIRC],
            jnp.isfinite(jnp.take_along_axis(all_c2, top_ecc_idx, axis=1)),
        ], axis=1)

        # Stage 4: Batched multi-start Levenberg-Marquardt
        q_starts, f_starts = jax.vmap(
            lambda ws, x_mat, v_row: jax.vmap(
                lambda x0, v: lm_single_start(ws, L, U, x0, v, _LM_MAX_ITER, _LM_ATOL)
            )(x_mat, v_row)
        )(ws_b, starts, starts_valid)
        f_starts = jnp.where(starts_valid & jnp.isfinite(f_starts), f_starts, jnp.inf)

        best_start = jnp.argmin(f_starts, axis=1)
        q_win = jnp.take_along_axis(q_starts, best_start[:, None, None], axis=1)[:, 0, :]
        f_win = jnp.take_along_axis(f_starts, best_start[:, None], axis=1)[:, 0]

        # Stage 5: Tight final Nelder-Mead polish on each star's winner
        q_nm, f_nm = jax.vmap(
            lambda ws, q_init, T_s: nelder_mead_hk(
                ws, L, U, q_init, T_s, _FINAL_STEP_SCALE, _FINAL_NM_MAX_ITER, _FINAL_NM_FTOL, _FINAL_NM_XTOL
            )
        )(ws_b, q_win, T_b)

        use_nm = jnp.isfinite(f_nm) & (f_nm <= f_win)
        q_fin = jnp.where(use_nm[:, None], q_nm, q_win)
        f_fin = jnp.where(use_nm, f_nm, f_win)

        P_fin = jnp.exp(q_fin[:, 0])
        phi_fin = jnp.mod(jnp.arctan2(q_fin[:, 2], q_fin[:, 1]) - L[1], 2.0 * np.pi) + L[1]
        e_fin = jnp.hypot(q_fin[:, 1], q_fin[:, 2])
        return jnp.stack([P_fin, phi_fin, e_fin, f_fin], axis=1)

    run_v2_jit = jax.jit(run_v2_batch_kernel, static_argnums=(7,))
    lm_normal_jit = jax.jit(
        lambda ws, L, U, q: lm_normal_equations(ws, lm_state_eval(ws, L, U, q)[1])
    )

    _OPT_STATE = {
        'jax': jax,
        'jnp': jnp,
        'run_v2_jit': run_v2_jit,
        'lm_normal_jit': lm_normal_jit,
    }
    return _OPT_STATE


def _build_pg_grids_host(T_arr, L0, U0):
    f_min = 1.0 / U0
    f_max = 1.0 / L0
    grids = []
    for T in T_arr:
        df_cap = 1.0 / (5.0 * T)
        pts = []
        f = f_min
        while True:
            pts.append(1.0 / f)
            if f >= f_max:
                break
            f = min(f + min(df_cap, 0.02 * f), f_max)
        grids.append(np.asarray(pts, dtype=np.float64))
    ng_arr = np.array([len(g) for g in grids], dtype=np.int32)
    ng_pad = ((int(np.max(ng_arr)) + 255) // 256) * 256
    P_mat = np.full((len(grids), ng_pad), U0, dtype=np.float64)
    valid_mat = np.zeros((len(grids), ng_pad), dtype=bool)
    for i, g in enumerate(grids):
        P_mat[i, :len(g)] = g
        valid_mat[i, :len(g)] = True
    return P_mat, valid_mat, ng_arr


def _pack_opt_bucket(st, star_items, pad_to):
    jnp = st['jnp']
    s_real = len(star_items)
    ws_list = [item[1] for item in star_items]
    while len(ws_list) < pad_to:
        ws_list.append(ws_list[0])
    ws_b = tuple(
        jnp.asarray(np.stack([w[k] for w in ws_list]))
        for k in (0, 1, 2, 3, 4, 5, 6, 7, 8)
    ) + (jnp.asarray(np.array([w[9] for w in ws_list], dtype=np.float64)),)
    T_arr = np.array([max(w[10], 1.0) for w in ws_list], dtype=np.float64)
    return ws_b, T_arr, s_real


def _lm_normal_equations_gpu(t_ast_yr, psi, plx_factor, ast_obs, ast_err, P, phi_p, ecc,
                             L=(1e-3, 0.0, 0.0), U=(1e9, 2.0 * np.pi, 0.9999)):
    '''Compute analytic Golub-Pereyra `(A, g)` at `(P, phi_p, ecc)` on JAX; exposed for testing.'''
    opt = _load_opt_jax()
    jnp = opt['jnp']
    w = _build_full_workspace(t_ast_yr, psi, plx_factor, ast_obs, ast_err)
    ws = tuple(jnp.asarray(w[k]) for k in range(9)) + (jnp.float64(w[9]),)
    q = jnp.array([np.log(P), ecc * np.cos(phi_p), ecc * np.sin(phi_p)], dtype=jnp.float64)
    A, g = opt['lm_normal_jit'](ws, jnp.asarray(L, dtype=jnp.float64), jnp.asarray(U, dtype=jnp.float64), q)
    return np.asarray(A, dtype=np.float64), np.asarray(g, dtype=np.float64)


def fit_orbital_solution_batch_gpu(stars, L=np.array([10.0, 0.0, 0.0]),
                                   U=np.array([1e4, 2.0 * np.pi, 0.99]),
                                   star_batch_size=16):
    '''
    Fit nonlinear orbital parameters `(P, phi_p, ecc, chi2)` for a list of stars in batched FP64 JAX.

    Stars are grouped by `N_obs` bucket and run through `periodogram_multistart_v2` on GPU.
    Requires full `2*pi` phase bounds (`U[1] - L[1] >= 2*pi - 1e-10`) and `reject_outlier=False`.
    '''
    opt = _load_opt_jax()
    jnp = opt['jnp']
    L_np = np.asarray(L, dtype=np.float64)
    U_np = np.asarray(U, dtype=np.float64)
    assert L_np.shape == (3,) and U_np.shape == (3,)
    assert 0.0 < L_np[0] < U_np[0]
    assert U_np[1] - L_np[1] >= 2.0 * np.pi - 1e-10, 'GPU v2 requires full 2*pi phase bounds.'
    assert 0.0 <= L_np[2] <= U_np[2] < 1.0

    n_stars = len(stars)
    if n_stars == 0:
        return np.empty((0, 4), dtype=np.float64)

    buckets = {}
    for idx, star in enumerate(stars):
        ws = _build_full_workspace(*star)
        buckets.setdefault(len(ws[0]), []).append((idx, ws))

    L_dev = jnp.asarray(L_np)
    U_dev = jnp.asarray(U_np)
    out = np.empty((n_stars, 4), dtype=np.float64)
    bs_max = max(1, int(star_batch_size))

    for items in buckets.values():
        for start in range(0, len(items), bs_max):
            sub = items[start:start + bs_max]
            s_real = len(sub)
            s_pad = _bucket_size(s_real, _STAR_BATCH_BUCKETS) if s_real <= 32 else s_real
            ws_b, T_arr, _ = _pack_opt_bucket(opt, sub, s_pad)
            P_pg_h, valid_pg_h, ng_h = _build_pg_grids_host(T_arr, L_np[0], U_np[0])

            min_T = float(np.min(T_arr))
            lo_min = max(float(L_np[0]), _ANCHOR_MIN_OVER_T * min_T)
            na_max = max(1, int(np.ceil(np.log(float(U_np[0]) / lo_min) / _ANCHOR_DLNP))) + 1 if float(U_np[0]) > lo_min else 1
            na_pad = ((na_max + 15) // 16) * 16

            res_dev = opt['run_v2_jit'](
                ws_b,
                jnp.asarray(T_arr),
                L_dev,
                U_dev,
                jnp.asarray(P_pg_h),
                jnp.asarray(valid_pg_h),
                jnp.asarray(ng_h),
                na_pad,
            )
            res_host = np.asarray(res_dev[:s_real], dtype=np.float64)
            for local_i, (orig_idx, _) in enumerate(sub):
                out[orig_idx] = res_host[local_i]
    return out


def fit_orbital_solution_nonlinear_gpu(t_ast_yr, psi, plx_factor, ast_obs, ast_err,
                                       L=np.array([10.0, 0.0, 0.0]),
                                       U=np.array([1e4, 2.0 * np.pi, 0.99]),
                                       return_chi2=False):
    '''Single-star wrapper around `fit_orbital_solution_batch_gpu()`.'''
    res = fit_orbital_solution_batch_gpu([(t_ast_yr, psi, plx_factor, ast_obs, ast_err)], L=L, U=U)[0]
    return res if return_chi2 else res[:3]
