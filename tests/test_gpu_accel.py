import ctypes

import numpy as np
import pytest

import gaiamock


def _check_jax():
    pytest.importorskip('jax')


def _synthetic_epoch_astrometry(rng, c_funcs, period=300.0, ecc=0.3, Tp=50.0, a0_mas=3.0, ast_err=0.05):
    t_ast_yr = np.repeat(np.linspace(-1.4, 1.4, 25), 3) + np.tile([0, 0.25, 0.5], 25) / 365.25
    psi = np.repeat(rng.uniform(0, 2 * np.pi, 25), 3)
    plx_factor = np.repeat(rng.uniform(-1, 1, 25), 3)
    omega, inc, w = 1.0, 0.8, 2.0
    parallax, pmra, pmdec = 5.0, 10.0, -20.0
    EE = gaiamock.solve_kepler_eqn_on_array(M=2 * np.pi / period * (t_ast_yr * 365.25 - Tp), ecc=ecc, c_funcs=c_funcs)
    A = a0_mas * (np.cos(w) * np.cos(omega) - np.sin(w) * np.sin(omega) * np.cos(inc))
    B = a0_mas * (np.cos(w) * np.sin(omega) + np.sin(w) * np.cos(omega) * np.cos(inc))
    F = -a0_mas * (np.sin(w) * np.cos(omega) + np.cos(w) * np.sin(omega) * np.cos(inc))
    G = -a0_mas * (np.sin(w) * np.sin(omega) - np.cos(w) * np.cos(omega) * np.cos(inc))
    X, Y = np.cos(EE) - ecc, np.sqrt(1 - ecc**2) * np.sin(EE)
    x, y = B * X + G * Y, A * X + F * Y
    ast_obs = (
        pmra * t_ast_yr * np.sin(psi) + pmdec * t_ast_yr * np.cos(psi) + parallax * plx_factor
        + y * np.cos(psi) + x * np.sin(psi) + ast_err * rng.standard_normal(len(psi))
    )
    return t_ast_yr, psi, plx_factor, ast_obs, ast_err * np.ones_like(ast_obs)


def _c_lm_normal_equations(c_funcs, data, P, phi_p, ecc):
    arrs = [np.ascontiguousarray(a, dtype=np.double) for a in data]
    analytic = np.zeros(12)
    numeric = np.zeros(12)
    c_funcs.get_astfit_lm_normal_equations.restype = ctypes.c_int
    ok = c_funcs.get_astfit_lm_normal_equations(
        ctypes.c_int(len(arrs[0])), *[ctypes.c_void_p(a.ctypes.data) for a in arrs],
        ctypes.c_double(P), ctypes.c_double(phi_p), ctypes.c_double(ecc),
        ctypes.c_void_p(analytic.ctypes.data), ctypes.c_void_p(numeric.ctypes.data),
    )
    return ok, analytic[:9].reshape(3, 3), analytic[9:]


def test_prior_bank_phi_shift_and_multi_star_batch_parity():
    '''Feature 1: PriorBank + phi_shift + multi-star N_obs bucket batching match C/GSL to rtol<=1e-9.'''
    _check_jax()
    from gaiamock.gpu import PriorBank, get_astrometric_likelihoods_batch_gpu

    c_funcs = gaiamock.read_in_C_functions()
    stars = [
        _synthetic_epoch_astrometry(np.random.default_rng(10), c_funcs, period=300.0, ecc=0.3, a0_mas=0.8),
        tuple(a[:33].copy() for a in _synthetic_epoch_astrometry(np.random.default_rng(11), c_funcs, period=120.0, ecc=0.6, a0_mas=1.0)),
        tuple(a[:64].copy() for a in _synthetic_epoch_astrometry(np.random.default_rng(12), c_funcs, period=800.0, ecc=0.2, a0_mas=0.5)),
        _synthetic_epoch_astrometry(np.random.default_rng(13), c_funcs, period=45.0, ecc=0.85, a0_mas=1.2),
    ]
    bank = PriorBank.generate(2048, block_size=1, seed=7)
    shifts = np.array([0.0, 1.23, 3.71, 5.42], dtype=np.float64)

    lnL_gpu = get_astrometric_likelihoods_batch_gpu(stars, bank, phi_shifts=shifts, star_batch_size=2, chunk_size=1024)
    for i, star in enumerate(stars):
        phi_s = (bank.phi_host + shifts[i]) % (2.0 * np.pi)
        lnL_cpu = gaiamock.get_astrometric_likelihoods_worker(*star, (bank.P_host, bank.ecc_host, phi_s))
        np.testing.assert_allclose(lnL_gpu[i], lnL_cpu, rtol=1e-9)


def test_on_gpu_rejection_sampling_stats_and_c_fallback():
    '''Feature 1: On-GPU logsumexp evidence, ESS, top-K, rejection sampling, and exact C fallback at ultra-high SNR.'''
    _check_jax()
    from gaiamock.gpu import PriorBank, rejection_sample_batch_gpu

    c_funcs = gaiamock.read_in_C_functions()
    # Second star has ultra-high SNR (a0=500, err=0.001) so peak draw triggers chi2 < 1e-6 * rr0 -> C fallback
    star_low = _synthetic_epoch_astrometry(np.random.default_rng(21), c_funcs, period=300.0, ecc=0.3, a0_mas=0.2, ast_err=0.05)
    star_hi = _synthetic_epoch_astrometry(np.random.default_rng(22), c_funcs, period=300.0, ecc=0.3, Tp=50.0, a0_mas=500.0, ast_err=0.001)

    rng = np.random.default_rng(99)
    P = 1.0 / rng.uniform(1.0 / 10000.0, 1.0 / 10.0, 2000)
    ecc = rng.uniform(0.0, 1.0, 2000)
    phi_p = rng.uniform(0.0, 2.0 * np.pi, 2000)
    # Plant exact truth at index 0 to force C fallback on star_hi
    P[0], ecc[0], phi_p[0] = 300.0, 0.3, 2.0 * np.pi * 50.0 / 300.0
    bank = PriorBank.from_samples((P, ecc, phi_p), block_size=1)

    res = rejection_sample_batch_gpu(
        [star_low, star_hi], bank, seed=42, randomize_phase=False, top_k=16, max_posterior_draws=512
    )
    for star, out in zip([star_low, star_hi], res):
        lnL_cpu = gaiamock.get_astrometric_likelihoods_worker(*star, (P, ecc, phi_p))
        max_c = float(np.max(lnL_cpu))
        w_c = np.exp(lnL_cpu - max_c)
        log_ev_c = max_c + np.log(np.mean(w_c))
        ess_c = (np.sum(w_c) ** 2) / np.sum(w_c ** 2)

        assert np.isfinite(out['max_lnL'])
        assert out['max_lnL'] == pytest.approx(max_c, rel=1e-9, abs=1e-9)
        assert out['log_evidence'] == pytest.approx(log_ev_c, rel=1e-9, abs=1e-9)
        assert out['ess'] == pytest.approx(ess_c, rel=1e-8)
        assert out['n_accepted'] >= 1
        assert len(out['P']) == min(out['n_accepted'], 512)
        np.testing.assert_allclose(out['top_k']['lnL'], np.sort(lnL_cpu)[::-1][:16], rtol=1e-9)


@pytest.mark.parametrize('block_size', [64, 128])
def test_blocked_kepler_fp64_parity_and_unbiased_evidence(block_size):
    '''Feature 2: Block-shared eccentricity spline table matches C/GSL to rtol<=1e-9 and gives unbiased evidence.'''
    _check_jax()
    from gaiamock.gpu import PriorBank, rejection_sample_gpu

    c_funcs = gaiamock.read_in_C_functions()
    star = _synthetic_epoch_astrometry(np.random.default_rng(33), c_funcs, period=250.0, ecc=0.45, a0_mas=0.35)

    # Plant edge eccentricities including 0.0 and 0.99 in block-constant form
    n_samps = block_size * 12
    bank_blk = PriorBank.generate(n_samps, block_size=block_size, seed=123)
    P_mod = bank_blk.P_host.copy()
    e_mod = bank_blk.ecc_host.copy()
    ph_mod = bank_blk.phi_host.copy()
    e_mod[:block_size] = 0.0
    e_mod[block_size:2 * block_size] = 0.99
    bank_blk = PriorBank.from_samples((P_mod, e_mod, ph_mod), block_size=block_size)

    lnL_blk = gaiamock.get_astrometric_likelihoods(*star, bank_blk, backend='gpu', chunk_size=512)
    lnL_cpu = gaiamock.get_astrometric_likelihoods_worker(*star, (P_mod, e_mod, ph_mod))
    np.testing.assert_allclose(lnL_blk, lnL_cpu, rtol=1e-9)

    # Compare evidence between flat and blocked prior banks on low-SNR orbit (high ESS)
    low_snr = _synthetic_epoch_astrometry(np.random.default_rng(34), c_funcs, period=250.0, ecc=0.45, a0_mas=0.06, ast_err=0.05)
    bank_flat = PriorBank.generate(50000, block_size=1, seed=555)
    bank_shared = PriorBank.generate(50000, block_size=block_size, seed=556)
    r_flat = rejection_sample_gpu(*low_snr, bank_flat, randomize_phase=False, seed=1)
    r_shared = rejection_sample_gpu(*low_snr, bank_shared, randomize_phase=False, seed=1)
    assert r_flat['ess'] > 50 and r_shared['ess'] > 50
    assert abs(r_flat['log_evidence'] - r_shared['log_evidence']) < 0.25


def test_lm_analytic_normal_equations_gpu_matches_c_and_fd_at_e0():
    '''Feature 3: Analytic Golub-Pereyra (A, g) matches C for e>1e-8 and central FD down to e=0.0.'''
    _check_jax()
    from gaiamock.gpu_opt import _lm_normal_equations_gpu

    c_funcs = gaiamock.read_in_C_functions()
    data = _synthetic_epoch_astrometry(np.random.default_rng(77), c_funcs, period=300.0, ecc=0.6, a0_mas=1.5)
    tspan = max((np.max(data[0]) - np.min(data[0])) * 365.25, 1.0)

    # 1. Exact parity against C analytic normal equations for e > 1e-8
    for P, phi_p, ecc in [(300.0, 1.05, 0.6), (45.0, 2.7, 0.02), (850.0, 5.1, 0.95), (200.0, 0.3, 1e-4)]:
        ok, A_c, g_c = _c_lm_normal_equations(c_funcs, data, P, phi_p, ecc)
        assert ok
        A_g, g_g = _lm_normal_equations_gpu(*data, P, phi_p, ecc)
        rtol = 1e-10 if ecc >= 0.01 else 1e-5
        np.testing.assert_allclose(A_g, A_c, rtol=rtol, atol=1e-10)
        np.testing.assert_allclose(g_g, g_c, rtol=rtol, atol=1e-10)

    # 2. Smooth e -> 0 limit (e=0.0 and e=1e-9) vs central finite differences
    for P, phi_p, ecc in [(300.0, 0.0, 0.0), (140.0, 1.3, 1e-9), (80.0, 4.2, 1e-9)]:
        A_g, g_g = _lm_normal_equations_gpu(*data, P, phi_p, ecc)
        q0 = np.array([np.log(P), ecc * np.cos(phi_p), ecc * np.sin(phi_p)])
        J_num = np.empty((len(data[0]), 3), dtype=np.float64)
        for c in range(3):
            h = 1e-6 * min(1.0, P / tspan) if c == 0 else 1e-6
            qp, qm = q0.copy(), q0.copy()
            qp[c] += h
            qm[c] -= h
            # Use C get_astrometric_residuals_12par? Easier: finite diff on C fast workspace chi2 isn't vector r,
            # so use C's get_astfit_lm_normal_equations? C returns ok=0 at e<=1e-8, so compute whitened residual via numpy/GSL:
            _, mu_p = gaiamock.get_astrometric_chi2(*data, np.exp(qp[0]), np.arctan2(qp[2], qp[1]), np.hypot(qp[1], qp[2]), c_funcs)
            _, mu_m = gaiamock.get_astrometric_chi2(*data, np.exp(qm[0]), np.arctan2(qm[2], qm[1]), np.hypot(qm[1], qm[2]), c_funcs)
            tp = np.array([mu_p[0], mu_p[2], mu_p[4], mu_p[1], mu_p[3], np.exp(qp[0]), np.hypot(qp[1], qp[2]), np.arctan2(qp[2], qp[1]), mu_p[7], mu_p[5], mu_p[8], mu_p[6]])
            tm = np.array([mu_m[0], mu_m[2], mu_m[4], mu_m[1], mu_m[3], np.exp(qm[0]), np.hypot(qm[1], qm[2]), np.arctan2(qm[2], qm[1]), mu_m[7], mu_m[5], mu_m[8], mu_m[6]])
            rp = gaiamock.get_astrometric_residuals_12par(*data, tp, c_funcs)
            rm = gaiamock.get_astrometric_residuals_12par(*data, tm, c_funcs)
            J_num[:, c] = (rp - rm) / (2.0 * h)
        _, mu0 = gaiamock.get_astrometric_chi2(*data, P, phi_p, ecc, c_funcs)
        t0 = np.array([mu0[0], mu0[2], mu0[4], mu0[1], mu0[3], P, ecc, phi_p, mu0[7], mu0[5], mu0[8], mu0[6]])
        r0 = gaiamock.get_astrometric_residuals_12par(*data, t0, c_funcs)
        A_num = J_num.T @ J_num
        g_num = J_num.T @ r0
        scale = np.sqrt(np.outer(np.diag(A_num), np.diag(A_num)))
        np.testing.assert_allclose(A_g / scale, A_num / scale, atol=2e-4)
        chi2_0 = float(np.dot(r0, r0))
        assert np.all(np.abs(g_g - g_num) < 2e-4 * np.sqrt(np.diag(A_num) * chi2_0))


def test_batch_gpu_v2_optimizer_matches_c_v2():
    '''Feature 3: Batched GPU periodogram_multistart_v2 recovers identical orbits & chi2 as C v2.'''
    _check_jax()
    from gaiamock.gpu_opt import fit_orbital_solution_batch_gpu

    c_funcs = gaiamock.read_in_C_functions()
    cases = [
        (23.0, 0.1, 1.5, 75),
        (300.0, 0.6, 1.0, 75),
        (850.0, 0.9, 2.0, 75),
        (2500.0, 0.4, 3.0, 64),
        (60.0, 0.95, 0.5, 64),
        (140.0, 0.0, 0.8, 75),
        (1200.0, 0.75, 0.4, 48),
    ]
    stars = [
        tuple(a[:n_obs].copy() for a in _synthetic_epoch_astrometry(
            np.random.default_rng(500 + k), c_funcs, period=P, ecc=e, a0_mas=a0
        ))
        for k, (P, e, a0, n_obs) in enumerate(cases)
    ]

    gpu_res = fit_orbital_solution_batch_gpu(stars, star_batch_size=4)
    for star, res_g in zip(stars, gpu_res):
        res_c = gaiamock.fit_orbital_solution_nonlinear(*star, c_funcs, optimizer='periodogram_multistart_v2')
        chi2_c = gaiamock.get_astrometric_chi2(*star, *res_c, c_funcs)[0]
        chi2_g = gaiamock.get_astrometric_chi2(*star, *res_g[:3], c_funcs)[0]
        assert res_g[3] == pytest.approx(chi2_g, rel=1e-9)
        assert chi2_g < chi2_c + 1e-3
        assert abs(np.log(res_g[0] / res_c[0])) < 1e-3
        assert abs(res_g[2] - res_c[2]) < 1e-2

    # Check public fit_orbital_solution_nonlinear(..., backend='gpu') wiring
    single_gpu = gaiamock.fit_orbital_solution_nonlinear(*stars[1], None, backend='gpu')
    np.testing.assert_allclose(single_gpu, gpu_res[1, :3], rtol=1e-6)
