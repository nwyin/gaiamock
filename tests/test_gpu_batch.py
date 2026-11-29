from pathlib import Path
import numpy as np
import pytest

import gaiamock


def _synth_star(rng, c_funcs, n_obs=75, period=400.0, ecc=0.35, Tp=50.0, a0_mas=1.2, ast_err=0.08):
    t_ast_yr = np.sort(rng.uniform(-2.7, 2.7, n_obs))
    psi = rng.uniform(0.0, 2.0 * np.pi, n_obs)
    plx_factor = 0.85 * np.sin(2.0 * np.pi * t_ast_yr + 0.6 - 0.3 * psi)
    omega, inc, w = 1.1, 0.75, 1.9
    parallax, pmra, pmdec = 2.5, 6.0, -9.0

    EE = gaiamock.solve_kepler_eqn_on_array(M=2.0 * np.pi / period * (t_ast_yr * 365.25 - Tp), ecc=ecc, c_funcs=c_funcs)
    A = a0_mas * (np.cos(w) * np.cos(omega) - np.sin(w) * np.sin(omega) * np.cos(inc))
    B = a0_mas * (np.cos(w) * np.sin(omega) + np.sin(w) * np.cos(omega) * np.cos(inc))
    F = -a0_mas * (np.sin(w) * np.cos(omega) + np.cos(w) * np.sin(omega) * np.cos(inc))
    G = -a0_mas * (np.sin(w) * np.sin(omega) - np.cos(w) * np.cos(omega) * np.cos(inc))
    X, Y = np.cos(EE) - ecc, np.sqrt(1.0 - ecc * ecc) * np.sin(EE)
    x, y = B * X + G * Y, A * X + F * Y
    ast_obs = (
        pmra * t_ast_yr * np.sin(psi)
        + pmdec * t_ast_yr * np.cos(psi)
        + parallax * plx_factor
        + y * np.cos(psi)
        + x * np.sin(psi)
        + ast_err * rng.standard_normal(n_obs)
    )
    return t_ast_yr, psi, plx_factor, ast_obs, np.full(n_obs, ast_err, dtype=np.float64)


def _load_bh3_binned():
    dat_path = Path(__file__).resolve().parents[1] / 'data' / 'epochast.dat'
    rows = []
    with open(dat_path) as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            p = s.split()
            if int(p[7]) == 1:
                continue
            rows.append([float(x) for x in p])
    arr = np.asarray(rows, dtype=np.float64)
    t_raw = (arr[:, 2] - 2457936.875) / 365.25
    obs_raw, err_raw, pf_raw, psi_raw = arr[:, 3], arr[:, 4], arr[:, 5], np.deg2rad(arr[:, 6])
    tids = np.unique(arr[:, 0])
    t_m, psi_m, pf_m, obs_m, err_m = [], [], [], [], []
    for tid in tids:
        m = arr[:, 0] == tid
        w = 1.0 / (err_raw[m] ** 2)
        t_m.append(np.mean(t_raw[m]))
        psi_m.append(np.mean(psi_raw[m]))
        pf_m.append(np.mean(pf_raw[m]))
        obs_m.append(np.sum(obs_raw[m] * w) / np.sum(w))
        err_m.append(np.sqrt(1.0 / np.sum(w)))
    return tuple(np.asarray(x, dtype=np.float64) for x in (t_m, psi_m, pf_m, obs_m, err_m))


def test_batch_and_screen_cpu_parity():
    c_funcs = gaiamock.read_in_C_functions()
    rng = np.random.default_rng(101)
    stars = [_synth_star(rng, c_funcs, n_obs=n, period=250.0 + 40 * i) for i, n in enumerate([35, 68, 92])]
    samples = gaiamock.generate_prior_samples(600, P_range=[20, 3000])

    # Empty & normal batch
    assert gaiamock.get_astrometric_likelihoods_batch([], samples, backend='cpu') == []
    shifts = np.array([0.0, 1.3, 4.7])
    lnL_list = gaiamock.get_astrometric_likelihoods_batch(stars, samples, backend='cpu', phi_shifts=shifts)
    assert len(lnL_list) == 3

    for i, star in enumerate(stars):
        phi_i = (samples[2] + shifts[i]) % (2.0 * np.pi)
        ref = gaiamock.get_astrometric_likelihoods_worker(*star, (samples[0], samples[1], phi_i))
        np.testing.assert_allclose(lnL_list[i], ref, rtol=1e-12)

    scr = gaiamock.screen_astrometric_likelihoods_batch(stars, samples, backend='cpu', phi_shifts=shifts, top_k=5)
    for i, star in enumerate(stars):
        ref = lnL_list[i]
        bi = int(np.argmax(ref))
        assert scr['max_lnL'][i] == pytest.approx(ref[bi], rel=1e-12)
        assert scr['best_P'][i] == pytest.approx(samples[0][bi], rel=1e-12)
        assert scr['best_ecc'][i] == pytest.approx(samples[1][bi], rel=1e-12)
        assert scr['best_phi_p'][i] == pytest.approx((samples[2][bi] + shifts[i]) % (2.0 * np.pi), rel=1e-12)
        chi2_5 = gaiamock.check_ruwe(*star)[0] ** 2 * (len(star[0]) * 8 - 5)  # smoke check finite
        assert np.isfinite(chi2_5) and scr['chi2_5par'][i] > 0.0
        assert scr['delta_chi2'][i] == pytest.approx(2.0 * ref[bi] + scr['chi2_5par'][i], rel=1e-12)
        assert scr['top_k_lnL'].shape == (3, 5)
        np.testing.assert_allclose(scr['top_k_lnL'][i], np.sort(ref)[::-1][:5], rtol=1e-12)


def test_gpu_prior_bank_and_single_star_compat():
    pytest.importorskip('jax')
    c_funcs = gaiamock.read_in_C_functions()
    rng = np.random.default_rng(7)
    star = _synth_star(rng, c_funcs, n_obs=72, period=300.0, a0_mas=1.5)

    empty_bank = gaiamock.PriorBank.generate(0)
    assert len(gaiamock.get_astrometric_likelihoods(*star, empty_bank, backend='gpu')) == 0

    bank = gaiamock.PriorBank.generate(1500, P_range=(20.0, 5000.0), seed=12)
    lnL_gpu = gaiamock.get_astrometric_likelihoods(*star, bank, backend='gpu', chunk_size=1024)
    lnL_cpu = gaiamock.get_astrometric_likelihoods_worker(*star, (bank.P_host, bank.ecc_host, bank.phi_host))
    np.testing.assert_allclose(lnL_gpu, lnL_cpu, rtol=1e-10)


def test_gpu_batch_heterogeneous_buckets_and_bh3():
    pytest.importorskip('jax')
    c_funcs = gaiamock.read_in_C_functions()
    rng = np.random.default_rng(2026)

    # Heterogeneous N_obs spanning buckets 32, 64, 96, 160, 384 plus real Gaia BH3
    bh3 = _load_bh3_binned()
    stars = [
        _synth_star(rng, c_funcs, n_obs=22, period=180.0, a0_mas=1.0),
        bh3,
        _synth_star(rng, c_funcs, n_obs=65, period=520.0, ecc=0.7, a0_mas=0.8),
        _synth_star(rng, c_funcs, n_obs=140, period=900.0, ecc=0.2, a0_mas=2.5),
        _synth_star(rng, c_funcs, n_obs=310, period=410.0, ecc=0.5, a0_mas=0.4),
    ]

    P, ecc, phi_p = gaiamock.generate_prior_samples(1200, P_range=[20, 10000])
    # Inject edge cases: circular, high eccentricity, extreme long period (triggers Schur fallback)
    P[:4] = [4178.0, 200.0, 150.0, 1.0e6]
    ecc[:4] = [0.727, 0.0, 0.99, 0.5]
    phi_p[:4] = [0.3665, 1.0, 2.5, 4.0]
    bank = gaiamock.PriorBank.from_samples((P, ecc, phi_p))

    shifts = np.array([0.0, 0.0, 0.9, 2.7, 5.1])
    lnL_batch = gaiamock.get_astrometric_likelihoods_batch(
        stars, bank, backend='gpu', star_batch_size=2, chunk_size=1024, phi_shifts=shifts
    )
    assert len(lnL_batch) == len(stars)

    for i, star in enumerate(stars):
        phi_i = (P * 0.0 + phi_p + shifts[i]) % (2.0 * np.pi)
        lnL_cpu = gaiamock.get_astrometric_likelihoods_worker(*star, (P, ecc, phi_i))
        np.testing.assert_allclose(lnL_batch[i], lnL_cpu, rtol=1e-10)


def test_gpu_screen_streaming_matches_full_reduction_and_fallback():
    pytest.importorskip('jax')
    c_funcs = gaiamock.read_in_C_functions()
    rng = np.random.default_rng(99)
    stars = [
        _synth_star(rng, c_funcs, n_obs=55, period=310.0, ecc=0.4, a0_mas=1.8),
        _synth_star(rng, c_funcs, n_obs=62, period=450.0, ecc=0.1, a0_mas=0.05),
        _synth_star(rng, c_funcs, n_obs=88, period=700.0, ecc=0.85, a0_mas=2.2),
    ]

    P, ecc, phi_p = gaiamock.generate_prior_samples(2500, P_range=[30, 8000])
    # Force fallback rows inside both chunk 0 and chunk 1
    P[5] = 1.0e6
    P[1500] = 2.0e6
    bank = gaiamock.PriorBank.from_samples((P, ecc, phi_p))

    scr_gpu = gaiamock.screen_astrometric_likelihoods_batch(
        stars, bank, backend='gpu', star_batch_size=4, chunk_size=1024, randomize_phase=True, seed=42, top_k=8
    )
    scr_cpu = gaiamock.screen_astrometric_likelihoods_batch(
        stars, bank, backend='cpu', randomize_phase=True, seed=42, top_k=8
    )

    assert np.all(scr_gpu['n_fallback'] >= 2)
    for key in ('max_lnL', 'best_P', 'best_ecc', 'best_phi_p', 'chi2_5par', 'delta_chi2', 'log_evidence', 'ess'):
        np.testing.assert_allclose(scr_gpu[key], scr_cpu[key], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(scr_gpu['top_k_lnL'], scr_cpu['top_k_lnL'], rtol=1e-10)
    np.testing.assert_allclose(scr_gpu['top_k_P'], scr_cpu['top_k_P'], rtol=1e-10)
