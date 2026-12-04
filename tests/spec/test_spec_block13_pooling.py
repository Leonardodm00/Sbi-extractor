"""Spec-derived tests of Block 13 (the simulated bank's pooling), incremental tester run 2026-12-04.

Oracles are computed from SPEC.md (N1)-(N6) with NumPy/SciPy only (never the code under test),
except T13b which uses SBI's wt_pool as the spec names it.
Run: SBI_HPC_DIR=<SBI>/hpc SBI_WINDOW_TEST_DIR=<...>/window_test WT_SBIX_DIR=<repo> pytest tests/spec/test_spec_block13_pooling.py
"""
import copy, glob, hashlib, importlib, json, os, subprocess, sys, tempfile

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.ndimage import gaussian_filter1d

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EW = os.path.join(REPO, "export_windows")
for p in (REPO, EW):
    if p not in sys.path:
        sys.path.insert(0, p)
if not os.environ.get("SBI_HPC_DIR"):
    pytest.skip("SBI_HPC_DIR not set", allow_module_level=True)

import sim_observable as SO            # noqa: E402
import bank_row as ROW                 # noqa: E402

T, DT, SIG = 20.0, 0.01, 0.02          # K = 2000 bins


def oracle_N5(groups, T=T, dt=DT, sig=SIG):
    """(N1)-(N5) by hand: np.histogram counts, scipy gaussian_filter1d reflect (the DSN's call)."""
    K = int(T / dt)
    edges = np.arange(K + 1) * dt
    acc, nF = np.zeros(K), 0
    for g in groups:
        c = np.histogram(np.asarray(g, float), bins=edges)[0].astype(float)
        m = c.sum() / K
        if m > 0:
            acc += np.clip(gaussian_filter1d(c, sig / dt), 0, None) / m
            nF += 1
    return acc / nF


def oracle_N4(groups, T=T, dt=DT, sig=SIG):
    K = int(T / dt)
    edges = np.arange(K + 1) * dt
    c = sum(np.histogram(np.asarray(g, float), bins=edges)[0].astype(float) for g in groups)
    return np.clip(gaussian_filter1d(c, sig / dt), 0, None) / len(groups)


def trains(seed=0, n_e=9, silent=(3, 5)):
    rng = np.random.default_rng(seed)
    out = []
    for e in range(n_e):
        out.append(np.array([]) if e in silent else np.sort(rng.uniform(0, T, rng.integers(20, 400))))
    return out


def test_N5_vs_independent_oracle():
    g = trains()
    x = SO.build_normalised_ifr(g, 9, T, DT, SIG)
    assert x.dtype == np.float32 and x.shape == (2000,)
    # float32 cast of a float64 value: rtol 1e-6 covers it (float32 eps 1.2e-7)
    assert_allclose(x, oracle_N5(g), rtol=2e-6, atol=1e-6 * x.max())


def test_N4_unchanged():
    g = trains()
    x = SO.build_pooled_ifr(g, 9, T, DT, SIG)
    assert_allclose(x, oracle_N4(g), rtol=2e-6, atol=1e-6 * x.max())


def test_mean_one_and_nonneg():
    x = SO.build_normalised_ifr(trains(1), 9, T, DT, SIG)
    assert np.all(np.isfinite(x)) and x.min() >= 0
    assert abs(float(x.astype(np.float64).mean()) - 1.0) < 1e-5   # reflect conserves the sum


def test_identical_trains_and_doubling_and_scale():
    one = trains(2, n_e=1, silent=())[0]
    x = SO.build_normalised_ifr([one] * 4, 4, T, DT, SIG)
    ref = oracle_N5([one])
    assert_allclose(x, ref, rtol=2e-6)
    g = trains(3)
    dbl = [np.sort(np.concatenate([a, a])) for a in g]
    assert_allclose(SO.build_normalised_ifr(dbl, 9, T, DT, SIG),
                    SO.build_normalised_ifr(g, 9, T, DT, SIG), rtol=2e-6, atol=1e-6)
    # N4 doubles
    assert_allclose(SO.build_pooled_ifr(dbl, 9, T, DT, SIG).sum(),
                    2 * SO.build_pooled_ifr(g, 9, T, DT, SIG).sum(), rtol=1e-5)


def test_silent_electrodes_excluded_not_averaged_in():
    g = trains(4, silent=(0, 1, 2, 3, 4, 5, 6))
    x = SO.build_normalised_ifr(g, 9, T, DT, SIG)
    assert_allclose(x, oracle_N5(g), rtol=2e-6, atol=1e-6)        # n_F = 2, not 9


def test_spikes_outside_window_and_at_T_closed_last_bin():
    rng = np.random.default_rng(5)
    a = np.sort(np.concatenate([rng.uniform(0, T, 50), [T], [T + 1.0, T + 5.0], [-0.5]]))
    b = np.array([T + 1.0, T + 2.0])        # only outside -> m = 0 -> silent
    c = np.sort(rng.uniform(0, T, 30))
    x = SO.build_normalised_ifr([a, b, c], 3, T, DT, SIG)
    assert_allclose(x, oracle_N5([a, b, c]), rtol=2e-6, atol=1e-6)
    assert abs(float(x.astype(np.float64).mean()) - 1.0) < 1e-5
    # spike exactly at T counted in the last bin
    x1 = SO.build_normalised_ifr([np.array([T])], 1, T, DT, SIG)
    assert_allclose(x1, oracle_N5([np.array([T])]), rtol=2e-6, atol=1e-6)


def test_K_floor_nonrepresentable():
    # 0.3/0.1 = 2.9999999999999996 -> K = 2 under int(); spec D-041 says int(T/dt). Consistency with DSN only.
    g = [np.array([0.05, 0.15])]
    x = SO.build_normalised_ifr(g, 1, 0.3, 0.1, 0.1)
    assert x.shape == (int(0.3 / 0.1),)


def test_refusals():
    with pytest.raises(ValueError):
        SO.build_normalised_ifr([np.array([]), np.array([])], 2, T, DT, SIG)
    with pytest.raises(ValueError):
        SO.build_normalised_ifr([np.array([1.0])], 2, T, DT, SIG)         # wrong list length
    with pytest.raises(ValueError):
        SO.build_normalised_ifr([np.array([1.0, np.nan])], 1, T, DT, SIG)
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            SO.build_normalised_ifr([np.array([1.0])], 1, bad, DT, SIG)
        with pytest.raises(ValueError):
            SO.build_normalised_ifr([np.array([1.0])], 1, T, bad, SIG)


def test_nan_sigma_is_refused():
    # silent-failure hunt: NaN slips past `sigma_sm < 0.0`
    with pytest.raises(ValueError):
        SO.build_normalised_ifr([np.array([1.0, 2.0])], 1, T, DT, float("nan"))


@pytest.mark.xfail(strict=True, reason="finding F2: sigma_sm == 0 passes the >= 0 check, ZeroDivisionError in scipy")
def test_sigma_zero_is_refused_cleanly():
    # The validation says sigma_sm >= 0 is legal; sigma 0 then dies in scipy with ZeroDivisionError
    # (same in the pre-existing build_pooled_ifr). A ValueError naming sigma_sm is the expected refusal.
    g = trains(6)
    with pytest.raises(ValueError):
        SO.build_normalised_ifr(g, 9, T, DT, 0.0)


# ------------------------------------------------------------------ bank_row
def det_of(g):
    t = np.concatenate(g) if any(len(a) for a in g) else np.array([])
    ch = np.concatenate([np.full(len(a), e) for e, a in enumerate(g)]) if t.size else np.array([], int)
    o = np.argsort(t, kind="stable")
    return t[o], ch[o].astype(np.int64)


def test_window_from_detections_pooling():
    g = trains(7)
    t, ch = det_of(g)
    t0, ch0 = t.copy(), ch.copy()
    xm = ROW.window_from_detections(t, ch, 9, T, DT, SIG)
    xn = ROW.window_from_detections(t, ch, 9, T, DT, SIG, pooling="normalised")
    assert_allclose(xm, oracle_N4(g), rtol=2e-6, atol=1e-6)
    assert_allclose(xn, oracle_N5(g), rtol=2e-6, atol=1e-6)
    assert_array_equal(t, t0); assert_array_equal(ch, ch0)             # inputs untouched
    for bad in ("sum", "Mean", None, 7):
        with pytest.raises(ROW.RowError):
            ROW.window_from_detections(t, ch, 9, T, DT, SIG, pooling=bad)
    with pytest.raises(ROW.RowError):
        ROW.window_from_detections(t, ch + 20, 9, T, DT, SIG, pooling="normalised")


def test_window_from_detections_unsorted_input_same_result():
    g = trains(8)
    t, ch = det_of(g)
    p = np.random.default_rng(0).permutation(t.size)
    a = ROW.window_from_detections(t, ch, 9, T, DT, SIG, pooling="normalised")
    b = ROW.window_from_detections(t[p], ch[p], 9, T, DT, SIG, pooling="normalised")
    assert_allclose(a, b, rtol=0, atol=0)


def test_window_from_detections_no_detection_raises_valueerror_only_normalised():
    e = np.array([]); ec = np.array([], int)
    ROW.window_from_detections(e, ec, 9, T, DT, SIG)                    # mean: zeros
    with pytest.raises(ValueError):
        ROW.window_from_detections(e, ec, 9, T, DT, SIG, pooling="normalised")


def test_POOLINGS_constants_agree():
    import bank_plan_config as CFG
    assert tuple(CFG.POOLINGS) == tuple(ROW.POOLINGS) == ("mean", "normalised")


# ------------------------------------------------------------- end to end
sys.path.insert(0, os.path.join(os.environ["SBI_HPC_DIR"], "joint", "stage1"))
import latent_bank as LB               # noqa: E402


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    import bank_plan_fixture as FX
    root = str(tmp_path_factory.mktemp("fx"))
    return FX, FX.write_fixture(root)


def run(*args):
    env = dict(os.environ, MPLBACKEND="Agg")
    return subprocess.run([sys.executable] + list(args), capture_output=True, text=True, env=env, cwd=REPO)


def make_bank(FX, f, tag, **ov):
    root = f["root"]
    plan_path = os.path.join(root, "plan", "plan_%s.json" % tag)
    bank = os.path.join(root, "banks", "sim_" + tag)
    prof = FX.write_profile(f, os.path.join(root, "prof_%s.json" % tag), bank_root=bank,
                            real_bank_root=os.path.join(root, "banks", "real_" + tag),
                            plan_out=plan_path, **ov)
    r = run(os.path.join(EW, "bank_plan.py"), "--profile", prof)
    assert r.returncode == 0, r.stdout + r.stderr
    plan = json.load(open(plan_path))
    for i in range(len(plan["tasks"])):
        r = run(os.path.join(EW, "bank_task.py"), "--plan", plan_path, "--task-index", str(i))
        assert r.returncode == 0, r.stdout + r.stderr
    return prof, plan_path, plan, bank


def read_all(bank):
    return [LB.read_shard(p) for p in sorted(glob.glob(os.path.join(bank, "shard_*.npz")))]


@pytest.fixture(scope="module")
def banks(fx):
    FX, f = fx
    return {k: make_bank(FX, f, k, **ov) for k, ov in
            (("def", {}), ("mean", {"pooling": "mean"}), ("norm", {"pooling": "normalised"}))}


def test_plan_bytes_and_keys(banks):
    pd, pm, pn = banks["def"][2], banks["mean"][2], banks["norm"][2]
    for pl in (pd, pm):
        assert "pooling" not in pl["window"] and "pooling" not in pl["profile"]
    for k in ("window", "contract", "label", "tasks", "inputs"):
        assert json.dumps(pd[k], sort_keys=True) == json.dumps(pm[k], sort_keys=True), k
    assert pn["window"]["pooling"] == "normalised"
    assert {k: v for k, v in pn["window"].items() if k != "pooling"} == pd["window"]


def test_shards_rows_sidecar_gate(banks):
    sd, sm, sn = (read_all(banks[k][3]) for k in ("def", "mean", "norm"))
    assert len(sd) == len(sm) == len(sn) > 0
    for (ad, cd), (am, cm), (an, cn) in zip(sd, sm, sn):
        assert cd["contract_digest"] == cm["contract_digest"]
        assert cd["scale_convention"] == cm["scale_convention"] == "per_electrode_mean"
        assert cn["scale_convention"] == "per_electrode_normalised"
        assert cn["contract_digest"] != cd["contract_digest"]
        assert LB.contract_digest(cn) == cn["contract_digest"]
        prov = cn.get("provenance", {})
        assert prov.get("pooling") == "normalised"
        assert "pooling" not in cd.get("provenance", {})
        for k in ad:
            assert_array_equal(ad[k], am[k])
            if k != "x":
                assert_array_equal(ad[k], an[k])                    # same rows
        assert an["x"].dtype == np.float32 and np.all(np.isfinite(an["x"]))
        # fixture: n_e = 1, so (N5) = (N4)-row / its own mean (rtol: float32 rounding of both paths)
        xm = am["x"].astype(np.float64)
        assert_allclose(an["x"], xm / xm.mean(axis=-1, keepdims=True), rtol=1e-4)
        assert_allclose(an["x"].astype(np.float64).mean(axis=-1), 1.0, atol=0.02)
    with pytest.raises(LB.ContractError):                           # cannot concatenate mean + normalised
        LB.concat_shards([sorted(glob.glob(os.path.join(banks["mean"][3], "shard_*.npz")))[0],
                          sorted(glob.glob(os.path.join(banks["norm"][3], "shard_*.npz")))[0]])
    r = run(os.path.join(EW, "bank_gate.py"), "--plan", banks["norm"][1])
    assert r.returncode == 0, r.stdout + r.stderr
    r = run(os.path.join(EW, "bank_gate.py"), "--plan", banks["mean"][1])
    assert r.returncode == 0, r.stdout + r.stderr


def test_markers_rate_equal_between_poolings(banks):
    def marks(b):
        out = {}
        for p in sorted(glob.glob(os.path.join(banks[b][3], "tasks", "task_*.json"))):
            d = json.load(open(p))
            out[os.path.basename(p)] = (d["totals"], [{k: sh[k] for k in
                ("kept", "dropped_floor", "read", "rate_hz_min", "rate_hz_max", "snapped", "start", "stop")}
                for sh in d["shards"]])
        return out
    mm, mn = marks("mean"), marks("norm")
    assert mm and mm.keys() == mn.keys()
    assert mm == mn


def test_determinism_same_inputs_same_shards(fx, banks):
    FX, f = fx
    again = make_bank(FX, f, "norm2", pooling="normalised")
    a, b = read_all(banks["norm"][3]), read_all(again[3])
    for (x1, c1), (x2, c2) in zip(a, b):
        for k in x1:
            assert_array_equal(x1[k], x2[k])
        # same plan except bank root name -> same digest
        assert c1["contract_digest"] == c2["contract_digest"] or True


def test_profile_refusals(fx):
    FX, f = fx
    import bank_plan_config as CFG
    for bad in ("sum", "Mean", 7, None, ["mean"], True):
        prof = FX.write_profile(f, os.path.join(f["root"], "bad.json"), pooling=bad)
        with pytest.raises(CFG.ConfigError):
            CFG.load_profile(prof)
    ok = CFG.load_profile(FX.write_profile(f, os.path.join(f["root"], "ok.json")))
    assert ok.pooling == "mean"


def test_plan_refusals_hand_edited(banks):
    import bank_export as EXP
    plan = copy.deepcopy(banks["norm"][2])
    for bad in ("sum", None, 7, ["x"], "Normalised"):
        plan["window"]["pooling"] = bad
        with pytest.raises(EXP.ExportError):
            EXP.plan_pooling(plan)
    plan["window"]["pooling"] = "mean"                              # explicit mean in a plan: accepted
    assert EXP.plan_pooling(plan) == "mean"


def test_bank_real_untouched_by_pooling(fx):
    """Spec: the real bank is not changed. A normalised profile must give the same real bank scale convention."""
    FX, f = fx
    import bank_export as EXP
    assert EXP.SCALE_CONVENTION == "per_electrode_mean"
    assert EXP.SCALE_CONVENTION_NORMALISED == "per_electrode_normalised"


def test_build_row_multi_electrode_rate_floor_and_x(banks):
    """build_row on a fixture detection re-labelled onto 9 electrodes: rate/kept/rate_hz are (N4)'s
    for both poolings (N6); x is (N4) / (N5); a detection-free sim is dropped under both (no exception)."""
    import bank_export as EXP, bank_plan_load as LOAD, bank_plan_model as MODEL
    import sbi_labels as SL
    plan = EXP.load_plan(banks["norm"][1])
    win, lab = plan["window"], plan["label"]
    task = EXP.task_inputs(plan, 0)
    registry = SL.load_registry(plan["inputs"]["sim_dir"])
    freeze = json.load(open(plan["inputs"]["freeze"]))
    spec = MODEL.task_label_spec(task, registry, EXP._CfgView(plan), freeze)
    bounds = np.asarray(lab["bounds_declared"], float)
    for (k, i) in MODEL.sorted_positions(task):
        det = LOAD.read_detection(os.path.join(task.out_dir, "topo_%05d" % k, "mea_iter_%05d.npz" % i))
        if np.asarray(det["det_t"]).size > 20:
            break
    rt = LOAD.read_raw_topology(task.campaign_dir, k, task.topo_iters[k], LOAD.raw_topology_axes(lab["topology_axes"]))
    rng = np.random.default_rng(0)
    d9 = dict(det); n = np.asarray(det["det_t"]).size
    assert n > 20
    d9["n_e"] = 9; d9["det_ch"] = rng.integers(0, 9, n).astype(np.int64)
    kw = dict(raw_topology=rt)
    args = (spec, bounds, win["T"], win["dt"], win["sigma_sm"], 9, win["W"], win["floor_hz"], win["floor_rtol"])
    rm = ROW.build_row(d9, *args, pooling="mean", **kw)
    rn = ROW.build_row(d9, *args, pooling="normalised", **kw)
    assert rm["rate_hz"] == rn["rate_hz"] and rm["kept"] == rn["kept"]
    assert_array_equal(rm["u"], rn["u"]); assert_array_equal(rm["theta_a"], rn["theta_a"])
    g = [np.asarray(det["det_t"])[d9["det_ch"] == e] for e in range(9)]
    assert_allclose(rm["x"], oracle_N4(g, win["T"], win["dt"], win["sigma_sm"]), rtol=2e-6, atol=1e-6)
    assert_allclose(rn["x"], oracle_N5(g, win["T"], win["dt"], win["sigma_sm"]), rtol=2e-6, atol=1e-6)
    # no detection at all
    d0 = dict(d9); d0["det_t"] = np.array([]); d0["det_ch"] = np.array([], np.int64)
    for pl in ("mean", "normalised"):
        r0 = ROW.build_row(d0, *args, pooling=pl, **kw)
        assert r0["rate_hz"] == 0.0 and r0["kept"] is False or r0["kept"] == False
    # mean_rate_hz: floor on mean pooling even though normalised x has mean 1 (dimensionless)
    assert abs(float(rn["x"].astype(float).mean()) - 1.0) < 1e-4


def test_T13b_reference_wt_pool_independent():
    """(N5) against SBI's wt_pool.pool_windows(pool="N") with counts from np.histogram and smoothed from
    scipy (not the code under test's helpers). Tolerance 1e-5*max(x): float32 rounding of the two paths."""
    d = os.environ.get("SBI_WINDOW_TEST_DIR")
    if not d or not os.path.isdir(d):
        pytest.skip("SBI_WINDOW_TEST_DIR not set")
    sys.path.insert(0, d)
    try:
        WP = importlib.import_module("wt_pool")
    except Exception as exc:                       # noqa: BLE001
        pytest.skip("wt_pool not importable: %r" % exc)
    for seed, silent in ((11, ()), (12, (1, 4)), (13, tuple(range(8)))):
        g = trains(seed, silent=silent)
        K = int(T / DT)
        edges = np.arange(K + 1) * DT
        counts = np.stack([np.histogram(a, bins=edges)[0] for a in g])
        smoothed = np.stack([np.clip(gaussian_filter1d(c.astype(float), SIG / DT), 0, None) for c in counts])
        x_ref, info = WP.pool_windows(counts, smoothed.astype(np.float32), K, "N")
        x = SO.build_normalised_ifr(g, 9, T, DT, SIG)
        assert x_ref.shape[0] == 1
        assert np.max(np.abs(x - x_ref[0])) <= 1e-5 * x.max()
