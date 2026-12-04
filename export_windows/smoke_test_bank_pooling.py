"""Smoke test for Block 13 of specs/SPEC.md: the simulated bank's pooling
(SBI D-257 (2), D-262; the optional profile key `pooling`, "mean" | "normalised").

Checks, each printed on one line (PASS / FAIL / SKIP and what it saw):
  T13a  known answer: n_e identical spike trains give x = s / m (one electrode's
        trace over its mean count); every spike repeated (counts doubled
        exactly) leaves (N5) unchanged and doubles (N4); a silent electrode is
        left out of F; no detection raises ValueError.
  T13b  reference: (N5) equals SBI's wt_pool.pool_windows(counts, smoothed,
        W = K, pool="N") on the same spike times, max |difference| <=
        1e-5 x max(x); SKIP with the reason when SBI_WINDOW_TEST_DIR is unset
        or wt_pool is not importable.
  T13c  nothing else moved: a profile without `pooling` and one with "mean" give
        the plan of the code at 78ec33a (every key but created, git and free_space,
        the disk's state) and,
        for the fixture's tasks, shards whose arrays, contract digests and
        provenance (host, built aside) equal that code's.
  T13d  a "normalised" plan of the same fixture keeps the same rows as the
        "mean" plan, every kept x is finite with mean within 2 % of 1, the
        sidecar's scale_convention is "per_electrode_normalised", provenance
        pooling is "normalised" (absent for "mean"), and the gate accepts it.
  T13e  refusals: profile pooling "sum" (ConfigError); a hand-edited plan whose
        window.pooling is unknown (ExportError, no shard written).
Last line "N of M checks pass" (M: the checks that ran; a SKIP is named and
not counted); exit code 0 only if every check that ran passed.

Run (from the Sbi-extractor root):
    export SBI_HPC_DIR=<Simulation-Based-Inference>/hpc
    export SBI_WINDOW_TEST_DIR=<Simulation-Based-Inference>/hpc/pipeline/projects/linddup/window_test
    export WT_SBIX_DIR=<this checkout>          # for wt_common (T13b)
    python3 export_windows/smoke_test_bank_pooling.py
Every fixture is written to a temporary folder, removed at exit.

Keep this file pure ASCII and LF only (hpc-python-compat).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import bank_export as EXP             # noqa: E402
import bank_gate as GATE              # noqa: E402
import bank_plan as PLAN              # noqa: E402
import bank_plan_config as CFG        # noqa: E402
import bank_row as ROW                # noqa: E402
import sim_observable as SO           # noqa: E402
import smoke_test_bank_plan as SP     # noqa: E402  (Fixture, run_main, expect_error)

BASE_COMMIT = "78ec33a"               # the commit before the contract of Block 13
T_S, DT_S, SIGMA_S = 20.0, 0.01, 0.02  # the unit checks' window [s], bin [s], smoothing [s]
VOLATILE = ("host", "built")          # provenance keys that differ between two runs
PLAN_VOLATILE = ("created", "git", "free_space")   # plan keys of the run, not of the plan


class Skip(Exception):
    pass


# --------------------------------------------------------------- helpers ---

def spike_trains(seed, n_e, silent=()):
    """n_e float64 arrays of sorted spike times in [0, T_S); the electrodes of
    `silent` have none. Rates differ between electrodes."""
    rng = np.random.default_rng(seed)
    out = []
    for e in range(n_e):
        n = 0 if e in silent else int(rng.integers(30, 400))
        out.append(np.sort(rng.uniform(0.0, T_S, n)))
    return out


def ifr_one(train):
    """(N2): the DSN tree's compute_ifr_trace on one electrode, float64."""
    s, _fs = SO.reference_compute_ifr_trace([train], T_S, DT_S, SIGMA_S)
    return np.asarray(s, dtype=np.float64)


def count_mean(train):
    K = int(T_S / DT_S)
    c = np.histogram(train, bins=np.arange(K + 1) * DT_S)[0]
    return float(c.sum()) / K


def resealed(plan_path, out_dir, edit):
    """A copy of the plan with edit(doc) applied, its .sha256 rewritten."""
    with open(plan_path, "r", encoding="ascii") as fh:
        doc = json.load(fh)
    edit(doc)
    path = os.path.join(out_dir, "bank_plan.json")
    blob = json.dumps(doc, indent=1, sort_keys=True).encode("ascii")
    with open(path, "wb") as fh:
        fh.write(blob)
    with open(path + ".sha256", "w", encoding="ascii") as fh:
        fh.write("%s  bank_plan.json\n" % hashlib.sha256(blob).hexdigest())
    return path


def shard_paths(root):
    names = sorted(n for n in os.listdir(root)
                   if n.startswith("shard_") and n.endswith(".npz"))
    return [os.path.join(root, n) for n in names]


def read_side(npz_path):
    with open(os.path.splitext(npz_path)[0] + ".json", "r") as fh:
        return json.load(fh)


def read_arrays(npz_path):
    with np.load(npz_path) as z:
        return {k: z[k] for k in z.files}


class Built(object):
    """A fixture with a profile of the given pooling (None: no key), its plan and its
    simulated bank (every task), by this code."""

    def __init__(self, pooling=None):
        over = {} if pooling is None else {"pooling": pooling}
        self.f = SP.Fixture(**over)
        self.cfg = self.f.cfg()
        rc, out = SP.run_main(PLAN.main, ["--profile", self.f.profile])
        if rc != 0:
            raise AssertionError("plan refused: %s" % out[-1:])
        self.plan_path = self.cfg.plan_out
        self.plan = EXP.load_plan(self.plan_path)
        self.bank = self.cfg.bank_root
        self.markers = [EXP.export_task(self.plan, i, self.bank, log=lambda *a: None)
                        for i in range(len(self.plan["tasks"]))]

    def close(self):
        self.f.close()


_BUILT = {}


def built(key):
    if key not in _BUILT:
        _BUILT[key] = Built(pooling=None if key == "default" else key)
    return _BUILT[key]


# ---------------------------------------------------------------- checks ---

def t13a():
    K = int(T_S / DT_S)
    train = spike_trains(1, 1)[0]
    s, m = ifr_one(train), count_mean(train)
    same = [train.copy() for _ in range(5)]
    x = SO.build_normalised_ifr(same, 5, T_S, DT_S, SIGMA_S)
    assert x.shape == (K,) and x.dtype == np.float32, (x.shape, x.dtype)
    err = float(np.max(np.abs(x - (s / m))))
    assert err <= 1e-6 * float(x.max()), "identical trains: max |x - s/m| = %g" % err
    # (N4) on the same input: s / n_e * n_e / ... = s (identical trains, mean over electrodes)
    x4 = SO.build_pooled_ifr(same, 5, T_S, DT_S, SIGMA_S)
    assert np.max(np.abs(x4 - s)) <= 1e-6 * float(s.max())
    # every spike repeated: counts doubled exactly
    trains = spike_trains(2, 9, silent=(3, 7))
    doubled = [np.sort(np.concatenate([t, t])) for t in trains]
    xn = SO.build_normalised_ifr(trains, 9, T_S, DT_S, SIGMA_S)
    xn2 = SO.build_normalised_ifr(doubled, 9, T_S, DT_S, SIGMA_S)
    dn = float(np.max(np.abs(xn2 - xn)))
    assert dn <= 1e-6 * float(xn.max()), "(N5) moved under doubling: %g" % dn
    xm = SO.build_pooled_ifr(trains, 9, T_S, DT_S, SIGMA_S)
    xm2 = SO.build_pooled_ifr(doubled, 9, T_S, DT_S, SIGMA_S)
    ratio = float(xm2.sum() / xm.sum())
    assert abs(ratio - 2.0) <= 1e-5, "(N4) did not double: ratio %g" % ratio
    # the silent electrodes are outside F: x of the 7 firing ones, by the definition
    firing = [t for e, t in enumerate(trains) if e not in (3, 7)]
    ref = np.mean([ifr_one(t) / count_mean(t) for t in firing], axis=0)
    dr = float(np.max(np.abs(xn - ref)))
    assert dr <= 1e-6 * float(ref.max()), "silent electrodes counted: %g" % dr
    # window_from_detections: both poolings from the detections; the rate rule's input (N4)
    det_t = np.concatenate(trains)
    det_ch = np.concatenate([np.full(len(t), e, dtype=np.int32) for e, t in enumerate(trains)])
    w_m = ROW.window_from_detections(det_t, det_ch, 9, T_S, DT_S, SIGMA_S)
    w_n = ROW.window_from_detections(det_t, det_ch, 9, T_S, DT_S, SIGMA_S, pooling="normalised")
    assert np.array_equal(w_m, xm) and np.array_equal(w_n, xn)
    assert abs(float(w_n.astype(np.float64).mean()) - 1.0) <= 1e-5
    try:
        ROW.window_from_detections(det_t, det_ch, 9, T_S, DT_S, SIGMA_S, pooling="sum")
    except ROW.RowError:
        pass
    else:
        raise AssertionError("window_from_detections accepted pooling 'sum'")
    try:
        SO.build_normalised_ifr([np.zeros(0)] * 4, 4, T_S, DT_S, SIGMA_S)
    except ValueError as exc:
        assert "no electrode fired" in str(exc), str(exc)
    else:
        raise AssertionError("n_F = 0 did not raise ValueError")
    return ("%d bins; identical trains: max |x - s/m| = %.2g (x.max %.3g); doubled spikes: (N5) "
            "max change %.2g, (N4) sum ratio %.6f; 2 silent electrodes left out of F (max diff "
            "%.2g); n_F = 0 raises" % (K, err, float(x.max()), dn, ratio, dr))


def t13b():
    d = os.environ.get("SBI_WINDOW_TEST_DIR")
    if not d:
        raise Skip("SBI_WINDOW_TEST_DIR is not set (SBI's hpc/pipeline/projects/linddup/window_test)")
    os.environ.setdefault("WT_SBIX_DIR", REPO)
    if d not in sys.path:
        sys.path.insert(0, d)
    try:
        import wt_pool as WP
    except Exception as exc:            # noqa: BLE001  (any import failure is a SKIP)
        raise Skip("wt_pool is not importable from %s (%s: %s)" % (d, type(exc).__name__, exc))
    K = int(T_S / DT_S)
    worst = 0.0
    for seed, silent in ((3, ()), (4, (0, 5)), (5, (1, 2, 3, 4, 5, 6, 7))):
        trains = spike_trains(seed, 9, silent=silent)
        counts, smoothed = WP.electrode_traces(trains, T_S, DT_S, SIGMA_S)
        ref, info = WP.pool_windows(counts, smoothed, K, "N")
        assert ref.shape == (1, K), ref.shape
        x = SO.build_normalised_ifr(trains, 9, T_S, DT_S, SIGMA_S)
        diff = float(np.max(np.abs(x.astype(np.float64) - ref[0].astype(np.float64))))
        assert diff <= 1e-5 * float(x.max()), "seed %d: max diff %g, max x %g" % (
            seed, diff, float(x.max()))
        worst = max(worst, diff / float(x.max()))
    return ("%s: 3 patches (0, 2 and 7 silent electrodes of 9), W = K = %d: max |diff| / max(x) "
            "= %.2g (tolerance 1e-5)" % (WP.__file__, K, worst))


PLAN_DRIVER = r'''
import sys
old_ew, profile, out = sys.argv[1:4]
sys.path.insert(0, old_ew)
import bank_plan as PLAN
assert PLAN.__file__.startswith(old_ew), PLAN.__file__
assert not hasattr(PLAN, "_pooling_entry"), "not the code of the base commit"
sys.exit(PLAN.main(["--profile", profile, "--out", out]))
'''

OLD_DRIVER = r'''
import sys
old_ew, plan_path, bank = sys.argv[1:4]
sys.path.insert(0, old_ew)
import bank_export as EXP
assert EXP.__file__.startswith(old_ew), EXP.__file__
assert not hasattr(EXP, "plan_pooling"), "not the code of the base commit"
plan = EXP.load_plan(plan_path)
for i in range(len(plan["tasks"])):
    EXP.export_task(plan, i, bank, log=lambda *a: None)
'''


def old_tree(dest):
    """Every .py file of BASE_COMMIT, by git show, under dest."""
    try:
        names = subprocess.run(["git", "-C", REPO, "ls-tree", "-r", "--name-only", BASE_COMMIT],
                               capture_output=True, text=True, check=True).stdout.split("\n")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise Skip("no git history of %s at %s: %s" % (BASE_COMMIT, REPO, exc))
    names = [n for n in names if n.endswith(".py")]
    for n in names:
        blob = subprocess.run(["git", "-C", REPO, "show", "%s:%s" % (BASE_COMMIT, n)],
                              capture_output=True, check=True).stdout
        p = os.path.join(dest, n)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as fh:
            fh.write(blob)
    return len(names)


def plan_core(path):
    with open(path, "r", encoding="ascii") as fh:
        doc = json.load(fh)
    for k in PLAN_VOLATILE:
        doc.pop(k)
    return doc


def compare_shard(new_p, old_p):
    where = os.path.basename(new_p)
    a_new, a_old = read_arrays(new_p), read_arrays(old_p)
    assert sorted(a_new) == sorted(a_old), "%s: array names differ" % where
    for k in a_new:
        assert a_new[k].dtype == a_old[k].dtype and a_new[k].shape == a_old[k].shape, \
            "%s: %s dtype/shape" % (where, k)
        assert np.array_equal(a_new[k], a_old[k]), "%s: %s differs" % (where, k)
    s_new, s_old = read_side(new_p), read_side(old_p)
    assert s_new["contract_digest"] == s_old["contract_digest"], "%s: contract digest" % where
    assert s_new["scale_convention"] == "per_electrode_mean", where
    assert sorted(s_new) == sorted(s_old), "%s: sidecar keys differ" % where
    for k in s_new:
        if k != "provenance":
            assert s_new[k] == s_old[k], "%s: sidecar %s differs" % (where, k)
    p_new, p_old = dict(s_new["provenance"]), dict(s_old["provenance"])
    # the code at 78ec33a is Block 12's: provenance.extraction is there too
    assert "pooling" not in p_new, "%s: provenance.pooling on a mean bank" % where
    for k in VOLATILE:
        assert k in p_new and k in p_old, "%s: provenance %s" % (where, k)
        p_new.pop(k), p_old.pop(k)
    assert p_new == p_old, "%s: provenance differs: %r vs %r" % (where, p_new, p_old)
    return len(a_new["x"])


def t13c():
    d = tempfile.mkdtemp(prefix="b13_old_")
    try:
        n_files = old_tree(os.path.join(d, "tree"))
        old_ew = os.path.join(d, "tree", "export_windows")
        seen = []
        plans = {}
        for key in ("default", "mean"):
            b = built(key)
            out_old = os.path.join(d, "plan_old_%s.json" % key)
            # the old code reads the profile; the key `pooling` is unknown to it, so the old
            # plan is made from the same fixture's profile without the key
            prof = json.load(open(b.f.profile, "r", encoding="ascii"))
            prof.pop("pooling", None)
            prof_old = os.path.join(d, "profile_old_%s.json" % key)
            with open(prof_old, "w", encoding="ascii") as fh:
                json.dump(prof, fh, indent=2, sort_keys=True)
            r = subprocess.run([sys.executable, "-c", PLAN_DRIVER, old_ew, prof_old, out_old],
                               capture_output=True, text=True, cwd=d, timeout=900)
            if r.returncode != 0:
                raise AssertionError("the plan step at %s failed: %s" % (
                    BASE_COMMIT, (r.stdout + r.stderr).strip().splitlines()[-3:]))
            assert plan_core(out_old) == plan_core(b.plan_path), \
                "%s: the plan differs from the code at %s" % (key, BASE_COMMIT)
            assert "pooling" not in b.plan["window"] and "pooling" not in b.plan["profile"], key
            plans[key] = b.plan_path
            seen.append(key)
        # the shards: each fixture's bank against the code at the base commit, same plan
        rows = n_shards = 0
        for key in ("default", "mean"):
            b = built(key)
            bank_old = b.bank + "_" + BASE_COMMIT
            r = subprocess.run([sys.executable, "-c", OLD_DRIVER, old_ew, b.plan_path, bank_old],
                               capture_output=True, text=True, cwd=d, timeout=900)
            if r.returncode != 0:
                raise AssertionError("the export at %s failed: %s" % (
                    BASE_COMMIT, (r.stdout + r.stderr).strip().splitlines()[-3:]))
            new_s, old_s = shard_paths(b.bank), shard_paths(bank_old)
            assert new_s and [os.path.basename(p) for p in new_s] == \
                [os.path.basename(p) for p in old_s], "shard names differ"
            rows += sum(compare_shard(n, o) for n, o in zip(new_s, old_s))
            n_shards += len(new_s)
        return ("%d .py files of %s by git show; plans of the profiles %s equal to that code's "
                "(created, git, free_space aside), no `pooling` in profile or window; %d shards (%d rows) of "
                "both banks: arrays, contract digest and provenance equal (host, built aside)"
                % (n_files, BASE_COMMIT, " and ".join(seen), n_shards, rows))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def t13d():
    bm, bn = built("mean"), built("normalised")
    assert bn.plan["window"].get("pooling") == "normalised"
    assert bn.plan["profile"].get("pooling") == "normalised"
    m_new, m_old = [], []
    for a, b in zip(bm.markers, bn.markers):
        assert a["totals"]["read"] == b["totals"]["read"]
        assert a["totals"]["kept"] == b["totals"]["kept"], (a["task"], a["totals"], b["totals"])
        assert a["totals"]["dropped_floor"] == b["totals"]["dropped_floor"]
        for sa, sb in zip(a["shards"], b["shards"]):
            assert sa["kept"] == sb["kept"] and sa["rate_hz_min"] == sb["rate_hz_min"] \
                and sa["rate_hz_max"] == sb["rate_hz_max"], (sa, sb)
    pm, pn = shard_paths(bm.bank), shard_paths(bn.bank)
    assert pm and [os.path.basename(p) for p in pm] == [os.path.basename(p) for p in pn]
    rows, worst = 0, 0.0
    digests = set()
    for p, q in zip(pm, pn):
        am, an = read_arrays(p), read_arrays(q)
        for k in am:
            if k != "x":
                assert np.array_equal(am[k], an[k]), "%s: %s differs" % (os.path.basename(p), k)
        x = an["x"]
        assert x.dtype == np.float32 and x.shape == am["x"].shape
        assert np.all(np.isfinite(x)), "non-finite x in %s" % os.path.basename(q)
        mean = x.astype(np.float64).mean(axis=1)
        dev = float(np.max(np.abs(mean - 1.0)))
        assert dev <= 0.02, "%s: a window's mean is %g" % (os.path.basename(q), mean[np.argmax(np.abs(mean - 1.0))])
        worst = max(worst, dev)
        rows += x.shape[0]
        sm, sn = read_side(p), read_side(q)
        assert sm["scale_convention"] == "per_electrode_mean"
        assert sn["scale_convention"] == "per_electrode_normalised" == EXP.SCALE_CONVENTION_NORMALISED
        assert sn["provenance"].get("pooling") == "normalised"
        assert "pooling" not in sm["provenance"]
        assert sm["contract_digest"] != sn["contract_digest"], "the digests are equal"
        digests.add(sn["contract_digest"])
    assert len(digests) == 1, "more than one contract digest in the normalised bank"
    rc, out = SP.run_main(GATE.main, ["--plan", bn.plan_path, "--workers", "1"])
    assert rc == 0, "the gate refused: %s" % out[-3:]
    return ("%d shards, %d rows: same rows and markers as the mean bank; every x finite, window "
            "mean within %.2g of 1 (tolerance 0.02); scale_convention per_electrode_normalised, "
            "provenance.pooling normalised, own contract digest; gate rc 0 (%s)"
            % (len(pn), rows, worst, out[-1]))


def t13e():
    f = SP.Fixture(pooling="sum")
    try:
        SP.expect_error(CFG.ConfigError, "pooling", CFG.load_profile, f.profile, f.dir)
    finally:
        f.close()
    for bad in (7, None, "Mean"):
        g = SP.Fixture(pooling=bad)
        try:
            SP.expect_error(CFG.ConfigError, "pooling", CFG.load_profile, g.profile, g.dir)
        finally:
            g.close()
    b = built("normalised")
    d = tempfile.mkdtemp(prefix="b13_refuse_")
    try:
        path = resealed(b.plan_path, d, lambda doc: doc["window"].__setitem__("pooling", "sum"))
        plan = EXP.load_plan(path)
        out = os.path.join(d, "bank")
        SP.expect_error(EXP.ExportError, "pooling", EXP.export_task, plan, 0, out,
                        log=lambda *a: None)
        assert not os.path.exists(out) or not shard_paths(out), "a shard was written"
        SP.expect_error(EXP.ExportError, "pooling", EXP.contract_kwargs, plan, ())
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return ("profile pooling 'sum', 7, null and 'Mean' refused (ConfigError); a plan resealed "
            "with window.pooling 'sum' refused by export_task and contract_kwargs "
            "(ExportError), no shard written")


CHECKS = (("T13a", "known answer: x = s / m; doubling; silent electrodes", t13a),
          ("T13b", "reference: SBI's wt_pool pool N", t13b),
          ("T13c", "nothing else moved against %s" % BASE_COMMIT, t13c),
          ("T13d", "a normalised plan: rows, mean 1, sidecar, gate", t13d),
          ("T13e", "refusals", t13e))


def main():
    print("[env] python %s, numpy %s, SBI_HPC_DIR=%s, SBI_WINDOW_TEST_DIR=%s"
          % (sys.version.split()[0], np.__version__, os.environ.get("SBI_HPC_DIR"),
             os.environ.get("SBI_WINDOW_TEST_DIR")))
    passed = ran = 0
    try:
        for cid, title, fn in CHECKS:
            try:
                info = fn()
            except Skip as exc:
                print("SKIP %s %s: %s" % (cid, title, exc))
                continue
            except Exception as exc:        # noqa: BLE001
                ran += 1
                tb = traceback.format_exc().strip().splitlines()
                print("FAIL %s %s: %s: %s | %s" % (cid, title, type(exc).__name__, exc,
                                                   tb[-2].strip() if len(tb) > 1 else ""))
                continue
            ran += 1
            passed += 1
            print("PASS %s %s: %s" % (cid, title, info))
    finally:
        for b in _BUILT.values():
            b.close()
    print("%d of %d checks pass" % (passed, ran))
    return 0 if passed == ran and ran > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
