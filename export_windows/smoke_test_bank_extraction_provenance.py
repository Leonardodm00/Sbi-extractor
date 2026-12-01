"""Smoke test for Block 12 of specs/SPEC.md: the banks' sidecars record the
extraction (SBI D-227, D-226).

Checks, each printed on one line (PASS / FAIL / SKIP and what it saw):
  T12a  the simulated bank: every shard's sidecar holds provenance.extraction
        with the plan's sigma_sm, the manifest's thresholds and "recorded, not
        applied"; mfr_max_hz null without the manifest key, its value with it;
        a plan resealed with another sigma_sm is refused.
  T12b  the real bank: likewise, with the manifest's gaussian_window and
        "applied", without and with mfr_max.
  T12c  nothing else moved: for the same fixture and plan, each shard's
        contract digest, arrays and every other provenance key equal those
        written by the code at 0ff531d (git show into a temporary folder, run
        in a subprocess); host and built aside.
  T12d  the tool reads it: sbitool.export.compare_with_bank (branch sci/tool,
        on PYTHONPATH) on a configuration equal to the sidecar gives "equal" on
        the three values for the real bank and "recorded by the bank, not
        applied to simulated data" on the two rates for the simulated one;
        SKIP with the reason when sbitool is not importable.
Last line "N of M checks pass" (M: the checks that ran; a SKIP is named and
not counted); exit code 0 only if every check that ran passed.

Run (from the Sbi-extractor root):
    export SBI_HPC_DIR=<Simulation-Based-Inference>/hpc
    PYTHONPATH=<sbi-tool checkout> SBIX_CLONE=<this checkout> \\
        python3 export_windows/smoke_test_bank_extraction_provenance.py
Every fixture is written to a temporary folder, removed at exit.

Keep this file pure ASCII and LF only (hpc-python-compat).
"""
from __future__ import annotations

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
import bank_plan as PLAN              # noqa: E402
import bank_plan_fixture as FX        # noqa: E402
import bank_real as REAL              # noqa: E402
import cohort_manifest as CM          # noqa: E402
import smoke_test_bank_plan as SP     # noqa: E402  (Fixture, run_main)

BASE_COMMIT = "0ff531d"
MFR_MAX = 50.0                        # [Hz] the upper threshold written into one fixture
KEYS = ("gaussian_window_s", "mfr_threshold_hz", "mfr_max_hz", "rate_rule")
VOLATILE = ("host", "built")          # provenance keys that differ between two runs


class Skip(Exception):
    pass


# --------------------------------------------------------------- helpers ---

class Built(object):
    """A fixture (optionally with preprocessing.mfr_max in its manifest), its
    plan, its simulated bank (every task) and its real bank, by this code."""

    def __init__(self, mfr_max=None):
        self.f = SP.Fixture()
        man_path = self.f.fx["manifest"]
        if mfr_max is not None:
            with open(man_path, "r", encoding="ascii") as fh:
                doc = json.load(fh)
            doc["preprocessing"]["mfr_max"] = float(mfr_max)
            digest = CM.write_manifest(doc, man_path)      # the fixture's way: bytes and .sha256
            FX.write_profile(self.f.fx, self.f.profile,
                             cohort_manifest_sha256_prefix=digest[:16])
        self.cfg = self.f.cfg()
        self.manifest = CM.read_manifest(man_path)
        rc, out = SP.run_main(PLAN.main, ["--profile", self.f.profile])
        if rc != 0:
            raise AssertionError("plan refused: %s" % out[-1:])
        self.plan_path = self.cfg.plan_out
        self.plan = EXP.load_plan(self.plan_path)
        self.bank = self.cfg.bank_root
        for i in range(len(self.plan["tasks"])):
            EXP.export_task(self.plan, i, self.bank, log=lambda *a: None)
        self.real = self.cfg.real_bank_root
        rc, out = SP.run_main(REAL.main, ["--profile", self.f.profile])
        if rc != 0 or out[-1] != "REAL BANK OK":
            raise AssertionError("real bank refused: %s" % out[-1:])

    def close(self):
        self.f.close()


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


def check_extraction(side, want, where):
    ext = side.get("provenance", {}).get("extraction")
    assert isinstance(ext, dict), "%s: no provenance.extraction" % where
    assert sorted(ext) == sorted(KEYS), "%s: keys %s" % (where, sorted(ext))
    for k in KEYS:
        got, exp = ext[k], want[k]
        same = (got is None and exp is None) if (got is None or exp is None) else (
            type(got) is type(exp) and got == exp)
        assert same, "%s: %s is %r, expected %r" % (where, k, got, exp)
    assert "extraction" not in side.get("latent_spec", {}), "%s: in latent_spec" % where


_BUILT = {}


def built(key):
    if key not in _BUILT:
        _BUILT[key] = Built(mfr_max=MFR_MAX if key == "mfr_max" else None)
    return _BUILT[key]


# ---------------------------------------------------------------- checks ---

def t12a():
    seen = []
    for key, hi in (("plain", None), ("mfr_max", MFR_MAX)):
        b = built(key)
        sigma = float(b.plan["window"]["sigma_sm"])
        want = {"gaussian_window_s": sigma,
                "mfr_threshold_hz": float(b.manifest["preprocessing"]["mfr_threshold"]),
                "mfr_max_hz": hi, "rate_rule": "recorded, not applied"}
        assert sigma == float(b.manifest["preprocessing"]["gaussian_window"])
        paths = shard_paths(b.bank)
        assert paths, "no shard in %s" % b.bank
        for p in paths:
            check_extraction(read_side(p), want, "%s %s" % (key, os.path.basename(p)))
        seen.append("%s: %d shards, sigma_sm %g s, mfr_threshold %g Hz, mfr_max %s"
                    % (key, len(paths), sigma, want["mfr_threshold_hz"], hi))
    # a plan resealed (bytes and .sha256) with another sigma_sm is refused before any write
    b = built("plain")
    d = tempfile.mkdtemp(prefix="b12_reseal_")
    try:
        with open(b.plan_path, "r", encoding="ascii") as fh:
            doc = json.load(fh)
        doc["window"]["sigma_sm"] = float(doc["window"]["sigma_sm"]) * 2.0
        path = os.path.join(d, "bank_plan.json")
        blob = json.dumps(doc, indent=1, sort_keys=True).encode("ascii")
        with open(path, "wb") as fh:
            fh.write(blob)
        import hashlib
        with open(path + ".sha256", "w", encoding="ascii") as fh:
            fh.write("%s  bank_plan.json\n" % hashlib.sha256(blob).hexdigest())
        plan = EXP.load_plan(path)
        out = os.path.join(d, "bank")
        try:
            EXP.export_task(plan, 0, out, log=lambda *a: None)
        except EXP.ExportError as exc:
            assert "gaussian_window" in str(exc), str(exc)
            assert not os.path.exists(out) or not shard_paths(out), "a shard was written"
        else:
            raise AssertionError("a plan with another sigma_sm was not refused")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return "; ".join(seen) + "; a plan resealed with sigma_sm x2 refused"


def t12b():
    seen = []
    for key, hi in (("plain", None), ("mfr_max", MFR_MAX)):
        b = built(key)
        p = b.manifest["preprocessing"]
        want = {"gaussian_window_s": float(p["gaussian_window"]),
                "mfr_threshold_hz": float(p["mfr_threshold"]),
                "mfr_max_hz": hi, "rate_rule": "applied"}
        paths = shard_paths(b.real)
        assert len(paths) == 1, paths
        check_extraction(read_side(paths[0]), want, "%s real" % key)
        seen.append("%s: gaussian_window %g s, mfr_threshold %g Hz, mfr_max %s"
                    % (key, want["gaussian_window_s"], want["mfr_threshold_hz"], hi))
    return "; ".join(seen)


OLD_DRIVER = r'''
import sys
old_ew, plan_path, bank, profile, real = sys.argv[1:6]
sys.path.insert(0, old_ew)
import bank_export as EXP
import bank_real as REAL
assert EXP.__file__.startswith(old_ew) and REAL.__file__.startswith(old_ew), EXP.__file__
assert not hasattr(EXP, "extraction_provenance"), "not the code of the base commit"
plan = EXP.load_plan(plan_path)
for i in range(len(plan["tasks"])):
    EXP.export_task(plan, i, bank, log=lambda *a: None)
rc = REAL.main(["--profile", profile, "--out-root", real])
sys.exit(rc)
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


def compare_shard(new_p, old_p, arm):
    where = "%s %s" % (arm, os.path.basename(new_p))
    a_new, a_old = read_arrays(new_p), read_arrays(old_p)
    assert sorted(a_new) == sorted(a_old), "%s: array names differ" % where
    for k in a_new:
        assert a_new[k].dtype == a_old[k].dtype and a_new[k].shape == a_old[k].shape, \
            "%s: %s dtype/shape" % (where, k)
        assert np.array_equal(a_new[k], a_old[k]), "%s: %s differs" % (where, k)
    s_new, s_old = read_side(new_p), read_side(old_p)
    assert s_new["contract_digest"] == s_old["contract_digest"], "%s: contract digest" % where
    assert sorted(s_new) == sorted(s_old), "%s: sidecar keys differ" % where
    for k in s_new:
        if k != "provenance":
            assert s_new[k] == s_old[k], "%s: sidecar %s differs" % (where, k)
    p_new, p_old = dict(s_new["provenance"]), dict(s_old["provenance"])
    assert "extraction" in p_new and "extraction" not in p_old, where
    p_new.pop("extraction")
    for k in VOLATILE:
        assert k in p_new and k in p_old, "%s: provenance %s" % (where, k)
        p_new.pop(k), p_old.pop(k)
    assert sorted(p_new) == sorted(p_old), "%s: provenance keys %s vs %s" % (
        where, sorted(p_new), sorted(p_old))
    for k in p_new:
        assert p_new[k] == p_old[k], "%s: provenance %s differs" % (where, k)
    return len(a_new["x"])


def t12c():
    b = built("plain")
    d = tempfile.mkdtemp(prefix="b12_old_")
    try:
        n_files = old_tree(os.path.join(d, "tree"))
        bank_old = b.bank + "_" + BASE_COMMIT
        real_old = b.real + "_" + BASE_COMMIT
        r = subprocess.run([sys.executable, "-c", OLD_DRIVER,
                            os.path.join(d, "tree", "export_windows"), b.plan_path, bank_old,
                            b.f.profile, real_old],
                           capture_output=True, text=True, cwd=d, timeout=900)
        if r.returncode != 0:
            raise AssertionError("the code at %s failed: %s" % (
                BASE_COMMIT, (r.stdout + r.stderr).strip().splitlines()[-3:]))
        new_s, old_s = shard_paths(b.bank), shard_paths(bank_old)
        assert [os.path.basename(p) for p in new_s] == [os.path.basename(p) for p in old_s], \
            "shard names differ"
        rows = sum(compare_shard(n, o, "sim") for n, o in zip(new_s, old_s))
        new_r, old_r = shard_paths(b.real), shard_paths(real_old)
        assert len(new_r) == len(old_r) == 1
        rows_r = compare_shard(new_r[0], old_r[0], "real")
        return ("%d .py files of %s by git show; %d sim shards (%d rows) and the real shard "
                "(%d rows): contract digest, arrays and every other provenance key equal "
                "(host, built aside)" % (n_files, BASE_COMMIT, len(new_s), rows, rows_r))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def t12d():
    try:
        import sbitool.export as TE
        import sbitool.schema as TS
    except Exception as exc:                # noqa: BLE001  (any import failure is a SKIP)
        raise Skip("sbitool.export is not importable (%s: %s); put a sci/tool checkout on "
                   "PYTHONPATH" % (type(exc).__name__, exc))
    if not hasattr(TE, "compare_with_bank"):
        raise Skip("sbitool.export at %s has no compare_with_bank" % TE.__file__)
    seen = []
    for key in ("plain", "mfr_max"):
        b = built(key)
        for arm, root in (("real", b.real), ("sim", b.bank)):
            side = read_side(shard_paths(root)[0])
            e = side["provenance"]["extraction"]
            cfg = {"w_size_s": side["w_size"], "electrodes_per_subset": side["latent_spec"]["n_e"],
                   "gaussian_window_s": e["gaussian_window_s"],
                   "mfr_threshold_hz": e["mfr_threshold_hz"], "mfr_max_hz": e["mfr_max_hz"]}
            res = TE.compare_with_bank(cfg, side)
            oc = res["outcomes"]
            assert res["problems"] == [], "%s %s: %s" % (key, arm, res["problems"])
            assert oc.get("gaussian_window_s") == TS.VS_BANK_EQUAL, (key, arm, oc)
            rate = TS.VS_BANK_EQUAL if arm == "real" else TS.VS_BANK_NOT_APPLIED
            for k in ("mfr_threshold_hz", "mfr_max_hz"):
                assert oc.get(k) == rate, (key, arm, k, oc)
        seen.append(key)
    return ("%s: real equal on gaussian_window_s, mfr_threshold_hz, mfr_max_hz; sim equal on "
            "gaussian_window_s, %r on the two rates (fixtures %s)"
            % (TE.__file__, TS.VS_BANK_NOT_APPLIED, ", ".join(seen)))


CHECKS = (("T12a", "the simulated bank records the extraction", t12a),
          ("T12b", "the real bank records the extraction", t12b),
          ("T12c", "nothing else moved against %s" % BASE_COMMIT, t12c),
          ("T12d", "the tool's compare_with_bank reads it", t12d))


def main():
    print("[env] python %s, numpy %s, SBI_HPC_DIR=%s"
          % (sys.version.split()[0], np.__version__, os.environ.get("SBI_HPC_DIR")))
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
