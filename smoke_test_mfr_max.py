"""
smoke_test_mfr_max.py -- Block 11: the upper rate threshold mfr_max on the
real arm (SPEC.md Block 11; Simulation-Based-Inference SPEC Block 77).

    SBI_HPC_DIR=<Simulation-Based-Inference>/hpc python3 smoke_test_mfr_max.py

Expect: "6 of 6 checks pass" and exit code 0. Needs the DSN tree (cohort.py,
generate_burst_data.py), numpy, scipy and git (T11b reads the code at
0ff531d with `git show`); no real recordings, no torch. Synthetic, seeded.

THE RULE UNDER TEST
-------------------
For a well recorded for T_rec seconds, N_e the spike count of electrode e
over the whole recording and MFR_e = N_e / T_rec [Hz], with
theta_lo = mfr_threshold [Hz] and theta_hi = mfr_max [Hz] or None, e is
VALID iff theta_lo <= MFR_e and (theta_hi is None or MFR_e <= theta_hi),
both ends inclusive.

CHECKS (one printed line each)
------------------------------
T11a the rule: partition_subregions(..., mfr_max=h) equals the call without
     mfr_max on the mfrs restricted to MFR_e <= h (same subregions, in
     order); discarded is exactly the complement of the valid set; MFR_e == h
     and MFR_e == theta_lo are valid; mfr_max=None equals the call without
     the argument; InsufficientElectrodesError counts the electrodes above
     theta_hi only when there are any.
T11b byte identity without mfr_max, against the code at 0ff531d (taken with
     `git show 0ff531d:<file>` into a temporary folder; its DSN tree is the
     Simulation-Based-Inference hpc/dsn at 05f5ba8, before Block 77):
     build_extra_flags and preprocessing_dict; the fragment traces_meta.json
     (bytes); every archive's key set and arrays; the manifest built from the
     same fragments (bytes and digest, created_utc fixed); the tracked
     extraction_flags.sh and extraction_flags_giulia.sh regenerated from the
     committed configs; the old code's archives pass the new assertion.
T11c with mfr_max: the flags line ends with " --mfr-max <value>"; a full
     run of the real extractor (subprocess, the generated flags) on a
     synthetic well with one electrode above theta_hi leaves it out of every
     subregion and lists it in discarded; fragment, archives and manifest
     hold mfr_max; the manifest's gating lists name it.
T11d gating: an archive without mfr_max against a manifest with it, the
     reverse, and two different values each raise; equal values pass; two
     fragments that differ on it (value vs value, value vs absent) refuse
     the manifest; fragments without it against a plan with it refuse it.
T11e the simulated arm: sim_preprocessing_from_manifest returns mfr_max in
     recorded when held, and without it the same four values as the code at
     0ff531d; the sim observable (sim_observable.build_pooled_ifr at the
     manifest's dt, sigma_sm) is identical with and without the key.
T11f the cohort class: None accepted (and a config without the key loads
     to None); a value below mfr_threshold, NaN and inf refused, naming both
     values; a value equal to mfr_threshold accepted.

Pure ASCII, LF only (hpc-python-compat).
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

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
_EXTRACTOR = os.path.join(_HERE, "extractor")
for _p in (_EXTRACTOR, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dsn_tree                                                   # noqa: E402

OLD_SBIX_COMMIT = "0ff531d"       # Sbi-extractor before Block 11
OLD_PIPE_COMMIT = "05f5ba8"       # Simulation-Based-Inference before Block 77
OLD_FILES = ("cohort_config.py", "cohort_manifest.py", "dsn_tree.py",
             "extractor/channel_subset_extraction.py",
             "extractor/run_channel_subset_extraction.py")

FS_RAW = 1000.0
T_S = 20.0
N_ROWS, N_COLS = 6, 7             # 42 electrodes, base 1, grid 48
COHORT = {
    "fs_raw": FS_RAW, "index_base": 1, "grid_width": 48, "n_subsets": 2,
    "electrodes_per_subset": 9, "mfr_threshold": 0.1, "w_size": 0.01,
    "gaussian_window": 0.02,
}
MFR_MAX = 10.0                    # theta_hi [Hz] of T11c
HOT_SPIKES = 400                  # 20 Hz over 20 s: above theta_hi

_RESULTS = []


def check(name, fn):
    try:
        msg = fn()
        ok = True
    except Exception as exc:                                  # noqa: BLE001
        msg = "%s: %s" % (type(exc).__name__, exc)
        ok = False
        traceback.print_exc()
    _RESULTS.append(ok)
    print("%s %s %s" % ("[PASS]" if ok else "[FAIL]", name, msg))


def _expect(fn, exc_type, needles):
    try:
        fn()
    except exc_type as exc:
        for nd in needles:
            if nd not in str(exc):
                raise AssertionError("raised %s without %r: %s"
                                     % (exc_type.__name__, nd, exc))
        return str(exc)
    raise AssertionError("expected %s; nothing raised" % exc_type.__name__)


class State(object):
    pass


S = State()


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def _indices():
    """Linear indices of the 6 x 7 patch at the grid's corner (base 1)."""
    return [1 + r * 48 + c for r in range(N_ROWS) for c in range(N_COLS)]


def write_well(folder, rng, hot=None):
    """One synthetic well of 42 binary rasters, 20 to 80 spikes each over
    T_S = 20 s (1 to 4 Hz); electrode `hot` (if given) gets HOT_SPIKES."""
    import scipy.io as sio
    os.makedirs(folder, exist_ok=True)
    n = int(round(T_S * FS_RAW))
    for k in _indices():
        n_sp = HOT_SPIKES if k == hot else int(rng.integers(20, 80))
        idx = np.sort(rng.choice(n, size=n_sp, replace=False))
        r = np.zeros((n, 1), dtype=np.uint8)
        r[idx, 0] = 1
        sio.savemat(os.path.join(folder, "ptrain_%d.mat" % k), {"ptrain": r},
                    do_compression=True, format="5")


def write_config(path, root, extract_root, extra=None):
    block = dict(COHORT, **{
        "class_roots": {"0": [os.path.join(root, "DATA_C", "Batch1")],
                        "1": [os.path.join(root, "DATA_P", "Batch3")]},
        "class_names": ["control", "pathological"],
        "well_glob": "ptrain_*",
        "extract_root": extract_root,
        "extract_layout": "{class_name}/{root_name}/{well}",
        "culture_template": "{root_name}__{well}",
    })
    if extra:
        block.update(extra)
    with open(path, "w") as fh:
        json.dump({"cohort": block}, fh, indent=1)
    return path


def write_rows(tsv, root, extract_root):
    """The listing (folder, out_dir, culture), as list_extraction_jobs.py
    lays it out for this cohort."""
    rows = []
    for cls, sub, well in (("control", "DATA_C/Batch1", "ptrain_A1"),
                           ("pathological", "DATA_P/Batch3", "ptrain_B1")):
        batch = "_".join(sub.split("/"))
        rows.append((os.path.join(root, sub, well),
                     os.path.join(extract_root, cls, batch, well),
                     "%s__%s" % (batch, well)))
    with open(tsv, "w") as fh:
        for r in rows:
            fh.write("\t".join(r) + "\n")
    return rows


# The driver runs one side (old or new code) in its own process: the two
# sides import modules of the same names.
DRIVER = r'''
import json, os, sys
mode, d = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(d, "extractor"))
sys.path.insert(0, d)
if mode == "flags":
    import cohort_config as CC
    c = CC.load_cohort(sys.argv[3])
    print(json.dumps({"flags": CC.build_extra_flags(c),
                      "prep": CC.preprocessing_dict(c)}, sort_keys=True))
elif mode == "extract":
    import run_channel_subset_extraction as R
    R._git_commit_of = lambda p: "fixed-commit"
    argv = sys.argv[3:]
    sys.argv = ["run_channel_subset_extraction.py"] + argv
    sys.exit(R.main(argv))
elif mode == "manifest":
    import cohort_manifest as CM
    cfg, tsv, flags, root, out = sys.argv[3:8]
    doc = CM.build_manifest(cfg, tsv, flags, extract_root=root,
                            extractor_commit="fixed-commit")
    doc["created_utc"] = "fixed-time"
    dg = CM.write_manifest(doc, out)
    man = CM.read_manifest(out)
    print(json.dumps({"digest": dg,
                      "sim": list(CM.sim_preprocessing_from_manifest(man))},
                     sort_keys=True))
'''


def drive(side_dir, hpc_dir, *args):
    env = dict(os.environ, SBI_HPC_DIR=hpc_dir, PYTHONDONTWRITEBYTECODE="1",
               MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, S.driver] + [a for a in args[:1]]
                       + [side_dir] + list(args[1:]),
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError("driver %s on %s rc=%d\n%s\n%s"
                           % (args[0], side_dir, r.returncode, r.stdout[-1500:],
                              r.stderr[-1500:]))
    return r.stdout


def _flag_words(flags_text):
    return flags_text.split('EXTRA_FLAGS="')[1].split('"')[0].split()


def extract_all(side_dir, hpc_dir, rows, flags_text):
    for folder, out_dir, _c in rows:
        drive(side_dir, hpc_dir, "extract", folder, "--out-dir", out_dir,
              "--mode", "per_region_single", "--no-plots",
              *_flag_words(flags_text))


def _archives(out_dir):
    return sorted(n for n in os.listdir(out_dir)
                  if n.startswith("trace_subregion_") and n.endswith(".npz"))


def setup():
    S.tmp = tempfile.mkdtemp(prefix="mfrmax_")
    S.driver = os.path.join(S.tmp, "driver.py")
    with open(S.driver, "w") as fh:
        fh.write(DRIVER)
    S.new_dir = _HERE
    S.new_hpc = dsn_tree.sbi_hpc_dir()
    # the old code: Sbi-extractor at 0ff531d, its DSN tree before Block 77
    S.old_dir = os.path.join(S.tmp, "old_sbix")
    for f in OLD_FILES:
        blob = subprocess.run(["git", "-C", _HERE, "show", "%s:%s" % (OLD_SBIX_COMMIT, f)],
                              capture_output=True, check=True).stdout
        dst = os.path.join(S.old_dir, f)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as fh:
            fh.write(blob)
    S.old_hpc = os.path.join(S.tmp, "old_hpc")
    os.makedirs(S.old_hpc)
    pipe_repo = os.path.dirname(os.path.abspath(S.new_hpc))
    arch = subprocess.run(["git", "-C", pipe_repo, "archive", OLD_PIPE_COMMIT, "hpc/dsn"],
                          capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", S.old_hpc, "--strip-components=1"],
                   input=arch, check=True)
    # the synthetic cohort (raw wells), seeded
    S.raw = os.path.join(S.tmp, "raw")
    rng = np.random.default_rng(20261201)
    write_well(os.path.join(S.raw, "DATA_C", "Batch1", "ptrain_A1"), rng)
    write_well(os.path.join(S.raw, "DATA_P", "Batch3", "ptrain_B1"), rng)
    # T11c's raw cohort: the same layout, electrode 1 + 2*48 + 3 hot
    S.hot = 1 + 2 * 48 + 3
    S.raw_hot = os.path.join(S.tmp, "raw_hot")
    rng2 = np.random.default_rng(20261202)
    write_well(os.path.join(S.raw_hot, "DATA_C", "Batch1", "ptrain_A1"), rng2, hot=S.hot)
    write_well(os.path.join(S.raw_hot, "DATA_P", "Batch3", "ptrain_B1"), rng2, hot=S.hot)


# --------------------------------------------------------------------------- #
# T11a the rule
# --------------------------------------------------------------------------- #
def t11a():
    from channel_subset_extraction import (partition_subregions,
                                           InsufficientElectrodesError)
    rng = np.random.default_rng(11)
    width = 15
    coords = {k: (k // width, k % width) for k in range(width * width)}
    mfrs = {k: float(v) for k, v in zip(coords, rng.uniform(0.0, 5.0, len(coords)))}
    theta, h = 0.5, 3.0
    at_h, at_lo = 17, 101
    mfrs[at_h] = h
    mfrs[at_lo] = theta
    kw = dict(n_subsets=4, electrodes_per_subset=9, mfr_threshold=theta)
    subs, disc = partition_subregions(coords, mfrs, mfr_max=h, **kw)
    restricted = {e: m for e, m in mfrs.items() if m <= h}
    subs_r, _ = partition_subregions(coords, restricted, **kw)
    if subs != subs_r:
        raise AssertionError("subregions differ from the restricted call")
    valid = set(e for e, m in mfrs.items() if theta <= m <= h)
    if disc != sorted(set(mfrs) - valid):
        raise AssertionError("discarded is not the complement of the valid set")
    if at_h in disc or at_lo in disc:
        raise AssertionError("an electrode at MFR == h or == theta_lo was discarded")
    n_above = sum(1 for m in mfrs.values() if m > h)
    if n_above == 0 or not any(mfrs[e] > h for e in disc):
        raise AssertionError("the fixture has no electrode above h in discarded")
    a = partition_subregions(coords, mfrs, mfr_max=None, **kw)
    b = partition_subregions(coords, mfrs, **kw)
    if a != b:
        raise AssertionError("mfr_max=None differs from the call without it")
    # the refusal counts the electrodes above theta_hi, only when any
    big = dict(n_subsets=40, electrodes_per_subset=9, mfr_threshold=theta)
    msg_hi = _expect(lambda: partition_subregions(coords, mfrs, mfr_max=h, **big),
                     InsufficientElectrodesError, ["left out above mfr_max"])
    if ("%d electrode(s) were left out" % n_above) not in msg_hi:
        raise AssertionError("count above theta_hi missing: %s" % msg_hi)
    msg_no = _expect(lambda: partition_subregions(coords, mfrs, **big),
                     InsufficientElectrodesError, [])
    if "mfr_max" in msg_no:
        raise AssertionError("message without mfr_max names it: %s" % msg_no)
    return ("|V|=%d of %d, %d above h=%g; subregions == restricted call (4 x 9, in "
            "order); discarded == complement; MFR==h and MFR==theta_lo valid; "
            "None == no argument; refusal counts %d above h"
            % (len(valid), len(mfrs), n_above, h, n_above))


# --------------------------------------------------------------------------- #
# T11b byte identity without mfr_max
# --------------------------------------------------------------------------- #
def t11b():
    # One configuration, one extract_root and one listing for both sides:
    # the fragment records argv, which names --out-dir, so the old and the
    # new extraction write to the same path in turn (the old tree is moved
    # aside, then moved back for the manifest and the assertions).
    ex = os.path.join(S.tmp, "ex_without")
    cfg = write_config(os.path.join(S.tmp, "cfg_new.json"), S.raw, ex)
    tsv = os.path.join(S.tmp, "rows_without.tsv")
    rows = write_rows(tsv, S.raw, ex)
    fl = {}
    for side, d, hpc in (("old", S.old_dir, S.old_hpc), ("new", S.new_dir, S.new_hpc)):
        fl[side] = json.loads(drive(d, hpc, "flags", cfg))
    if fl["old"] != fl["new"]:
        raise AssertionError("build_extra_flags / preprocessing_dict differ:\n%r\n%r"
                             % (fl["old"], fl["new"]))
    if "mfr_max" in fl["new"]["prep"] or "--mfr-max" in fl["new"]["flags"]:
        raise AssertionError("mfr_max written without being set")
    flags = os.path.join(S.tmp, "flags_without.sh")
    with open(flags, "w", encoding="ascii", newline="\n") as fh:
        fh.write(fl["new"]["flags"])
    ex_old = os.path.join(S.tmp, "ex_without_oldcode")
    ex_new = os.path.join(S.tmp, "ex_without_newcode")
    extract_all(S.old_dir, S.old_hpc, rows, fl["old"]["flags"])
    shutil.move(ex, ex_old)
    extract_all(S.new_dir, S.new_hpc, rows, fl["new"]["flags"])
    shutil.move(ex, ex_new)
    shutil.copytree(ex_old, ex)                 # the old code's tree, in place
    o = {"rows": [(f, od.replace(ex, ex_old), c) for f, od, c in rows]}
    n = {"rows": [(f, od.replace(ex, ex_new), c) for f, od, c in rows]}
    o.update(cfg=cfg, tsv=tsv, flags=flags, ex=ex)
    n_arch = 0
    for (_f, od_o, _c), (_g, od_n, _d) in zip(o["rows"], n["rows"]):
        with open(os.path.join(od_o, "traces_meta.json"), "rb") as fh:
            fo = fh.read()
        with open(os.path.join(od_n, "traces_meta.json"), "rb") as fh:
            fn = fh.read()
        if fo != fn:
            raise AssertionError("traces_meta.json differs in %s" % od_n)
        names = ["traces.npz"] + _archives(od_o)
        if names != ["traces.npz"] + _archives(od_n):
            raise AssertionError("archive lists differ in %s" % od_n)
        for nm in names:
            with np.load(os.path.join(od_o, nm)) as zo, np.load(os.path.join(od_n, nm)) as zn:
                if sorted(zo.files) != sorted(zn.files):
                    raise AssertionError("%s key sets differ" % nm)
                for k in zo.files:
                    a, b = zo[k], zn[k]
                    if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
                        raise AssertionError("%s[%s] differs" % (nm, k))
            n_arch += 1
    # the manifest, old and new code, from the same (old-code) fragments
    S.man_out = {}
    res = {}
    for side, d, hpc in (("old", S.old_dir, S.old_hpc), ("new", S.new_dir, S.new_hpc)):
        out = os.path.join(S.tmp, "man_%s" % side, "cohort_manifest.json")
        res[side] = json.loads(drive(d, hpc, "manifest", o["cfg"], o["tsv"], o["flags"],
                                     o["ex"], out))
        S.man_out[side] = out
    with open(S.man_out["old"], "rb") as fh:
        mo = fh.read()
    with open(S.man_out["new"], "rb") as fh:
        mn = fh.read()
    if mo != mn or res["old"]["digest"] != res["new"]["digest"]:
        raise AssertionError("manifest bytes or digest differ")
    S.sim_old = res["old"]["sim"]
    S.sim_new_without = res["new"]["sim"]
    S.ex_without, S.rows_without = ex, rows
    # every archive written by the old code passes the new assertion
    import cohort_manifest as CM
    man = CM.read_manifest(S.man_out["new"])
    S.man_without = man
    n_ok = 0
    for _f, od, _c in rows:
        for nm in _archives(od):
            CM.assert_archive_matches_manifest(os.path.join(od, nm), man, what=nm)
            n_ok += 1
    # the tracked flags files, regenerated from the committed configs
    import cohort_config as CC
    tracked = 0
    for cfg_name, flags_name in (("config_mea_joint_full.davinci.json", "extraction_flags.sh"),
                                 ("config_giulia_cohort.davinci.json",
                                  "extraction_flags_giulia.sh")):
        cfg_path = os.path.join(S.new_hpc, "dsn", "hpc", "Config", cfg_name)
        with open(os.path.join(_EXTRACTOR, flags_name), "rb") as fh:
            want = fh.read()
        got = CC.build_extra_flags(CC.load_cohort(cfg_path)).encode("ascii")
        if got != want:
            raise AssertionError("%s is not regenerated byte for byte from %s"
                                 % (flags_name, cfg_name))
        tracked += 1
    return ("old (%s) == new: flags, preprocessing_dict, 2 fragments (bytes), %d "
            "archives (keys, arrays), manifest bytes + digest %s; %d old archives "
            "pass the new assertion; %d tracked flags files regenerated"
            % (OLD_SBIX_COMMIT, n_arch, res["new"]["digest"][:12], n_ok, tracked))


# --------------------------------------------------------------------------- #
# T11c with mfr_max
# --------------------------------------------------------------------------- #
def t11c():
    import cohort_config as CC
    import cohort_manifest as CM
    from channel_subset_extraction import extract_channel_subsets
    ex = os.path.join(S.tmp, "ex_with")
    cfg = write_config(os.path.join(S.tmp, "cfg_with.json"), S.raw_hot, ex,
                       extra={"mfr_max": MFR_MAX})
    c = CC.load_cohort(cfg)
    flags_text = CC.build_extra_flags(c)
    line = flags_text.split('EXTRA_FLAGS="')[1].split('"')[0]
    if not line.endswith(" --mfr-max %.10g" % MFR_MAX):
        raise AssertionError("flags line does not end with --mfr-max: %r" % line)
    if CC.preprocessing_dict(c).get("mfr_max") != MFR_MAX:
        raise AssertionError("preprocessing_dict lacks mfr_max")
    tsv = os.path.join(S.tmp, "rows_with.tsv")
    rows = write_rows(tsv, S.raw_hot, ex)
    flags = os.path.join(S.tmp, "flags_with.sh")
    with open(flags, "w", encoding="ascii", newline="\n") as fh:
        fh.write(flags_text)
    extract_all(S.new_dir, S.new_hpc, rows, flags_text)
    # the hot electrode: the hottest without mfr_max, absent with it
    folder = rows[0][0]
    common = dict(n_subsets=2, electrodes_per_subset=9, mfr_threshold=0.1,
                  fs_raw=FS_RAW, index_base=1, grid_width=48, w_size=0.01,
                  gaussian_window=0.02, return_diagnostics=True)
    _t, _f, d0 = extract_channel_subsets(folder, mode="per_region_single", **common)
    _t, _f, d1 = extract_channel_subsets(folder, mode="per_region_single",
                                         mfr_max=MFR_MAX, **common)
    if d0.subregions[0].center != S.hot:
        raise AssertionError("fixture: the hot electrode is not centre 0 without mfr_max")
    if any(S.hot in s.members for s in d1.subregions) or S.hot not in d1.discarded:
        raise AssertionError("hot electrode not left out with mfr_max")
    for _fd, od, _c in rows:
        with open(os.path.join(od, "traces_meta.json")) as fh:
            meta = json.load(fh)
        if meta.get("mfr_max") != MFR_MAX:
            raise AssertionError("fragment mfr_max %r" % meta.get("mfr_max"))
        if S.hot not in meta["discarded"] or S.hot in meta["centers"]:
            raise AssertionError("fragment: hot electrode not discarded")
        for nm in ["traces.npz"] + _archives(od):
            with np.load(os.path.join(od, nm)) as z:
                if "mfr_max" not in z.files or float(z["mfr_max"]) != MFR_MAX:
                    raise AssertionError("%s lacks mfr_max" % nm)
    doc = CM.build_manifest(cfg, tsv, flags, extract_root=ex)
    if doc["preprocessing"].get("mfr_max") != MFR_MAX:
        raise AssertionError("manifest preprocessing lacks mfr_max")
    if "mfr_max" not in doc["gating"]["real"] or "mfr_max" not in doc["gating"]["sim_recorded"]:
        raise AssertionError("gating lists do not name mfr_max: %r" % doc["gating"])
    mpath = os.path.join(ex, CM.MANIFEST_NAME)
    CM.write_manifest(doc, mpath)
    S.man_with = CM.read_manifest(mpath)
    n_ok = 0
    for _fd, od, _c in rows:
        for nm in _archives(od):
            CM.assert_archive_matches_manifest(os.path.join(od, nm), S.man_with, what=nm)
            n_ok += 1
    S.cfg_with, S.tsv_with, S.flags_with, S.ex_with, S.rows_with = cfg, tsv, flags, ex, rows
    return ("flags end with ' --mfr-max %.10g'; electrode %d (%.1f Hz > %g) is centre 0 "
            "without, in no subregion and in discarded with; fragments, archives and "
            "manifest hold mfr_max; gating real + sim_recorded name it; %d archives pass"
            % (MFR_MAX, S.hot, HOT_SPIKES / T_S, MFR_MAX, n_ok))


# --------------------------------------------------------------------------- #
# T11d gating
# --------------------------------------------------------------------------- #
def _copy_tree(src_root, rows, tag):
    dst_root = os.path.join(S.tmp, tag)
    shutil.copytree(src_root, dst_root)
    rows2 = [(f, o.replace(src_root, dst_root), c) for f, o, c in rows]
    tsv = os.path.join(S.tmp, tag + ".tsv")
    with open(tsv, "w") as fh:
        for r in rows2:
            fh.write("\t".join(r) + "\n")
    return dst_root, rows2, tsv


def _edit_fragment(out_dir, fn):
    p = os.path.join(out_dir, "traces_meta.json")
    with open(p) as fh:
        meta = json.load(fh)
    fn(meta)
    with open(p, "w") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)


def t11d():
    import cohort_manifest as CM
    arch_without = os.path.join(S.rows_without[0][1], _archives(S.rows_without[0][1])[0])
    arch_with = os.path.join(S.rows_with[0][1], _archives(S.rows_with[0][1])[0])
    _expect(lambda: CM.assert_archive_matches_manifest(arch_without, S.man_with),
            CM.ManifestError, ["mfr_max"])
    _expect(lambda: CM.assert_archive_matches_manifest(arch_with, S.man_without),
            CM.ManifestError, ["mfr_max"])
    other = dict(S.man_with)
    other["preprocessing"] = dict(S.man_with["preprocessing"], mfr_max=MFR_MAX + 1.0)
    _expect(lambda: CM.assert_archive_matches_manifest(arch_with, other),
            CM.ManifestError, ["mfr_max"])
    got = CM.assert_archive_matches_manifest(arch_with, S.man_with)
    if got.get("mfr_max") != MFR_MAX:
        raise AssertionError("equal values: returned %r" % got)
    # two fragments that differ: value vs value, then value vs absent
    ex2, rows2, tsv2 = _copy_tree(S.ex_with, S.rows_with, "neg_value")
    _edit_fragment(rows2[1][1], lambda m: m.__setitem__("mfr_max", MFR_MAX + 1.0))
    _expect(lambda: CM.build_manifest(S.cfg_with, tsv2, S.flags_with, extract_root=ex2),
            CM.ManifestError, ["mfr_max", "NOT constant"])
    ex3, rows3, tsv3 = _copy_tree(S.ex_with, S.rows_with, "neg_absent")
    _edit_fragment(rows3[1][1], lambda m: m.pop("mfr_max"))
    _expect(lambda: CM.build_manifest(S.cfg_with, tsv3, S.flags_with, extract_root=ex3),
            CM.ManifestError, ["mfr_max", "NOT constant"])
    # fragments without it against a plan with it (flags regenerated from that plan)
    _expect(lambda: CM.build_manifest(S.cfg_with, S.rows_tsv_without(), S.flags_with,
                                      extract_root=S.ex_without),
            CM.ManifestError, ["mfr_max", "configured plan"])
    return ("archive without vs manifest with, the reverse, and %g vs %g each raise; "
            "equal passes; fragments %g vs %g and %g vs absent refuse the manifest; "
            "fragments without vs plan with refuse it"
            % (MFR_MAX, MFR_MAX + 1.0, MFR_MAX, MFR_MAX + 1.0, MFR_MAX))


def _rows_tsv_without():
    tsv = os.path.join(S.tmp, "rows_without_again.tsv")
    with open(tsv, "w") as fh:
        for r in S.rows_without:
            fh.write("\t".join(r) + "\n")
    return tsv


S.rows_tsv_without = _rows_tsv_without


# --------------------------------------------------------------------------- #
# T11e the simulated arm
# --------------------------------------------------------------------------- #
def t11e():
    import cohort_manifest as CM
    from sim_observable import build_pooled_ifr
    dt_w, sg_w, ne_w, rec_w = CM.sim_preprocessing_from_manifest(S.man_with)
    if rec_w.get("mfr_max") != MFR_MAX:
        raise AssertionError("recorded lacks mfr_max: %r" % rec_w)
    dt_o, sg_o, ne_o, rec_o = CM.sim_preprocessing_from_manifest(S.man_without)
    if "mfr_max" in rec_o:
        raise AssertionError("recorded holds mfr_max without it")
    if json.dumps([dt_o, sg_o, ne_o, rec_o], sort_keys=True) != json.dumps(S.sim_old, sort_keys=True):
        raise AssertionError("without mfr_max: %r != the old code's %r"
                             % ([dt_o, sg_o, ne_o, rec_o], S.sim_old))
    # the same manifest with and without the key: the sim row is identical
    m_plus = dict(S.man_without)
    m_plus["preprocessing"] = dict(S.man_without["preprocessing"], mfr_max=MFR_MAX)
    a = CM.sim_preprocessing_from_manifest(S.man_without)
    b = CM.sim_preprocessing_from_manifest(m_plus)
    if a[:3] != b[:3]:
        raise AssertionError("dt, sigma_sm, n_e change with mfr_max: %r %r" % (a[:3], b[:3]))
    rng = np.random.default_rng(5)
    spikes = [np.sort(rng.uniform(0.0, 30.0, int(rng.integers(50, 400))))
              for _ in range(a[2])]
    xa = build_pooled_ifr(spikes, a[2], 30.0, dt=a[0], sigma_sm=a[1])
    xb = build_pooled_ifr(spikes, b[2], 30.0, dt=b[0], sigma_sm=b[1])
    if xa.dtype != xb.dtype or xa.tobytes() != xb.tobytes():
        raise AssertionError("the sim row changes with mfr_max in the manifest")
    return ("recorded holds mfr_max=%g when held; without it (dt, sigma_sm, n_e, recorded) "
            "== the old code's %s; build_pooled_ifr row (%d samples) identical with and "
            "without the key" % (MFR_MAX, json.dumps(S.sim_old[:3]), xa.size))


# --------------------------------------------------------------------------- #
# T11f the cohort class
# --------------------------------------------------------------------------- #
def t11f():
    from cohort_config import CohortConfig, load_cohort
    roots = {"0": ["/a"], "1": ["/b"]}
    c = CohortConfig(class_roots=roots)
    if c.mfr_max is not None:
        raise AssertionError("default mfr_max %r" % c.mfr_max)
    CohortConfig(class_roots=roots, mfr_max=None)
    CohortConfig(class_roots=roots, mfr_threshold=0.1, mfr_max=0.1)
    m1 = _expect(lambda: CohortConfig(class_roots=roots, mfr_threshold=0.1, mfr_max=0.05),
                 ValueError, ["0.05", "0.1"])
    _expect(lambda: CohortConfig(class_roots=roots, mfr_threshold=0.1, mfr_max=float("nan")),
            ValueError, ["nan", "0.1"])
    _expect(lambda: CohortConfig(class_roots=roots, mfr_threshold=0.1, mfr_max=float("inf")),
            ValueError, ["inf", "0.1"])
    c2 = load_cohort(write_config(os.path.join(S.tmp, "cfg_f.json"), S.raw,
                                  os.path.join(S.tmp, "ex_f")))
    if c2.mfr_max is not None:
        raise AssertionError("a config without the key loads mfr_max %r" % c2.mfr_max)
    return ("None accepted (default, and a config without the key); == mfr_threshold "
            "accepted; 0.05 < 0.1, NaN, inf refused naming both values (%s)" % m1[:60])


def main():
    print("smoke_test_mfr_max -- Block 11, the upper rate threshold mfr_max")
    print("-" * 70)
    try:
        setup()
    except Exception as exc:                                  # noqa: BLE001
        traceback.print_exc()
        print("[FAIL] setup %s: %s" % (type(exc).__name__, exc))
        print("0 of 6 checks pass")
        return 1
    for nm, fn in (("T11a", t11a), ("T11b", t11b), ("T11c", t11c),
                   ("T11d", t11d), ("T11e", t11e), ("T11f", t11f)):
        check(nm, fn)
    shutil.rmtree(S.tmp, ignore_errors=True)
    print("-" * 70)
    n_ok = sum(1 for r in _RESULTS if r)
    print("%d of %d checks pass" % (n_ok, len(_RESULTS)))
    return 0 if n_ok == len(_RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
