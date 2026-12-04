# SPEC -- Sbi-extractor (sbi-export): core export path

Single source of truth for what the code must do. The code follows this file;
when the two disagree, fix whichever is wrong and record why in the decision
log. The integration tester reads only the repository, so every constraint the
code must satisfy is stated here, including those that come from decisions.

Notation rules: every symbol is defined at first use; a conditional quantity
keeps its conditioning every time it appears; quantifiers ("for each fixed k")
are stated explicitly.

For code that already exists, this file is drafted from the code and then
confirmed by the author. Every entry drafted from the code says
`Confirmed: inferred` until the author has checked it against what was
intended; anything else stated outside the block entries that is still
unconfirmed is marked `(inferred)` where it appears.

This draft was written on 2026-10-06 from README.md and the docstrings of the
covered files, at commit a8e9a4399808fa6c8e6508e83bbbfeda0bd1217b
(branch feat/real-arm-parity).

Last reviewed at commit: a8e9a4399808fa6c8e6508e83bbbfeda0bd1217b

## 0. Coverage

Paths this spec covers:

- `sim_observable.py`
- `sbi_labels.py`
- `dsn_frozen.py`
- `dsn_tree.py`
- `export_embeddings.py`
- `example_export.py`
- `export_windows/` (added 2026-10-09 and 2026-10-10: the Giulia window bank,
  B5.1-B5.5 -- Block 6 the plan step, Block 7 the simulated bank's rows,
  shards, array and gate, with its launcher and job scripts, Block 8 the real
  bank)

- Blocks 9 and 10 (2026-11-17; SBI D-148 (4), (5)): `export_windows/
  cohort_map.py`, `export_windows/smoke_test_cohort_map.py`,
  `export_windows/smoke_test_partial_topologies.py`, and the changes they
  make to `bank_real.py`, `bank_plan_load.py`, `bank_plan.py`,
  `bank_export.py`, `bank_plan_model.py`; the profile keys `cohort_map` and
  `drop_partial_topologies` (`bank_plan_config.py`, `profiles/giulia.json`,
  `bank_plan_fixture.py`)

Everything else in the repository is not specified yet and is out of scope for
the tester: the cohort and real-data modules, dataset profiling, the preflight
scripts, the extractor, raster and sim_reextract folders, and the shell
launchers outside `export_windows/`. The existing smoke test
smoke_test_sbi_export.py exercises the covered files of Blocks 1-5;
`export_windows/smoke_test_bank_plan.py` exercises Block 6 and
`export_windows/smoke_test_bank_export.py` Blocks 7 and 8;
`smoke_test_topology_axes.py` exercises the 2026-10-29 additions to Block 2
(the topology axis `stoa_gate_p`, D-107) and the known axes that
`preflight_label_axes.py` (out of coverage) now takes from `sbi_labels`.
Blocks 6-8 call
`sim_reextract/sim_reextract_plan.py`, `cohort_manifest.py` and
`real_source.py` (all out of coverage) for their contract, seed, manifest and
real-trace helpers, and the Simulation-Based-Inference repository's
`hpc/joint/stage1/latent_bank.py` for the bank's shard format; they rely on
them as libraries and do not specify them.

Amended 2026-10-29 for a second data set of the bank, the LindDUP
subproject (decisions D-104..D-109 of the project's log v1.90): Block 2
places the astrocyte contact-gate probability `stoa_gate_p` in the topology
block with its prior box from the campaign's job_args (D-107); Blocks 6 and
7 read its value from the raw iteration files (D-107) and give a campaign
name without `_v<N>` the batch number 0 (D-108). Every amendment of that day
is marked "(amended 2026-10-29 ...)" or "Added 2026-10-29" where it stands.

Amended 2026-10-29 (b) (D-113, the pipeline's job protocol for every job it
submits, whatever the data set): `env.sh`'s `sbix_pipeline_v` and the job
scripts' protocol branch are covered where they stand in `export_windows/`
(Block 7.4); the same branch in `extractor/run_extractor_array_mea.pbs`,
`extractor/run_cohort_manifest.pbs` and `sim_reextract/
run_sim_reextract_gate.pbs`, the new `sim_reextract/run_mea_task.pbs`, the
launchers `extractor/launch_stage_d.sh` and `sim_reextract/
launch_sim_reextract.sh`, and D-112's `sim_reextract_plan.py --quiet-hours`
stay out of coverage: their own suites test them
(`extractor/smoke_test_stage_d_jobs.py` J9 and J9b,
`sim_reextract/smoke_test_sim_reextract.py` D1-D5). The protocol itself,
`hpc/pipeline/jobs/stage_job.sh`, is the Simulation-Based-Inference
repository's (its SPEC, block 7 (g)); the suites find it through
SBI_HPC_DIR, a checkout at or after D-113.

## 1. Scientific goal

Produce the training pairs (z, theta_A) for the amortized neural posterior
estimator (NPE). For each simulation of the Astro-Neuron-Network simulator
that has been through its virtual-MEA pipeline:

1. build the pooled observable x from the DETECTED spikes (not the simulator's
   ground-truth spikes, so that the simulated and real arms both contain the
   detection stage);
2. embed it with the frozen Deep Summary Network, z = h_psi(x);
3. pair z with the label theta_A of the parameters that generated the
   simulation.

Real recordings go through the same export function with theta_A = None.

Deliverables, per shard: a Parquet table `sbi_<campaign_id>_<shard>.parquet`
with one row per window, and a JSON sidecar `sbi_<campaign_id>_<shard>.json`.
Consumer: NPE training, after shards are pooled (pooling is outside this
repository).

### 1.1 The Giulia window bank (Block 6, added 2026-10-09)

A second consumer. The joint DSN+NPE stack of the Simulation-Based-Inference
repository (`hpc/joint/`), arm A1, trains on a Stage 1 bank: files
`shard_%04d.npz` with a JSON sidecar in that repository's `latent_bank`
contract, one row per window holding the window x itself (not an embedding z)
and its label theta. The bank is built from the Giulia project's re-detected
simulations (the record `mea_out_giulia_v2/REEXTRACTION_RECORD.json`, written
by `sim_reextract/`) and, in a later real mode, from the Giulia cohort's
archives. The steps are B5.1-B5.5 of the project's work plan. Block 6 is B5.1,
the plan step. It reads everything the bank will be built from, checks it,
estimates what the bank will cost, and writes one file,
`export_windows/<work>/bank_plan.json`, and a printed report. It writes no
shard and changes nothing it reads. Consumers: the user (go / stop), and the
bank's next steps, which read the plan.

Block 7 is B5.2-B5.4: from the plan, one PBS array element per task builds
every simulation's row (the window, its rate and the floor, the label in the
unit box), writes the task's kept rows as shards with their sidecars, and a
completion marker; a gate job then checks every task against the plan and
only then writes `BANK_RECORD.json`, the bank's record. Block 8 is B5.5: the
real bank, the Giulia cohort's 288 windows in one shard. Consumers: arm A1 of
`run_joint_arms.py` (glob of the shards), after B6 gives the runner a prior
for these banks (outside this repository: the runner today reads a
`latent_spec` of the bench's kind only).

## 2. Mathematical formulation

### 2.1 Observable x (Block 1)

For one simulation or recording, let n_e be the number of member electrodes and,
for each electrode e in {1, ..., n_e}, let S_e be the set of detected spike
times [s]. Given the duration T [s], the bin width Delta_t [s] and the
smoothing width sigma_sm [s], define

    K      = floor(T / Delta_t)
    I_k    = [k Delta_t, (k + 1) Delta_t)                     for each k in {0, ..., K - 1}
    C[k]   = sum_{e=1}^{n_e} | S_e intersect I_k |            for each k in {0, ..., K - 1}
    R~[k]  = max(0, (g_{sigma_sm / Delta_t} * C)[k])          for each k in {0, ..., K - 1}
    x[k]   = R~[k] / n_e                                      for each k in {0, ..., K - 1}

where g_s * C is scipy.ndimage.gaussian_filter1d(C, sigma = s) with scipy's
default boundary mode ("reflect") and truncation (4 sigma), and x is stored as
float32 (R~ is cast to float32 before the division by n_e, then the quotient is
cast to float32 again).

- One implementation for both arms. The export path computes C and R~ by
  calling compute_ifr_trace in <SBI_HPC_DIR>/dsn/generate_burst_data.py, the
  same function the real-arm extractor calls, and then divides by n_e in the
  same order the extractor does. A second copy of the recipe is not allowed
  (parity contract, EXTRACTOR_USAGE.md S4/S6).
- x is a per-electrode MEAN. Pooling as a sum over electrodes is wrong by a
  factor of n_e.
- n_e counts MEMBER electrodes, silent ones included: n_e = 9 for both the
  3 x 3 simulated probe and a real subregion (electrodes_per_subset = 9).
- T is the requested duration (the campaign's --simtime launch flag in
  job_args.json), never a duration inferred from the spikes.
- Units of x: spikes per bin per electrode. Multiply by fs_ifr = 1 / Delta_t
  for Hz.
- A spike at exactly t = K Delta_t, the right end of the grid, is outside the
  contract: counting it in the last bin or discarding it are both acceptable,
  and no test may depend on it. (confirmed by the author, 2026-10-06)
- Count conservation: for each spike train with no spike at exactly
  t = K Delta_t,

      n_e * sum_{k=0}^{K-1} x[k] = sum_{e=1}^{n_e} | S_e intersect [0, K Delta_t) |

  up to float32 rounding (relative tolerance 1e-6). The smoothing
  redistributes counts between bins but neither creates nor loses them.
  (confirmed by the author, 2026-10-06)

Windows. With W the window length in samples, W = round(T_win / Delta_t) (T_win,
Delta_t and sigma_sm are read from the encoder checkpoint), and a stride S
(default S = W, disjoint windows), window i covers samples
x[i S], ..., x[i S + W - 1] for each i in {0, ..., n_win - 1}, where

    n_win = floor((K - W) / S) + 1   if K >= W,      n_win = 0   if K < W.

This is MEAWindowDataset's index rule. Burn-in trim (Block 5): when
trim_head_s > 0, the first n_trim = round(trim_head_s / Delta_t) samples are
removed AFTER x is built on the full [0, T] grid and BEFORE windowing.

### 2.2 Label theta_A and prior box B (Block 2)

The simulator registry has n axes with natural bounds [lo_j, hi_j] for each
j in {0, ..., n - 1}. The set of log axes is

    L = { j : lo_j > 0  and  hi_j > 0  and  log10(hi_j / lo_j) >= 1 }      (rule 1)

derived from the registry bounds at run time, never from a hard-coded list.
The threshold is decided robustly to floating-point rounding: bounds that
span exactly one decade in exact arithmetic are in L even when the computed
log10(hi_j / lo_j) falls just below 1, i.e. the computed test is
log10(hi_j / lo_j) >= 1 - 1e-12. (confirmed by the author, 2026-10-06)
The inference coordinate of axis j, for each j, is

    theta_j = ln(vartheta_j)   if j in L,      theta_j = vartheta_j   otherwise,

with vartheta_j the natural value and ln the natural logarithm (never log10).
The same rule must hold where theta is written (the simulator) and where it
is read back (this repository), since the stored theta is sliced, never
re-transformed.

The label of one simulation is

    theta_A = ( (theta_j) for j in A , (eta_a) for a in Tau )

where A is the ordered list of active registry indices (from the campaign's
manifest.json) and Tau is the ordered list of topology axes, a subset of
(conn_prob, p0_conn, d0_conn, beta_conn, stoa_gate_p) (`sbi_labels.
KNOWN_TOPOLOGY_AXES`; stoa_gate_p amended 2026-10-29, D-107) fixed by the
frozen label_axes.json; without a freeze, Tau is the legacy block
(conn_prob, p0_conn, d0_conn, beta_conn). The topology values eta_a are
always LINEAR and in natural units: rule 1 is never applied to them (p0_conn
has bounds [0.1, 1.0], exactly one decade, and would otherwise be
misclassified). So p = |A| + |Tau|.

stoa_gate_p (amended 2026-10-29, D-107) is the astrocyte contact-gate
probability of the MEAMA campaigns (ANN `MEAMA/launch_MEAMA.sh`, Full mode):
for each task t and each topology k of t, one value g(t, k) is drawn from the
uniform distribution on [g_lo(t), g_hi(t)], with g_lo(t) and g_hi(t) the
task's job_args.json keys `stoa_gate_lo` and `stoa_gate_hi` (natural units,
dimensionless), and every iteration i of topology k is simulated with
g(t, k): the value is constant within a topology by construction (it is drawn
in the sweep's outer topology loop, ANN `smoke_test_stoa_gate.py` T3, T5).

The prior box B in R^{p x 2}: for an active axis j, [ln lo_j, ln hi_j] if
j in L and [lo_j, hi_j] otherwise; for a topology axis, its natural bounds
looked up BY NAME (conn_prob from the campaign's --conn_prob_lo/--conn_prob_hi,
default (0.1, 0.6); p0_conn, d0_conn, beta_conn from the campaign's kernel
bounds, default the registry's; stoa_gate_p from [g_lo(t), g_hi(t)], which
must be present and finite in job_args.json whenever stoa_gate_p is in Tau
(`sbi_labels.JOB_ARGS_TOPOLOGY_BOUNDS` maps the axis to its two keys;
amended 2026-10-29, D-107)). Every row of B must have hi > lo (assertion
A3); the frozen axes DeltaT, VT and gL have lo = hi and can never be active.

Where the topology values are stored: the G2 tools copy conn_prob into each
mea_iter file (`sbi_labels.DETECTION_TOPOLOGY_AXES` = (conn_prob,)); every
other topology value exists only in the raw iteration file
`<campaign_dir>/topo_<k>/iter_<i>.npz` (amended 2026-10-29, D-107).

The stored theta in each mea_iter npz is ALREADY in inference coordinates and
is sliced, never re-transformed. When the natural vector params is available,
assertion A6 checks, for each j in A, theta_j = ln(params_j) if j in L and
theta_j = params_j otherwise (relative tolerance 1e-8, absolute 1e-10).

Current registry values (2026-10, read from the simulator, NOT invariants):
n = 36, |L| = 26, |A| = 23 (18 ln, 5 linear), p = 27 with the 4-axis topology
block.

### 2.3 Encoder (Block 3)

For each window x_i, for each i in {0, ..., N - 1}:

    zraw_i = output of model.head.proj (the head's final nn.Linear) for input x_i
    z_i    = zraw_i / ||zraw_i||_2        (when the checkpoint has l2_normalize)

so z_i lies on the unit sphere S^{E-1} in R^E. E, the in-channel count C_in,
l2_normalize, window_s = T_win, w_size = Delta_t and gaussian_window = sigma_sm
are read from the checkpoint's embedded config, never from module defaults;
W = round(window_s / w_size); fs_ifr = 1 / w_size.

### 2.4 Export (Block 4)

Every record (one trace, its label and its provenance) is cut into windows
(section 2.1); every window becomes one Parquet row that inherits the record's
theta_A and provenance plus its own window_idx in {0, ..., n_win - 1}. Rows
keep record order and window order.

### 2.5 The bank plan (Block 6)

The numbers quoted in this section and in 2.6 (p = 23, n_e = 1, T = 180 s,
W = 18000, B_ON = [0.01, 3.0], 18 spikes) are the Giulia profile's (D-041,
D-043, D-074, D-075). The rules hold for any profile: a second data set
(LindDUP, D-104) sets its own expected_p, topology_axes, t_win_s, n_e,
on_declared_box and floor in its profile, and every rule below reads them
from there (amended 2026-10-29).

Objects. Let Tasks be the set of tasks the record lists (each a campaign and
sweep pair). For each task t in Tasks:

- c(t), its label contract: the values of `JOB_ARGS_FIELDS` and
  `MANIFEST_FIELDS` of `sim_reextract_plan.py`, read by
  `sim_reextract_plan.task_contract` from the task's `job_args.json` and
  `manifest.json`; kappa(t) = `sim_reextract_plan.contract_signature(c(t))`.
- s(t), its seed values: `sim_reextract_plan.task_seed` (the `job_args.json`
  keys whose name contains "seed"; `seed_master` dropped where
  `_resolved_seed_master` is recorded).
- b(t) = [lo(t), hi(t)], natural units: the row of `param_bounds` at the index
  of `O_N` in `param_names`.
- Top(t): the topology indices k such that the folder `topo_<k>` of the task's
  output folder (the record's `out_dir`) holds at least one
  `mea_iter_<i>.npz`; for each k in Top(t), Iter(t, k) is the set of their
  iteration indices i and n(t, k) = |Iter(t, k)|.
- E(t): the topology indices k such that the output folder holds a folder
  `topo_<k>` with no `mea_iter_<i>.npz` -- topologies without simulations. For
  each k in E(t), the raw task's folder of the same name must exist and hold
  no `iter_<i>.npz` (`sim_reextract_plan.ITER_RE`): the topology is empty in
  the simulation itself, not at detection. A topology in E(t) gives no row and
  no donor.
- The record's `n_topos` counts every `topo_*` folder of the raw task, empty
  ones included (`sim_reextract_plan.scan_task`; the G2 gate requires an output
  folder for each), so for each t the record's `n_topos` must equal
  |Top(t)| + |E(t)| and its `n_iters` must equal sum_{k in Top(t)} n(t, k).
  [corrected 2026-10-12: this rule read "`n_topos` must equal |Top(t)|". The
  first plan on davinci refused `campaign_cadex_hhgap_v1/sweep_cfd_task0000`
  with "69 topologies and 66240 detection files ..., the record says 70 and
  66240": one topology folder of that task is empty in the raw task and in its
  detections.]

Contract rule (D-074). For every field f other than `param_bounds`, c_f(t)
takes one value over Tasks. For `param_bounds`, every row other than O_N's
takes one value over Tasks, and for each t, b(t) lies inside the declared box
B_ON = [0.01, 3.0] (D-074, D-078): 0.01 <= lo(t) and hi(t) <= 3.0.
`manifest_version` is reported, never compared. Any other difference refuses
the plan, naming the field (and the row) and the tasks.

Label columns. p = 23: the 22 axes of the single `active_indices`, in that
order, then the freeze's topology block `conn_prob` (D-016 as applied by G3).
Coordinates and boxes come from `sbi_labels.build_label_spec` on
`sbi_labels.registry_from_manifest(load_registry(sim_dir), manifest)`, with
`conn_prob_bounds` = (conn_prob_lo, conn_prob_hi) from `job_args.json`. The
declared box bounds_theta in R^{23 x 2} is that spec's box with the O_N row
replaced by [ln 0.01, ln 3.0] = [-4.605170, 1.098612] (D-074).

(amended 2026-10-29, D-107) In general p = expected_p of the profile, the
axes of the single `active_indices` followed by the freeze's topology block
Tau in its order (LindDUP: the campaign's active axes, 32 under the
`tripartite` sweep group, then conn_prob and stoa_gate_p, p = 34). For each
axis a of Tau in `sbi_labels.JOB_ARGS_TOPOLOGY_BOUNDS` (stoa_gate_p), the
task's bounds (job_args[lo key of a], job_args[hi key of a]) are passed to
`build_label_spec` as `topology_bounds`; they are read from the task's
job_args.json beside its contract c(t), not inside it: c(t) and kappa(t) are
unchanged, so the records of C8 and G2 keep their signatures. A task whose
job_args.json lacks one of those keys, or holds a value that is not a finite
number, refuses the plan naming the task and the key; tasks whose gate boxes
differ refuse it through the label-bounds rule (every column but O_N's takes
one box over Tasks, `label_columns`).

Topology values from the raw files (amended 2026-10-29, D-107). Let Tau_raw
be the axes of Tau in `sbi_labels.JOB_ARGS_TOPOLOGY_BOUNDS` (stoa_gate_p; the
Weibull kernel axes are not among them, so a bank whose Tau holds one is
refused at its first row, as before). For each task t, each k in Top(t) and
each a in Tau_raw, with i_first = min Iter(t, k) and i_last = max Iter(t, k):
the raw files `<campaign_dir>/topo_<k>/iter_<i_first>.npz` and
`iter_<i_last>.npz` must each hold a finite scalar a, and the two values must
be equal (float64 equality, no tolerance: one draw copied into both files);
that value is eta_a(t, k), the topology value of every row (k, i) of t. The
plan checks it at every topology it samples, a third time at the sampled
iteration i* (equal again); the export reads i_first and i_last once per
topology of the task. Any absence or difference refuses, naming the task,
the topology and the values.

Twins and donors (D-070, D-076). Tasks are grouped by s(t). A group of two
tasks with different kappa is a twin pair. For each t and each k in Top(t),
the donor of (t, k) is the position, in sorted order, of the key
(canonical JSON of s(t), k) among the distinct keys of the record: for each
fixed k, the tasks of one seed group share the donor of topology k (D-076).
Every iteration of (t, k) carries that donor. D is the number of distinct
keys.

Twin check (reported, never refused; it does not change the donor rule). For
each twin pair (t, t') and each k in Top(t) intersect Top(t'), at the sampled
iteration: is `conn_prob` equal on both sides (float64 equality), and is
`seed_run` equal at the same iteration index.

Sample (D-080). For each donor key (seed group g, topology k), one iteration
index i* is drawn uniformly from the intersection of Iter(t, k) over the tasks
t of g that have k, with `numpy.random.default_rng(numpy.random.SeedSequence(
[sample_seed, crc32(key)]))`; when that intersection is empty, each task draws
from its own Iter(t, k) with the key (task name, k), and its seed_run
comparison is reported as not comparable. [proposed, Q6] For each sampled
(t, k, i*) the block reads `mea_iter_<i*>.npz` and the raw `iter_<i*>.npz` of
the same topology; their `conn_prob` and `seed_run` must agree.

The window and the floor (D-041, D-043, D-044, D-075). With T the single
`simtime` [s] of the contract, Delta_t and sigma_sm the frozen cohort
manifest's `w_size` and `gaussian_window` [s], and n_e the number of rows of
`electrode_centers` (must be 1, D-043):

    x  = build_pooled_ifr([det_t[det_ch == e] for e in 0..n_e-1], n_e, T, Delta_t, sigma_sm)
    K  = floor(T / Delta_t),  which must equal W = round(t_win_s / Delta_t) = 18000
    r  = (1 / K) * sum_{k=0}^{K-1} x[k] / Delta_t          [Hz], float64 sum of the float32 x
    kept  iff  r >= floor_hz * (1 - floor_rtol)            (floor_hz = 0.1 Hz, D-075)

with N the number of detections in [0, K Delta_t). By count conservation
(section 2.1), r = N / (K Delta_t) up to float32 rounding, so the floor reads
"at least 18 detected spikes in [0, 180) s"; floor_rtol = 1e-6 keeps a window
of exactly 18 spikes on the kept side despite that rounding. [proposed, Q7]

Estimates (D-080; printed and recorded, never acted on). Over the sampled
topologies, the kept share

    p_hat = sum_{(t,k)} n(t, k) * kept(t, k, i*) / sum_{(t,k)} n(t, k)

(each draw stands for its topology's n(t, k) rows), with a 95% percentile
bootstrap interval over donors: the sampled topologies are grouped by their
donor (the twins' matched topologies form one group, D-076), a resample draws
D groups with replacement (`numpy.random.default_rng(bootstrap_seed)`,
bootstrap_resamples resamples), and each resample's share is
sum n * kept / sum n over the topologies of the drawn groups, a group drawn
twice counted twice. [proposed, Q8; revised 2026-10-10 from "over
topologies": resampling topologies would treat the two sides of a twin pair
as independent draws] Bytes per kept row b_hat: the size of one
`numpy.savez_compressed` file holding the kept sampled windows as one float32
array of shape (m, W), divided by m; it counts x only (the other row arrays
add a few hundred bytes against 72,000 raw). Projected bank size:
p_hat * N_rows * b_hat, beside the raw N_rows * W * 4 B, with
N_rows = sum_t n_iters(t). Free space: `shutil.disk_usage` of the nearest
existing ancestor of bank_root, and the text printed by
`lfs quota -u <user> <mount>` where that command exists (timeout 30 s);
neither can refuse the plan.

Noise key. Every sampled simulation must carry seed_run >= 0: the bank's
realisation_id is the seed_run (section 2.6; D-072: the noise key from G2
on), and the sweep's paired mode writes -1. A sampled seed_run < 0 refuses
the plan, so that the array never meets it first.

The label in the unit box (D-074, D-078). For each simulation, theta_A in
R^p is assembled by `sbi_labels.assemble_theta_A` from the task's own label
spec (its manifest's boxes and coordinates, with the A6 check against the
file's params), and mapped into the unit box of the declared bounds: for each
column j in {0, ..., p - 1},

    u_j = (theta_A,j - lo_j) / (hi_j - lo_j),   [lo_j, hi_j] = row j of bounds_theta.

A u_j outside [-1e-12, 1 + 1e-12] (UNIT_TOL, float64 roundoff of a bound
written and re-read), or not finite, raises and names the column; within that
tolerance u_j is clipped to [0, 1] and counted as snapped. Since every task's
own O_N box lies inside the declared one, a correct label never raises; a v1
task's ln O_N lies in [ln 0.03, ln 3], i.e. u in [ln 3 / ln 300, 1] =
[0.19261, 1].

Shard layout (B5.3). For each task t, in record order, its simulations are
the pairs (k, i), k in Top(t) ascending and, for each k, i in Iter(t, k)
ascending; positions_sha256(t) is the sha256 of their canonical JSON
[[k, [i, ...]], ...]. With R = rows_per_shard, they are cut into
c(t) = max(1, ceil(n_iters(t) / R)) contiguous chunks whose sizes differ by
at most one (the first n_iters(t) mod c(t) chunks one larger), and the chunks
of all tasks are numbered 0, 1, ... in task order: the shard index. A chunk
becomes the file `shard_%04d.npz` (with `shard_%04d.json`) when the floor
keeps at least one of its rows, and no file otherwise.

### 2.6 The banks' rows (Blocks 7 and 8)

Simulated bank. For each task t (its index n_t in the record), each chunk of
t and each position (k, i) of the chunk, the row of section 2.5 (window x,
rate r, kept, u) is built from `<out_dir>/topo_<k>/mea_iter_<i>.npz`; the
kept rows, in position order, are the chunk's shard:

    x               (W,)  float32  the window, spikes per bin per electrode
    theta           (p,)  float32  u, the label in the unit box
    cls             -1             no class on the simulated arm
    nu              (5,)  zeros    no nuisance model on simulations
    realisation_id  uint64         the file's seed_run (its noise key, D-072)
    donor           int64          the donor of (t, k) (D-076)
    well            int64          n_t
    batch           int64          the campaign version v(t): the integer N of
                                   the campaign name's suffix _vN (1, 2, 5);
                                   0 for a name without that suffix (amended
                                   2026-10-29, D-108)
    subregion       0              one virtual electrode (D-043)
    window_idx      int64          i, the simulation's iteration index
    contaminated    False

Every id is bank-global, so concatenating shards needs no offsets. Within a
task, (donor, window_idx) is unique; across the two sides of a twin pair it
repeats (same donor, same iteration index: two simulations of one network,
D-070, D-076), and (well, donor, window_idx) is unique bank-wide.

The batch rule (amended 2026-10-29, D-108). For a campaign name c, v(c) = N
when c ends in `_v<N>` (N the decimal digits of that suffix) and v(c) = 0
otherwise; every task takes the v of its campaign. The plan prints each
campaign's batch, and refuses a record in which two different campaign names
have one batch number (two unversioned campaigns, or `x_v1` and `y_v1`):
the column would no longer tell them apart. Before 2026-10-29 a name
without the suffix refused the plan.

The sidecar (`latent_bank.build_sidecar`), one contract for the whole bank:
param_names = the p label names; bounds_theta = the declared bounds (each
axis in its physical coordinate: ln for O_N, linear for the others);
coord = "unit_box" (theta holds u, not theta_A); fs = 1 / Delta_t;
w_size = Delta_t; T_win = 180 s; W; scale_convention = "per_electrode_mean";
latent_spec = {kind "campaign", the label names, physical coordinates and
units, the map theta = (theta_physical - lo) / (hi - lo), the prior "uniform
on the unit box (D-078)", O_N's axis and declared box, the topology axes,
n_windows_per_trace 1, T_win, fs, n_e, the floor and its tolerance, the
digests of the label freeze and of the cohort manifest};
nuisance_spec = {kind "none", the Stage 1 components}; realisation_spec =
{kind "simulator_seed_run"}; gap_spec = {kind "none"}; generator_sha256 = the
record's sha256; theta_withheld = false; arm = "S". The provenance (outside
the digest): the plan's sha256, the task, its index and its own O_N box
(D-078: a correction can be added later without re-exporting), the shard
index and positions, the counts, the versions, host and time.

One folder, one plan. A task refuses to write into a bank_root whose task
markers or BANK_RECORD.json carry another plan's digest, and refuses when a
shard file is present for a chunk of its own that keeps no row. A task whose
marker is complete for this plan (same digest, every file's sha256
unchanged) is not re-run.

The gate (B5.4) writes `BANK_RECORD.json` only when, for every task of the
plan: its marker is this plan's; its chunks are the plan's; read = n_iters
and kept + dropped = read; every listed file has the sha256 its marker
recorded (re-hashed) and the contract digest the plan implies; inside each
shard (the small arrays) rows = kept, well = n_t, batch = v(t), donors among
the task's, subregion 0, cls -1, window_idx >= 0, (donor, window_idx) unique
within the task; and no shard file exists that the plan does not name, nor
one for a chunk whose marker says it keeps no row.

Real bank (B5.5). For each well w of the frozen cohort manifest, in its order
(index n_w): its class c(w), the index in `classes` of the first component of
its `out_dir`; its root b(w), the index of the second component among the
sorted distinct second components; for each subregion s in
{0, ..., n_subsets_per_well - 1}, the trace y_s in R^K
(`real_source.read_real_trace`, checked against fs = 1 / Delta_t;
K = round(T_rec / Delta_t) when the manifest gives T_rec) is cut into the
windows [j W, (j + 1) W) for j in {0, ..., floor((K - W) / W)} (D-056; none
when K < W). Each window is one row: x = the slice, float32, unchanged;
theta with zero columns, shape (n, 0); cls = c(w); nu zeros;
realisation_id = donor = well = n_w (a culture is the unit never split);
batch = b(w); subregion = s; window_idx = j; contaminated False.
[amended 2026-11-17, Block 9: with a cohort map, donor = the map's donor id
of w and a well the map excludes gives no row; every row also carries
rep_group, the map's pairing group id (without a map rep_group = donor =
well); realisation_id and well stay n_w.] Windows
whose mean rate is below the simulated bank's floor are kept and counted per
class (D-075, Implies (3)). The sidecar: param_names [], bounds_theta [],
coord "unit_box", the same window fields, latent_spec {kind
"campaign_real", the classes and roots, the floor of the simulated bank,
the manifest's digest}, realisation_spec {kind "recording"},
generator_sha256 = the cohort manifest's sha256, arm "R". On the Giulia
cohort (16 wells, D-055; 300 s and 600 s traces, D-040) the counts are 72,
108 and 108 windows, 288 in all (D-056). A folder that already holds
`shard_0000.npz` is refused: a written bank is never overwritten.

## 3. Data contracts

| Item | Source / format | Shape and axis order | dtype | Units | Conventions |
|---|---|---|---|---|---|
| detection times | `<mea_out>/topo_<k>/mea_iter_<n>.npz`, key det_t | (n_det,) | float64 | s | detected spikes (band-pass + Quiroga threshold) |
| detection channels | same file, key det_ch | (n_det,) | int64 | - | electrode index in {0, ..., n_e - 1} (inferred) |
| electrode_centers | same file | (n_e, ...) | float | um | n_e = number of rows |
| theta | same file, key theta | (n,) | float64 | inference coordinates | registry order |
| params (optional) | same file, key params | (n,) | float64 | natural units | registry order; enables A6 |
| topo_idx, iter_idx, seed_run | same file (or file names) | scalars | int | - | (topo_idx, iter_idx) is a unique key |
| topology values | `<campaign>/topo_<k>/iter_<n>.npz`, keys conn_prob, p0_conn, d0_conn, beta_conn | scalars | float | natural | NOT present in mea_iter files; joined on (topo_idx, iter_idx) |
| manifest | `<campaign>/manifest.json` | - | - | - | active_indices, sweep_group, optionally param_bounds |
| launch flags | `<campaign>/job_args.json` | - | - | s | simtime is T; conn_prob_lo, conn_prob_hi |
| checkpoint | `.pt` written by the DSN tree's checkpoint.save_checkpoint | - | - | - | config embedded; identity = SHA-256 of the file |
| observable x | in memory | (K,) | float32 | spikes / bin / electrode | sample k covers I_k |
| Parquet shard | out_stem + ".parquet" | one row per window | see Block 4 | - | snappy compression |
| sidecar | out_stem + ".json" | - | - | - | see Block 4 |
| record (Block 6) | `<out_root>/REEXTRACTION_RECORD.json` + `.sha256` (`<hex>  <name>`), by `sim_reextract_gate.py` | JSON | - | - | `tasks`: campaign, sweep, campaign_dir (the raw sweep folder), out_dir (its detections), n_topos (every `topo_*` folder of the raw task, empty ones included: `sim_reextract_plan.scan_task`), n_iters, contract_sig; `counts`; `replays`; `contract` |
| detections at the G2 tools (Block 6) | `<out_dir>/topo_<k>/mea_iter_<i>.npz`, ANN `d0ced88` `process_campaign.py:274-293` | det_t (n_det,); det_ch (n_det,); electrode_centers (n_e, 2); scalars conn_prob, seed_run, topo_idx, iter_idx | float32; int32; float32; float64, int64, int32, int32 | s; -; um; -, -, -, - | det_ch is 0-based; conn_prob is copied from the raw file (NaN when absent); the npz `simtime` is ceil(last spike), never T |
| raw iteration (Block 6) | `<campaign_dir>/topo_<k>/iter_<i>.npz`, ANN `HPC_main_sweep.py:1158-1173` | scalars conn_prob (flat rule), seed_run, topo_idx; stoa_gate_p in the MEAMA campaigns (Full mode; absent otherwise, ANN `smoke_test_stoa_gate.py` T4; amended 2026-10-29, D-107) | float64, int64, int32; float64 | -; - (a probability in [0, 1]) | seed_run is -1 in paired noise mode; stoa_gate_p is one value per topology |
| launch flags of a MEAMA task (Blocks 6, 7) | `<campaign_dir>/job_args.json`, keys stoa_gate_lo, stoa_gate_hi | scalars | float | - | the prior box of stoa_gate_p; read beside the contract, not in it (amended 2026-10-29, D-107) |
| label freeze (Block 6) | `artifacts/label_axes_giulia_hhgap.json` + `.sha256`, by `preflight_label_axes.py --out` | JSON | - | - | topology_axes must equal the profile's: ["conn_prob"] for Giulia; ["conn_prob", "stoa_gate_p"] for LindDUP (amended 2026-10-29, D-107) |
| frozen cohort manifest (Block 6) | `artifacts/cohort_manifest_giulia/cohort_manifest.json` + `.sha256`, read by `cohort_manifest.read_manifest` | JSON | - | s | `sim_preprocessing_from_manifest` gives Delta_t, sigma_sm, electrodes_per_subset |
| bank plan (Block 6) | `export_windows/<work>/bank_plan.json` + `.sha256` (gitignored, D-079) | JSON | - | - | see Block 6.5 |
| simulated shard (Block 7) | `<bank_root>/shard_%04d.npz`, `latent_bank.write_shard` | the row arrays of section 2.6, n rows | x float32, theta float32, cls int64, nu float32, realisation_id uint64, the other ids int64, contaminated bool | x spikes / bin / electrode; theta unit box | `latent_bank.ROW_ARRAYS`, a closed set [2026-11-17: the real shard of Block 8 also carries `rep_group` int64, one of `latent_bank.OPTIONAL_ROW_ARRAYS` (SBI 88c32e5); Block 9] |
| shard sidecar (Blocks 7, 8) | `<bank_root>/shard_%04d.json` | canonical JSON | - | fs Hz; w_size, T_win s | the contract fields of `latent_bank.CONTRACT_FIELDS`, `contract_digest`, `provenance` |
| task marker (Block 7) | `<bank_root>/tasks/task_%04d.json` | JSON | - | - | plan_sha256; per chunk: shard, start, stop, read, kept, dropped_floor, snapped, rate min / max, file and json with their sha256, contract_digest; totals; host, python, numpy |
| bank record (Block 7) | `<bank_root>/BANK_RECORD.json` + `.sha256`, by the gate | JSON | - | bytes | plan and its digest, the inputs' digests, the contract digest, the label, the window, counts, per task its totals and files, environment |
| real archive (Block 8) | `<extract_root>/<out_dir>/trace_subregion_%02d.npz`, read by `real_source.read_real_trace` | ifr_trace (K,) | float32 | spikes / bin / electrode | fs_ifr = 1 / Delta_t; T_rec s |
| real shard (Block 8) | `<real_bank_root>/shard_0000.npz` + `.json` | the row arrays of section 2.6; theta (n, 0) | as the simulated shard | as above | arm "R" |

## 4. Global conventions

- Units used internally: seconds and Hz; natural log for ln axes.
- Floating-point precision: x, z, zraw float32; theta_A and B float64.
- Randomness: the export path is deterministic given its inputs. The
  synthetic demo draws from numpy.random.default_rng(0).
- No silent defaults for the observable: Delta_t, sigma_sm, T_win and E come
  from the checkpoint (or, under Stage C, the cohort manifest). The library
  defaults 0.02 s / 0.04 s are not a cohort's values.
- Failures raise. Nothing is silently clipped, repaired or dropped; a trace too
  short for one window is counted and reported, never silently skipped.
- Binding decisions visible in the code (inferred; the decision log itself is
  not in this repository, see open question Q5):
  - 2026-09-19, migration step 4b: one IFR function for both arms
    (compute_ifr_trace in the DSN tree).
  - 2026-09-24: --label_axes is required in campaign mode ('none' requests the
    legacy 4-axis block by name).
  - 2026-09-24, Stage C item C2a: dt and sigma_sm have no defaults in
    iter_campaign_records.
- Binding decisions for Block 6, stated 2026-10-09 from the project's
  decision log (project knowledge, `claude/SBI_decisions_and_ideas_log.md`
  v1.54):
  - D-041: windows of 180 s; one window per simulation, untrimmed (T = 180 s,
    W = 18000 at Delta_t = 0.01 s).
  - D-043: one electrode per window on the simulated arm (n_e = 1).
  - D-044: Delta_t = 0.01 s, sigma_sm = 0.02 s, read from the cohort manifest.
  - D-046: every Giulia path carries `giulia` (`~/banks/giulia_sim/`, ...).
  - D-070: same-seed tasks across two label contracts are different
    simulations and the record keeps both (the 18 v1/v2 twin pairs).
  - D-074: all record tasks go into one bank, with O_N declared in
    [0.01, 3.0] in every shard; the tasks whose manifest carries
    [0.03, 3.0] lie inside it.
  - D-075: a row is kept only if mean_t x(t) >= 0.1 Hz.
  - D-076: donor = one network: one id per (task seed values, topology
    index), the twins' same-index topologies merged.
  - D-078: the prior is the declared box; no mixture correction.
  - D-079: B5.1 is committed code in `export_windows/`, its plan file
    gitignored beside it.
  - D-080: B5.1 also estimates the floor's kept share, the bytes per row and
    the free space, as estimates only.
- Further decisions for Blocks 7 and 8, stated 2026-10-10 from the same log:
  - D-006: scheduler behaviour is measured before it is relied on; on
    davinci `depend=afterok` on an array is ordering only, so the gate job
    is the success signal.
  - D-040, D-055: the Giulia real cohort, 16 wells in three classes, traces
    of 300 s (0:100) and 600 s (the AraC classes).
  - D-056: real windows of 180 s, back to back from t = 0 (72, 108 and 108
    windows).
  - D-072: from G2 on, each simulation's recording noise is keyed on its own
    seed_run.
  - D-075, Implies (3): a real window below the floor is outside the training
    support of x; the real mode counts it (no floor on the real arm).
- Further decisions, stated 2026-10-29 from the same log (v1.90), for the
  second data set of the bank, LindDUP:
  - D-104: LindDUP runs the bank on the MEAMA campaign
    `campaign_meama_rho1600_n01` and the DUP15HD cohort; its profile is
    written by the Simulation-Based-Inference pipeline, not kept here.
  - D-105: no code specific to LindDUP; the generic changes are D-107 and
    D-108.
  - D-107: stoa_gate_p enters theta as a topology axis, linear, its box the
    task's [stoa_gate_lo, stoa_gate_hi] from job_args.json; its value is
    read from the raw iteration files, once per topology, first and last
    iteration compared (the plan's sample a third time); the contract
    signature of `sim_reextract_plan.py` is unchanged.
  - D-108: a campaign name without `_v<N>` has batch 0; two campaigns with
    one batch number refuse the plan.

## 5. Blocks

### Block 1: observable

- Module: `sim_observable.py`
- Public API: `build_pooled_ifr(spike_times_s, n_electrodes, T, dt, sigma_sm, normalise_per_electrode=True) -> ndarray`;
  `window_trace(x, window_length, stride=None) -> (Xw, starts)`;
  `reference_compute_ifr_trace(spike_times_s, T, dt, sigma_sm, dsn_main_dir=None) -> (ifr, fs_ifr)`;
  `pooled_spike_counts(spike_times_s, T, dt) -> ndarray` (readable statement
  of C only, NOT on the export path; it discards a spike at t = K Delta_t)
- Inputs: spike_times_s, a 1-D float array of pooled spike times [s] or a
  sequence of per-electrode 1-D arrays (both give the same x); n_electrodes =
  n_e >= 1; T > 0 finite [s]; dt = Delta_t > 0 finite [s]; sigma_sm >= 0 [s].
  For window_trace: x of shape (K,) or (C_in, K); window_length W >= 1;
  stride S >= 1 or None.
- Outputs: x, shape (K,), float32, non-negative, units spikes per bin per
  electrode. window_trace: Xw of shape (n_win, W) or (n_win, C_in, W),
  float32, cut along the last axis, and the list of start offsets.
- Errors: ValueError for NaN or Inf spike times, T or dt not finite and
  positive, floor(T / dt) < 1, n_e < 1, sigma_sm < 0, W < 1, S < 1.
- Parameters: Delta_t and sigma_sm from the checkpoint; n_e from
  electrode_centers; T from job_args.json.
- Library calls relied on: compute_ifr_trace (DSN tree), which uses
  numpy.histogram, scipy.ndimage.gaussian_filter1d and numpy.clip.
- Custom code: window_trace, which reproduces MEAWindowDataset's index rule
  (that rule, not a library's, is the contract).
- Test oracles:
  - Independent recomputation, on spike trains with no spike at exactly
    t = K Delta_t: numpy.histogram on edges k Delta_t, then gaussian_filter1d
    with sigma = sigma_sm / Delta_t, clip at 0, cast to float32, divide by
    n_e, cast to float32; equal to x bit for bit.
  - Mean, not sum: n_e identical electrodes with spike set S give the same x
    as one electrode with S (float32 rounding).
  - Silent electrodes count: appending an empty electrode with n_e + 1 scales
    x by n_e / (n_e + 1).
  - Count conservation (section 2.1, confirmed): for spike trains with no
    spike at exactly t = K Delta_t, n_e * sum_k x[k] equals the number of
    spikes in [0, K Delta_t), relative tolerance 1e-6 (float32), including
    spikes near both ends of the grid.
  - Declared duration: a train whose last spike is at 3 s, with T = 180 s and
    Delta_t = 0.02 s, gives K = 9000 (not 150).
  - Windows: n_win as in section 2.1; window i equals x[i S : i S + W];
    default stride is W; K < W gives zero windows, not an error.
  - Each invalid input listed under Errors raises ValueError.
- Data flow: feeds Block 4 (TraceRecord.trace); built by Block 5.
- Confirmed: inferred (drafted from the code, not yet checked by the author),
  except the points of section 2.1 marked (confirmed by the author, 2026-10-06)
- Status: existing code; smoke tests T1-T4 in smoke_test_sbi_export.py

### Block 2: label

- Module: `sbi_labels.py`
- Public API: `load_registry(sim_dir=None) -> Registry`;
  `build_label_spec(registry, active_indices, sweep_group="neuron_synapse", conn_prob_bounds=(0.1, 0.6), kernel_bounds=None, topology_axes=None, excluded_axes=None, topology_bounds=None) -> LabelSpec`;
  `assemble_theta_A(spec, theta_registry, topology, params_registry=None, check_coord_tol=1e-8) -> ndarray`;
  diagnostics `coordinate_margins`, `at_risk_axes`, `format_margins`.
  Added 2026-10-29 (D-107): `topology_bounds_from_job_args(job_args,
  topology_axes) -> {axis: (lo, hi)}` (for each axis of topology_axes in
  JOB_ARGS_TOPOLOGY_BOUNDS, its two job_args values as floats; other axes
  are not returned); the constants `TOPOLOGY_AXES` (the legacy 4-axis
  block, unchanged), `JOB_ARGS_TOPOLOGY_BOUNDS` = {"stoa_gate_p":
  ("stoa_gate_lo", "stoa_gate_hi")}, `KNOWN_TOPOLOGY_AXES` = TOPOLOGY_AXES
  followed by the keys of JOB_ARGS_TOPOLOGY_BOUNDS, and
  `DETECTION_TOPOLOGY_AXES` = ("conn_prob",); `TOPOLOGY_UNITS` gains
  stoa_gate_p "(dimensionless)"
- 2026-10-29 behaviour (D-107): `topology_bounds` maps an axis outside the
  legacy block to its natural (lo, hi); its row of the box is those bounds,
  its coordinate "linear", its unit TOPOLOGY_UNITS[axis]. An axis of
  topology_bounds that is not in topology_axes is not used.
- Inputs: the registry, read from the simulator repository (sim_dir or the
  SIM_MAIN_DIR environment variable); active_indices, unique, each in
  {0, ..., n - 1}; kernel_bounds of shape (3, 2) for (p0, d0, beta);
  theta_registry of shape (n,) in inference coordinates; topology, a dict with
  a natural value for every axis in spec.topology_axes; params_registry of
  shape (n,) in natural units, optional.
- Outputs: LabelSpec with param_names (p), coord (p entries, "ln" or
  "linear"), bounds_theta (p, 2) float64, units, active_indices,
  topology_axes, excluded_axes (name -> reason, carried to the sidecar);
  theta_A of shape (p,), float64, in param_names order.
- Errors: ValueError for empty, duplicate or out-of-range active indices,
  kernel_bounds not (3, 2), unknown or duplicate topology axes, duplicate
  label names, a degenerate prior row (A3), a theta or params width other
  than n, an A6 mismatch; KeyError for a missing topology value. Added
  2026-10-29 (D-107), each a ValueError naming the axis or key: an axis of
  topology_axes with no bounds from any source (stoa_gate_p without
  topology_bounds included); topology_bounds naming one of the legacy four
  (their boxes come from conn_prob_bounds and kernel_bounds); a
  topology_bounds axis with no entry in TOPOLOGY_UNITS, an entry that is not
  a pair, or a non-finite bound; in topology_bounds_from_job_args, a key
  missing from job_args or holding "absent", None, a bool, a string or a
  non-finite number.
- Parameters: sweep_group (provenance only); conn_prob_bounds and
  kernel_bounds from the campaign's launch flags.
- Library calls relied on: numpy.
- Custom code: the coordinate rule and label assembly (domain bookkeeping).
- Test oracles:
  - L recomputed independently from the registry bounds with rule 1 equals
    registry.log_param_indices.
  - Rule 1 at the threshold (section 2.2, confirmed): bounds spanning exactly
    one decade are ln axes even when the floating-point ratio hi / lo comes
    out just below 10 (for example lo = 0.07, hi = 0.7, where hi / lo
    evaluates to 9.999999999999998).
  - Every topology axis is "linear", whatever its bounds.
  - bounds_theta row for active j equals rule 1 applied to [lo_j, hi_j];
    topology rows equal their natural bounds, matched by name even when an
    axis is excluded or reordered.
  - A1: natural -> theta -> natural returns both bound edges of every axis
    (relative tolerance 1e-9).
  - A3: making DeltaT, VT or gL active raises at construction.
  - A6: a theta inconsistent with params on one active axis raises.
  - assemble_theta_A returns the stored theta entries unchanged (no
    re-transform), followed by the topology values in topology_axes order.
  - Added 2026-10-29 (D-107), on a stand-in registry (no simulator needed):
    with topology_axes (conn_prob, stoa_gate_p) and topology_bounds
    {stoa_gate_p: (0.2, 1.0)}, p = |A| + 2, the last row of the box is
    [0.2, 1.0] exactly, its coordinate "linear" and its unit
    "(dimensionless)", and the conn_prob row is conn_prob_bounds;
    assemble_theta_A puts a stoa_gate_p value last, unchanged; without
    topology_bounds, stoa_gate_p raises naming it; topology_bounds for
    conn_prob, a NaN or infinite bound, and an axis without a unit raise;
    (0.7, 0.7) raises A3; bounds for an axis outside topology_axes change
    nothing (the spec equals the one built without them); the default call
    (no topology_axes) still gives the legacy 4-axis block, p = |A| + 4;
    topology_bounds_from_job_args returns {stoa_gate_p: (0.2, 1.0)} from a
    job_args with the two keys, {} when stoa_gate_p is not in topology_axes
    (whatever job_args holds), and raises naming the key for each of:
    missing, "absent", None, True, "0.2", NaN.
- Data flow: feeds Block 4 (label_spec and theta_A); built by Block 5.
- Confirmed: inferred (drafted from the code, not yet checked by the author),
  except the rule 1 threshold of section 2.2 (confirmed by the author, 2026-10-06)
  and stoa_gate_p in the topology block with its box from job_args (decided
  by the author, 2026-10-29, D-107)
- Status: existing code; smoke tests T9-T11; the 2026-10-29 additions:
  smoke_test_topology_axes.py

### Block 3: encoder

- Modules: `dsn_frozen.py`, `dsn_tree.py`
- Public API: `load_frozen_dsn(ckpt_path, device="cpu", dsn_main_dir=None, expect_config_json=None, strict=False) -> FrozenDSN`;
  `FrozenDSN.embed(X, batch_size=256, want_zraw=True) -> (Z, Zraw)`;
  `FrozenDSN.fs_ifr`, `FrozenDSN.sigma_bins`, `FrozenDSN.embedding_block(zraw_available)`, `FrozenDSN.observable_block()`;
  `sha256_of_file(path)`; `dsn_tree.sbi_hpc_dir`, `dsn_tree.dsn_dir`,
  `dsn_tree.add_dsn_to_path`
- Inputs: a checkpoint file; X of shape (N, W) when C_in = 1, else
  (N, C_in, W), float.
- Outputs: Z of shape (N, E), float32, rows on S^{E-1} when l2_normalize;
  Zraw of shape (N, E), float32, or None.
- Guarantees: the architecture is rebuilt from the config embedded in the
  checkpoint; model.eval() during the forward pass and the caller's
  train/eval mode restored afterwards; the SHA-256 of the checkpoint file is
  carried; expect_config_json disagreements are warned (raised when strict).
- Errors: FileNotFoundError for a missing checkpoint; a window length or
  channel count that disagrees with the checkpoint is refused; a head without
  an nn.Linear at model.head.proj raises AttributeError; dsn_tree raises
  DSNTreeMissing (naming the fix) when <SBI_HPC_DIR>/dsn lacks any of
  generate_burst_data.py, config.py, make_mea_specs.py, backbone.py,
  checkpoint.py. Resolution order of SBI_HPC_DIR: explicit argument, the
  SBI_HPC_DIR environment variable, then artifacts/sbi_hpc.
- Parameters: none of its own; everything comes from the checkpoint.
- Library calls relied on: torch, torch.nn.functional.normalize, hashlib.
- Custom code: the forward hook that captures zraw.
- Test oracles:
  - max_i | ||z_i||_2 - 1 | < 1e-5 (assertion A7).
  - z_i = zraw_i / ||zraw_i||_2 (relative tolerance 1e-6, float32).
  - Z does not depend on batch_size beyond float32 rounding: max absolute
    difference <= 1e-6 between batch sizes 1, 5 and 256. (inferred: open
    question Q4)
  - The digest equals hashlib.sha256 of the file bytes.
  - W = round(window_s / w_size) from the checkpoint config.
- Not runnable here: the trained checkpoint lives on the cluster. Use the
  untrained demo backbone (example_export._make_demo_dsn), or a checkpoint
  saved from it with the DSN tree's checkpoint.save_checkpoint.
- Data flow: feeds Block 4.
- Confirmed: inferred (drafted from the code, not yet checked by the author)
- Status: existing code; smoke tests T5-T8c

### Block 4: export

- Module: `export_embeddings.py`
- Public API: `TraceRecord(trace, ident={}, theta_A=None)`;
  `export_embeddings(dsn, records, out_stem, label_spec=None, ident_columns=(), extra_sidecar=None, batch_size=256, window_stride=None, want_zraw=True, strict_in_box=True, allow_constant=()) -> ExportResult`;
  `run_assertion_A1(registry, rtol=1e-9)`
- Inputs: an iterable of TraceRecord, each with trace of shape (K,) or
  (C_in, K) built by Block 1, ident (provenance dict) and theta_A of shape
  (p,) or None (real data); out_stem, a path without extension.
- Outputs: `<out_stem>.parquet` with columns, in this order: the
  ident_columns in the given order; window_idx (int); z_000 ... z_{E-1}
  (float32); zraw_000 ... zraw_{E-1} (float32, when want_zraw); th_<name>
  for each name in label_spec.param_names (float64, when label_spec is
  given). `<out_stem>.json` with schema_version = 1, n_rows, n_traces_used,
  n_traces_skipped_too_short, window_stride_samples, embedding (including
  dsn_checkpoint_sha256), observable (including pooling =
  "mean_over_electrodes" and spike_source), assertions_passed (sorted),
  warnings; with a label spec also param_names, coord, param_units,
  bounds_theta and registry; extra_sidecar merged in. ExportResult with the
  two paths and the counts.
- Assertions (failures raise; nothing is clipped):
  - A9: no NaN or Inf in Z, Zraw or theta.
  - A7: max_i | ||z_i||_2 - 1 | < 1e-5 when l2_normalize (otherwise a warning).
  - A2: param_names, coord and bounds_theta all have length p.
  - A3: every row of bounds_theta has hi > lo.
  - A4: no th_* column with zero variance in the shard, except the axes in
    allow_constant (warned instead).
  - A5: every theta_A entry inside its [lo, hi]; raises when strict_in_box,
    otherwise counted in a warning.
  - A8 (checkpoint identity across files) and A10 (cross-campaign
    compatibility) are NOT checked here; the A8 warning carries the digest.
- Errors: ValueError when no record yields a window, when label_spec is given
  and a record has theta_A = None, or when theta_A has a length other than p.
  A record too short for one window is counted in n_traces_skipped_too_short
  and named in a warning.
- Writes are atomic: after a failure, no partial .parquet or .json exists at
  out_stem.
- Parameters: window_stride (default W, disjoint windows; overlap is warned);
  batch_size (throughput only).
- Library calls relied on: pyarrow, json.
- Custom code: none beyond orchestration.
- Test oracles:
  - n_rows = sum over records of n_win.
  - Column names, order and dtypes as listed; window_idx restarts at 0 for
    each record; every row of a record carries its ident and theta_A.
  - Reading the shard back (README section 7) reproduces Z and theta exactly.
  - Each assertion fires on a constructed violation.
  - With label_spec = None: no th_* columns, and A9 is the only assertion in
    assertions_passed.
- Data flow: consumes Blocks 1, 2 and 3; called by Block 5.
- Confirmed: inferred (drafted from the code, not yet checked by the author)
- Status: existing code; smoke test T12

### Block 5: entry point

- Module: `example_export.py`
- Public API: command line `python example_export.py --mode synthetic|campaign --out STEM [options]`;
  `iter_campaign_records(campaign_dir, mea_out_dir, spec, T_sim, campaign_id, n_electrodes=None, *, dt, sigma_sm, verify_coords=True, max_records=None, trim_head_s=0.0, observable_out=None)`;
  `iter_synthetic_records(spec, T_sim, n_sims, n_electrodes, dt, sigma_sm, seed=0)`
- Inputs: --sim_dir or SIM_MAIN_DIR (required in both modes); for campaign
  mode --checkpoint, --campaign, --mea_out, --label_axes (required; 'none'
  for the legacy 4-axis block), --campaign_id, optional --simtime,
  --n_electrodes, --trim_head_s, --conn_prob_lo/hi, --max_records.
- Outputs: one shard (Block 4) at --out; a banner with E, W, T_win, fs_ifr,
  Delta_t, sigma_sm, the digest, rows written, traces used and too short, and
  the assertions passed.
- Behaviour:
  - Synthetic mode needs no data and no checkpoint: an UNTRAINED demo
    backbone (E = 16, l2_normalize), a digest of 64 zeros and a DEMO MODE
    warning, fabricated detections for --n_sims simulations of T = 180 s.
    The embeddings carry no information.
  - Campaign mode: T from job_args.json (or --simtime), never the simtime
    field of the npz; Delta_t and sigma_sm from the checkpoint; n_e from
    electrode_centers (or --n_electrodes); per-electrode spike sets
    S_e = det_t[det_ch == e] for each e in {0, ..., n_e - 1}; the topology
    block joined from `<campaign>/topo_<k>/iter_<n>.npz` on
    (topo_idx, iter_idx), raising when there is not exactly one match or a
    required axis is missing; A6 checked when params is present.
- Library calls relied on: argparse, glob, json, numpy.
- Test oracles:
  - Synthetic mode with --n_sims 16 writes both files, 16 rows, and
    assertions A2, A3, A4, A5, A7, A9.
  - Campaign mode on a small fabricated campaign (npz keys as in section 3,
    job_args.json, manifest.json, a checkpoint saved from the demo backbone)
    joins the topology values of the right iter file onto each row.
  - Campaign mode without --label_axes is refused.
  - A different simtime field inside the npz does not change K.
- Data flow: wires Blocks 1, 2, 3 and 4.
- Confirmed: inferred (drafted from the code, not yet checked by the author)
- Status: existing code; synthetic mode run in a cloud sandbox on 2026-10-06

### Block 6: bank plan (B5.1 of the Giulia project), in six sub-blocks

Section 2.5 states the mathematics; this entry states the interfaces. Every
sub-block of Blocks 6-8 is pure ASCII, LF only, and runs in the `sbi_export`
environment (python 3.11 on the cluster): no torch, no matplotlib beyond what
`sim_observable` pulls in through the DSN tree.

#### Block 6.1: configuration

- Module: `export_windows/bank_plan_config.py`; profile
  `export_windows/profiles/giulia.json`
- Public API: `BankPlanConfig` (frozen dataclass);
  `load_profile(name_or_path, repo_root=None) -> BankPlanConfig`;
  `ConfigError`
- Inputs: a profile name (a file `profiles/<name>.json`) or a path to a JSON
  file; keys beginning with `_` are comments and are ignored.
- Outputs: a BankPlanConfig whose relative paths are made absolute against
  the repository root (the parent of `export_windows/`).
- Parameters (the Giulia profile's values): `record_path` and
  `record_sha256_prefix` = 7af3759a0f3c1350 (G2's record); `freeze_path` =
  artifacts/label_axes_giulia_hhgap.json and `freeze_sha256_prefix` =
  29e38c89b08a2dd8 (G3); `cohort_manifest_path` =
  artifacts/cohort_manifest_giulia/cohort_manifest.json and
  `cohort_manifest_sha256_prefix` = 21b7ef03bb7f776b (G1, frozen by G2d);
  `sim_dir`, the simulator source holding the hhgap registry (37 axes);
  `on_axis` = "O_N"; `on_declared_box` = (0.01, 3.0) natural units (D-074);
  `topology_axes` = ("conn_prob",); `expected_p` = 23 (G3: 22 active axes
  and conn_prob); `t_win_s` = 180.0 s (D-041); `n_e` = 1 (D-043);
  `floor_hz` = 0.1 Hz (D-075); `floor_rtol` = 1e-6 (Q7); `sample_seed`,
  `bootstrap_resamples` = 2000, `bootstrap_seed` (Q6, Q8);
  `bytes_sample_rows` = 500 (D-080; Q12); `rows_per_shard` = 10000 (B5.3;
  Q12); `bank_root` = /davinci-1/home/ldellamea/banks/giulia_sim and
  `real_bank_root` = /davinci-1/home/ldellamea/banks/giulia_real (D-046);
  `plan_out` = export_windows/giulia/bank_plan.json (D-079). [2026-11-17,
  SBI D-148: `cohort_map` -- an absolute path or null, Block 9 (Giulia:
  null); `drop_partial_topologies` -- a bool, Block 10 (Giulia: false).]
  [contract amendment 2, 2026-11-17, the final check's F1/S1: `cohort_map`
  is the one path key NOT made absolute against the repository root; a
  relative or empty value is refused with ConfigError `cohort_map must be an
  absolute path or null, got <value>` when the profile is loaded.]
- Errors: ConfigError for an unknown or missing key; a digest prefix that is
  not 16 lowercase hexadecimal digits; a declared box without
  0 < lo < hi; an empty topology_axes; expected_p not above the topology
  block's width; floor_hz <= 0; floor_rtol outside [0, 1e-3]; n_e < 1;
  t_win_s <= 0; bootstrap_resamples < 100; bytes_sample_rows < 1;
  rows_per_shard outside [100, 100000]; a seed that is not a non-negative
  integer; an integer key given as a float or a bool. NaN fails every one of
  these comparisons.
- Library calls relied on: json, dataclasses.
- Custom code: validation only.
- Test oracles: the Giulia profile loads, and each decided value equals its
  decision (D-041, D-043, D-046, D-074, D-075, D-079), asserted by value;
  each invalid input above raises ConfigError; a relative path resolves
  against the repository root.
- Data flow: feeds Blocks 6.2-8.
- Confirmed: the decided values, yes (2026-10-09, D-041..D-080); the
  proposed values, no (Q6-Q8, Q12)
- Status: tested (smoke suite, 2026-10-10)

#### Block 6.2: inputs (loading and validation)

- Module: `export_windows/bank_plan_load.py`
- Public API: `read_verified_json(path, expected_prefix, what) -> (doc, sha256_hex)`;
  `load_inputs(cfg) -> Inputs`; `scan_detection_tree(out_dir) -> ({k: [i, ...]},
  {k: folder name})` (Top(t) with Iter(t, k), and E(t)); `scan_detections(out_dir)
  -> {k: [i, ...]}` (its first half);
  `read_detection(path) -> dict`; `read_raw_ident(path, axes=()) -> dict`;
  `TaskInputs`, `Inputs` (frozen dataclasses); `LoadError`. Added
  2026-10-29 (D-107): `raw_topology_axes(topology_axes) -> [axis]` (Tau_raw
  of section 2.5: the axes of topology_axes in
  `sbi_labels.JOB_ARGS_TOPOLOGY_BOUNDS`, in their order);
  `read_topology_args(campaign_dir) -> {key: value}` (from the task's
  job_args.json, each lo and hi key of JOB_ARGS_TOPOLOGY_BOUNDS, "absent"
  where the file has none); `read_raw_topology(campaign_dir, k, iters, axes)
  -> {axis: float}` (eta_a(t, k) for each axis, from the raw files of
  topology k at min(iters) and max(iters), which must agree)
- Inputs: the configuration (6.1); the files of section 3 marked Block 6.
- Outputs: `Inputs` with the record and its digest; the freeze and its
  digest; Delta_t, sigma_sm and electrodes_per_subset with the manifest's
  digest; and, for each task of the record in record order, a `TaskInputs`:
  its name `<campaign>/<sweep>`, campaign_dir, out_dir, c(t) (whose
  param_names, param_bounds and simtime the later blocks read), kappa(t),
  s(t), Top(t) with Iter(t, k) (sorted), E(t) (`empty_topos`, sorted),
  n_topos = |Top(t)| + |E(t)| and n_iters.
  `read_detection` returns det_t float64 (n_det,) [s], det_ch int64
  (n_det,), n_e int (rows of electrode_centers), conn_prob float, seed_run
  int, topo_idx int, iter_idx int, theta float64 (37,) (inference
  coordinates, registry order) and params float64 (37,) (natural units).
  `read_raw_ident` returns conn_prob float, seed_run int, topo_idx int and
  (added 2026-10-29, D-107) topology, {axis: float} for each of `axes`
  (empty when axes is empty). `TaskInputs` also carries topology_args, the
  result of `read_topology_args` for its campaign_dir (amended 2026-10-29,
  D-107; the field defaults to {} for a caller that builds one by hand).
- Errors (LoadError, naming the file): a missing file or a missing
  `.sha256`; a digest that differs from its `.sha256` or does not begin with
  the profile's prefix; a record without `tasks`; a task whose recomputed
  kappa(t) differs from the record's `contract_sig`, whose detections folder
  is missing, or whose |Top(t)| + |E(t)| or sum_k n(t, k) differs from the
  record's n_topos or n_iters; a topology of E(t) whose raw folder is missing
  or holds `iter_<i>.npz` files; two folders giving one topology; a freeze whose
  topology_axes differ from the profile's; a cohort manifest refused by
  `cohort_manifest.read_manifest`; a detection or raw file without a required
  key, with det_t and det_ch of different shapes, with a non-finite det_t, or
  with a non-finite conn_prob (the G2 tools write NaN when the raw file has
  none); electrode_centers that is not (n_e, 2); a file name whose index
  differs from the file's own iter_idx or topo_idx; (added 2026-10-29,
  D-107) a raw file without a requested topology axis, or with a value of
  it that is not a scalar or not finite, and two raw files of one topology
  (min and max of iters)
  whose values differ, both named with the values; a job_args.json that
  cannot be read as a JSON object. `load_inputs` checks
  every task of the record, so that one run shows every bad task (amended
  2026-10-12): one refused task raises its own LoadError; two or more raise
  one LoadError whose first line counts them (`<n> of <N> tasks refused`) and
  whose further lines are their errors, one per line, at most 40 of them, then
  `... and <m> more`.
- Library calls relied on: hashlib; json; numpy.load(allow_pickle=False);
  `sim_reextract_plan.task_contract`, `task_seed`, `contract_signature`;
  `cohort_manifest.read_manifest`, `sim_preprocessing_from_manifest`.
- Custom code: the directory scan (two regular expressions), because nothing
  in the repository lists detections per topology with their indices.
- Test oracles:
  - Known answer: on the smoke fixture, Inputs reproduces the fixture's
    tasks, seeds, O_N rows and Iter(t, k) exactly; read_detection returns
    the fixture's theta and params.
  - Reference: each returned digest equals hashlib.sha256 of the file's
    bytes, computed independently in the test.
  - Invariants: for each task, sum_k n(t, k) = n_iters and
    |Top(t)| + |E(t)| = n_topos (E(t) empty on the default fixture).
  - Known answer, a topology without simulations (amended 2026-10-12): with
    one empty `topo_<k>` folder added to a task in the raw tree and in the
    detections (the record counting it), Inputs equals the default fixture's
    but for that task's empty_topos (k) and n_topos (+1); a file other than an
    iteration in either empty folder changes nothing.
  - Contract: read_detection's dtypes and shapes as listed; n_e = 1 on the
    fixture.
  - Refusals, each a LoadError naming the file: one byte changed in the
    record; a freeze or a manifest of another digest; a missing sidecar;
    topology_axes ["conn_prob", "p0_conn"]; a record without tasks; a
    detection file without conn_prob, or with conn_prob NaN, or with det_t
    NaN, or with det_t and det_ch of different lengths; a file name whose
    index differs from its iter_idx; a task whose n_iters disagrees with its
    folders; a task whose job_args.json changed after the record; on the
    fixture with an empty topology, an iteration file added to its raw
    folder, its detections folder removed, and an empty detections folder with
    no raw counterpart (the record counting it), and an empty topology in both
    trees that the record does not count; and two refused tasks, both named in
    one LoadError, the second replaced by `... and 1 more` when the cap is set
    to one (amended 2026-10-12).
  - Added 2026-10-29 (D-107), on the gate fixture (every raw file holds
    stoa_gate_p = the fixture's g(t, k), every job_args.json stoa_gate_lo
    0.2 and stoa_gate_hi 1.0): raw_topology_axes(["conn_prob",
    "stoa_gate_p"]) = ["stoa_gate_p"] and raw_topology_axes(["conn_prob"])
    = []; each task's topology_args = {"stoa_gate_lo": 0.2, "stoa_gate_hi":
    1.0}, and "absent" for both on the default fixture; each task's
    contract_sig equals the default fixture's (the job_args keys are
    outside the contract); read_raw_topology returns g(t, k) for every
    topology of every task; read_raw_ident with axes ["stoa_gate_p"] returns
    it under topology. Refusals, each a LoadError naming the file or the
    topology: the last iteration's raw file with another value (both values
    named), a raw file without stoa_gate_p, a raw file with NaN, a raw file
    whose stoa_gate_p is an array of shape (1,).
- Data flow: feeds Blocks 6.3-7.
- Confirmed: no (drafted 2026-10-09 from the B5 plan v1.1, sec. 3, row B5.1)
- Status: tested

#### Block 6.3: contract, label columns, twins, donors and the shard layout

- Module: `export_windows/bank_plan_model.py`
- Public API: `check_contract(tasks, cfg) -> dict` ("single": one value per
  field, the O_N row of param_bounds removed; "on_index"; "on_boxes":
  [{"box", "n_tasks", "tasks"}]; "manifest_version": {value: count});
  `task_label_spec(task, registry, cfg, freeze) -> sbi_labels.LabelSpec`;
  `label_columns(tasks, registry, cfg, freeze) -> LabelColumns`
  (param_names, coord, units, bounds_declared (p, 2) float64, on_column,
  active_indices); `flipped_axes(tasks, registry) -> {task: [axis, ...]}`;
  `seed_key(seeds) -> str`; `seed_groups(tasks) -> [{"seed_key", "tasks",
  "contract_sigs", "twin"}]`; `donor_map(tasks) -> {"n_donors", "by_task":
  {task: {k: donor}}}`; `shard_layout(tasks, rows_per_shard) -> {"n_shards",
  "by_task": {task: [{"shard", "start", "stop"}]}}`;
  `positions_sha256(topo_iters) -> str`; `sorted_positions(task) -> [(k, i)]`;
  `PlanRefused`
- Behaviour: section 2.5 (contract rule, label columns, twins and donors,
  shard layout). Pure functions of the loaded inputs and the registry: no
  file access. The donors are numbered by the sorted keys (seed key, k). A
  coordinate that a task's manifest flips against the simulator's source is
  reported (flipped_axes), never refused: label_columns refuses only when
  the tasks disagree with one another.
- Errors (PlanRefused, naming the field, row and tasks): a contract
  difference other than O_N's box; an O_N box outside B_ON; simtime !=
  t_win_s; param_names without O_N; label names or coordinates differing
  between tasks; p != expected_p; a topology block other than the profile's;
  O_N not "ln" in the label; label bounds outside O_N's differing between
  tasks; a degenerate declared box; two tasks with the same seed values and
  the same contract signature (a replay the record should have excluded,
  D-061, D-070); (added 2026-10-29, D-107) a task whose topology_args lack a
  bound of an axis of Tau_raw ("its label spec cannot be built", the key
  named).
- 2026-10-29 behaviour (D-107): task_label_spec passes
  `topology_bounds = sbi_labels.topology_bounds_from_job_args(
  task.topology_args, cfg.topology_axes)` to build_label_spec, so the box
  of stoa_gate_p is the task's own; label_columns' rule that every column
  but O_N's takes one box over the tasks then covers it.
- Library calls relied on: `sbi_labels.registry_from_manifest`,
  `build_label_spec`, `topology_bounds_from_job_args`;
  `sim_reextract_plan.JOB_ARGS_FIELDS`, `MANIFEST_FIELDS`
  and its value normalisation; hashlib; json.
- Custom code: the contract comparison, the grouping and the layout
  (bookkeeping, no numerics).
- Test oracles: the fixture's contract passes with on_boxes [0.01, 3.0] x 2
  and [0.03, 3.0] x 1; one task with simtime 200.0 refuses naming `simtime`;
  simtime 200.0 in every task refuses as not the window; a box [0.005, 3.0]
  refuses naming O_N and D-074; another param_bounds row differing refuses;
  the label has p = 23 with O_N in column 21, its row
  [ln 0.01, ln 3.0] (rtol 1e-12, float64 roundoff) and every other row the
  fixture's box; expected_p 24 refuses; O_N linear in every task refuses;
  2 seed groups, 1 twin pair; D = 6, the count of distinct (seed values, k)
  keys by hand, the twins sharing each k's donor; a replay refuses; the layout
  of n_iters (250, 100, 1) at R = 100 is chunks (84, 83, 83), (100), (1)
  numbered 0-4 and covering each task's positions once (brute force);
  positions_sha256 equals an independent sha256 and changes when one index
  changes. Added 2026-10-29 (D-107), on the gate fixture with the profile's
  topology_axes ["conn_prob", "stoa_gate_p"] and expected_p 24: the label
  has p = 24, param_names ending in conn_prob, stoa_gate_p, coordinates
  linear for both, the last row [0.2, 1.0] exactly and the O_N column still
  21; one task without stoa_gate_hi refuses naming the task and the key;
  one task with stoa_gate_hi 0.9 refuses as label bounds that differ; the
  gate fixture under the default profile (topology_axes ["conn_prob"]) is
  refused by the freeze check of 6.2, its freeze naming both axes.
- Data flow: consumes 6.2; feeds 6.4, 6.5 and 7.
- Confirmed: the rules of D-074 and D-076, yes; the donor numbering and the
  layout, no (Q12)
- Status: tested

#### Block 6.4a: one simulation's row

- Module: `export_windows/bank_row.py`
- Public API: `window_from_detections(det_t, det_ch, n_e, T, dt, sigma_sm) -> ndarray`
  ((K,) float32); `mean_rate_hz(x, dt) -> float`;
  `is_kept(rate_hz, floor_hz, floor_rtol) -> bool`;
  `to_unit_box(theta_a, bounds) -> (u, snapped)` (u (p,) float64);
  `build_row(det, spec_task, bounds, T, dt, sigma_sm, n_e, W, floor_hz, floor_rtol, raw_topology=None) -> dict`
  (x, rate_hz, kept, u, theta_a, snapped, n_det); `RowError`;
  `UNIT_TOL` = 1e-12
- Behaviour: section 2.5 (the window and the floor; the label in the unit
  box). Shared by the plan's sample (6.4) and the export (7.1), so that the
  estimate and the bank are computed by one piece of code. The topology
  values given to assemble_theta_A are the detection file's conn_prob and
  (added 2026-10-29, D-107) raw_topology, the topology's values read from
  its raw files ({} or None: none).
- Errors (RowError): det_ch outside [0, n_e); the file's n_e != the bank's
  (D-043); K != W (D-041); a label sbi_labels refuses (A6 included, and a
  topology axis with no value); a u outside the box beyond UNIT_TOL, or not
  finite; (added 2026-10-29) raw_topology naming an axis of
  `sbi_labels.DETECTION_TOPOLOGY_AXES` (one value, one source).
- Library calls relied on: `sim_observable.build_pooled_ifr`;
  `sbi_labels.assemble_theta_A`; numpy.
- Test oracles: r of a window of N spikes in [0.5, 179.5] s equals N / 180 Hz
  for N in {17, 18, 19, 500} (rtol 1e-6: float32 storage of x, float64 sum)
  and 0 for N = 0; build_row drops 17 spikes and keeps 18; is_kept keeps
  r = 0.1 (1 - 1e-7) at floor_rtol 1e-6 and drops it at 0; to_unit_box gives
  hand-computed values, snaps a value 1e-13 below lo to 0 and counts it, and
  raises 1e-6 below lo and on NaN; on a fixture file, u equals
  (theta_A - lo) / (hi - lo) computed in the test from the file's theta (the
  active axes' entries, then conn_prob) and the declared bounds (rtol 1e-12);
  n_e 2, T 170 s and a det_ch of 1 raise. Added 2026-10-29 (D-107): on a
  gate fixture file with raw_topology {stoa_gate_p: g}, u's last column
  equals (g - 0.2) / 0.8 and the other columns equal those of the same file
  under the default spec (rtol 1e-12); without raw_topology the row raises
  naming stoa_gate_p; raw_topology {conn_prob: ...} raises.
- Data flow: consumed by 6.4 and 7.1.
- Confirmed: no (Q7: the tolerance)
- Status: tested

#### Block 6.4: the per-topology sample and the estimates

- Module: `export_windows/bank_plan_sample.py`
- Public API: `draw_iterations(tasks, groups, cfg) -> {(task, k): {"i", "comparable"}}`;
  `sample_topology(task, k, i, inputs, cfg, spec_task, bounds) -> dict`
  (task, k, i, n, conn_prob, seed_run, topology (added 2026-10-29: {axis:
  value} of Tau_raw, {} when empty), rate_hz, kept, n_det, u_min, u_max,
  snapped, x); `twin_check(groups, samples) -> [{"tasks", "shared_topologies",
  "conn_prob_equal", "seed_run_comparable", "seed_run_equal"}]`;
  `donor_totals(samples, donors_of) -> (donor ids, num, den)` (per donor,
  sum n * kept and sum n over its sampled topologies);
  `bootstrap_reps(num, den, resamples, seed) -> ndarray` (the resampled
  shares); `kept_share(samples, donors_of, cfg) -> dict` (p_hat, ci95,
  unweighted, n_topologies, n_donors, resamples, rate_hz_quantiles);
  `bytes_per_row(windows) -> float`; `free_space(bank_root) -> dict`
  (path_checked, free_bytes, total_bytes, lfs_quota)
- Behaviour: section 2.5 (sample, window and floor, estimates). (Added
  2026-10-29, D-107) for the axes Tau_raw of cfg.topology_axes, the sampled
  raw file's values and those of read_raw_topology (the topology's first and
  last iterations) must be equal; the row is built with them.
- Errors: LoadError when a sampled detection file and its raw file disagree
  on topo_idx, conn_prob or seed_run; (added 2026-10-29) when the sampled
  raw file's value of an axis of Tau_raw differs from the first and last
  iterations', or any of the three files lacks it; RowError from 6.4a.
- Library calls relied on: numpy.random.default_rng,
  numpy.random.SeedSequence, zlib.crc32, numpy.savez_compressed,
  numpy.percentile, numpy.bincount, shutil.disk_usage, subprocess (lfs).
- Test oracles: the same seed gives the same draws, each equal to the draw
  recomputed in the test from SeedSequence([sample_seed, crc32(key)]); the
  twins get one i on their topologies 0 and 1 (common indices) and their own
  draws on topology 2 (disjoint), comparable False; on the fixture p_hat
  equals the weighted share computed by hand from the fixture's spike counts
  (kept iff N >= 18) and lies in its interval; a two-donor case (one donor
  with two kept topologies, one with one dropped, unit weights) has
  donor_totals num (2, 0), den (2, 1) and resample values in {0, 2/3, 1}
  only, which a bootstrap over topologies would not give; the twin check gives 3 shared topologies, conn_prob equal on 1 and
  seed_run equal on 2 of 2 comparable; bytes_per_row is below 1,000 for
  all-zero windows and above 60,000 for uniform noise (raw 72,000); a raw
  file with another seed_run refuses. Added 2026-10-29 (D-107), on the gate
  fixture: each sample's topology is {stoa_gate_p: g(t, k)} exactly, and
  {} on the default fixture; the samples' rates and kept flags equal the
  default fixture's; an iteration strictly between the topology's first and
  last (given to sample_topology as i), whose raw file alone carries another
  stoa_gate_p, refuses, naming the topology and both values, while the same
  topology sampled at its first iteration still passes.
- Data flow: consumes 6.2-6.4a; feeds 6.5.
- Confirmed: no (Q6, Q8)
- Status: tested

#### Block 6.5: entry point and the plan file

- Module: `export_windows/bank_plan.py`; command
  `python3 export_windows/bank_plan.py --profile giulia [--out PATH]`
- Outputs: `bank_plan.json` and its `.sha256`, written atomically and only on
  OK. Keys: plan "giulia_window_bank"; plan_version 1; created; git (the
  checkout's short hash); profile (every configuration value); inputs (the
  three paths with their sha256, sim_dir); window (T, dt, sigma_sm, W, fs,
  n_e, floor_hz, floor_rtol); contract (6.3); label (param_names, coord,
  units, bounds_declared, on_axis, on_column, active_indices, topology_axes,
  excluded_axes, flipped); tasks (per task: index, name, campaign, sweep,
  campaign_dir, out_dir, contract_sig, seeds, on_box, batch, n_topos,
  n_iters, topo_counts {k: n}, positions_sha256, empty_topos [k, ...] (E(t);
  amended 2026-10-12), donors {k: donor}, shards [{shard, start, stop}]);
  seed_groups; n_donors; n_shards; n_rows; sample
  (kept_share, bytes_per_row_from, snapped_total, twin_check, rows
  [task, k, i, rate, kept, comparable]); estimates (n_rows, raw_bytes,
  kept_rows and its interval, bytes_per_kept_row, kept_bytes); free_space.
  A printout whose last line is `BANK PLAN OK` (exit 0) or begins `REFUSED:`
  (exit 1); exit 2 on a usage error. The printout's `donors` line counts the
  topologies with simulations, sum_t |Top(t)|; when some E(t) is not empty, a
  `topologies` line gives sum_t |E(t)| and one line per empty topology (task
  and k) follows, at most 10 of them, then their count. A refusal of two or
  more tasks (6.2) prints one `[plan] refused` line per task, then
  `REFUSED: <n> of <N> tasks refused (each named above)` (amended 2026-10-12).
  A `batches` line gives each campaign of the record with its batch number,
  `(no _v<N>: 0, D-108)` after a campaign without the suffix (amended
  2026-10-29, D-108). Added there: `campaign_version(name) -> int` (section
  2.6's v) and `campaign_batches(names) -> {name: batch}` (refusing two
  names with one batch number).
- Errors (REFUSED): every error of 6.1-6.4a; electrodes_per_subset != n_e
  (D-043); t_win_s not a whole number of Delta_t bins; two different
  campaign names with one batch number (section 2.6; amended 2026-10-29,
  D-108: a name without the suffix _vN no longer refuses, it has batch 0);
  a record whose tasks hold no detection file; a sampled seed_run < 0
  (section 2.5).
- Test oracles: on the fixture, OK with n_rows 32, n_donors 6, n_shards 3
  (R = 100), batches (1, 2, 5), 9 sampled topologies, the inputs' digests
  equal to the files' sha256, and the plan equal to its `.sha256`;
  expected_p 24, n_e 2 (named by the manifest check, not only by the row's),
  t_win_s 175, a cohort manifest with electrodes_per_subset 9, and a sampled
  seed_run of -1 each print REFUSED, exit 1 and write no plan; two runs give
  the same sample and estimates; with one empty topology added to a task, OK
  with the default fixture's n_rows, n_donors, n_shards, positions_sha256 and
  sample, that task's empty_topos [k] and n_topos + 1, and the printout naming
  the topology; eleven empty topologies print ten such lines, then
  `... and 1 more`; two refused tasks print one `[plan] refused` line each and
  the REFUSED line last (amended 2026-10-12). Added 2026-10-29 (D-108):
  campaign_version of `campaign_cadex_hhgap_v5` is 5, of
  `campaign_meama_rho1600_n01` 0, of `x_v12` 12, of `x_v1b` 0;
  campaign_batches refuses (`a_n01`, `b_n02`) and (`x_v1`, `y_v1`), naming
  both, and accepts one name given twice; on the fixture with the first
  task's campaign renamed `campaign_meama_rho1600_n01` (folders and record),
  OK with batches (0, 2, 5), the printout naming it with batch 0; with the
  first two tasks renamed to two names without the suffix, REFUSED naming
  both and batch 0, no plan written. Added 2026-10-29 (D-107): on the gate
  fixture with topology_axes ["conn_prob", "stoa_gate_p"] and expected_p
  24, OK with n_rows 32, n_donors 6, n_shards 3 and the default fixture's
  donors, layout and kept share (the gate changes the label only), the
  label's last name stoa_gate_p and last row [0.2, 1.0].
- Data flow: wires 6.1-6.4; feeds Block 7.
- Confirmed: no
- Status: tested

### Block 7: the simulated bank (B5.2-B5.4), in four sub-blocks

Section 2.6 states the rows, the sidecar and the gate's conditions.

#### Block 7.1: rows and shards of one task

- Module: `export_windows/bank_export.py`
- Public API: `export_task(plan, index, bank_root, log=print) -> dict` (the
  marker); `load_plan(path) -> dict` (the plan after its bytes match its
  `.sha256`, with `_sha256` and `_path` added); `contract_kwargs(plan,
  nu_components) -> dict` (the sidecar's contract fields);
  `marker_path(bank_root, index)`; `marker_is_complete(plan, index,
  bank_root) -> bool`; `other_plans(plan, bank_root) -> [digest, ...]`;
  `task_inputs(plan, index) -> TaskInputs`; `stage1_modules() ->
  (latent_bank, latent_nuisance)`; `sha256_file(path)`; `ExportError`
- Inputs: the plan; the task's files (section 3); the SBI repository's
  `hpc/joint/stage1` (found through SBI_HPC_DIR) for `latent_bank` and
  `latent_nuisance.NU_COMPONENTS`.
- Outputs: the task's shards in bank_root and its marker
  `tasks/task_%04d.json` (sections 2.6 and 3), the marker written last and
  atomically.
- Behaviour: section 2.6. Before writing: no other plan's outputs in
  bank_root; the record, the freeze and the manifest re-hashed against the
  plan; the task's detections re-scanned (6.2's checks) and compared with the
  plan's topo_counts, positions_sha256 and empty_topos (E(t), amended
  2026-10-12); the task's label names compared with the plan's; (added
  2026-10-29) the task's label box, every row but O_N's, compared with the
  plan's declared box (float64 equality), since the gate's box is read from
  job_args.json outside the contract signature. Only the
  floor drops a row. (Added 2026-10-29, D-107) for the axes Tau_raw of the
  plan's topology_axes, each topology k of the task is read once with
  `read_raw_topology` (its first and last iterations, equal) before its
  first row, and every row of k is built with those values.
- Errors (ExportError, naming the file): any of the above differing; a
  seed_run < 0; a RowError or LoadError of any simulation (a LoadError of
  read_raw_topology included: the gate's two raw values differing or
  absent, amended 2026-10-29); a stale shard file for a chunk that keeps no
  row; read != n_iters.
- Library calls relied on: `latent_bank.build_sidecar`, `write_shard`; Blocks
  6.2-6.4a.
- Test oracles (the fixture's plan, R = 100): per task, kept = the number of
  its simulations with N >= 18 spikes and dropped the rest (hand oracle from
  the fixture's counts), read = n_iters; in each shard, well, batch, donor,
  window_idx and realisation_id equal the fixture's task index, campaign
  version, the plan's donor of k, i and seed_run; theta equals u recomputed in
  the test from the fixture's theta, conn_prob and the declared bounds
  (atol 1e-7, float32 storage); each row's x sums to its N spikes (rtol 1e-6);
  every sidecar carries the contract digest recomputed in the test from the
  plan, coord "unit_box", arm "S", and its task's on_box in the provenance;
  `latent_bank.concat_shards` reads the bank back (rows = the kept total,
  theta in [0, 1]); a task with an empty topology exports the rows of the
  default fixture's task, and an empty topology renamed after the plan (the
  counts unchanged) is refused (amended 2026-10-12). Added 2026-10-29: on
  the gate fixture's plan (D-107), every shard's theta has 24 columns, the
  last equal to (g(t, k) - 0.2) / 0.8 for each row's task and topology
  (atol 1e-7, float32 storage), the first 23 equal to the default fixture's
  bank row for row, and the kept counts equal the default fixture's; the
  last raw file of one topology rewritten after the plan with another
  stoa_gate_p makes that task fail naming the topology, and the gate (7.3)
  then refuses the bank for that task's missing marker; a task whose
  job_args.json stoa_gate_hi is changed after the plan fails naming its
  label bounds; on the fixture
  whose first campaign has no `_v<N>` (D-108), that task's shards carry
  batch 0 and the gate passes.
- Data flow: consumes the plan (6.5); feeds 7.2 and 7.3.
- Confirmed: no (Q10, Q11, Q14)
- Status: tested

#### Block 7.2: the array element

- Module: `export_windows/bank_task.py`; command
  `python3 export_windows/bank_task.py --plan PLAN --task-index N [--bank-root DIR]`
- Behaviour: N must be a task of the plan; a task whose marker is complete
  for this plan prints `already complete for this plan: nothing to do`;
  otherwise export_task. bank_root defaults to the plan's profile bank_root.
- Outputs: last line `TASK <N> OK` (exit 0) or `FAILED: <reason>` (exit 1).
- Test oracles: every fixture task OK; a second run of one task says
  "already complete"; an index out of range FAILS; a bank_root holding
  another plan's marker FAILS naming "another plan"; a stale shard of a chunk
  that keeps no row FAILS.
- Confirmed: no
- Status: tested

#### Block 7.3: the gate and the bank record

- Module: `export_windows/bank_gate.py`; command
  `python3 export_windows/bank_gate.py --plan PLAN [--bank-root DIR] [--workers N]`
- Behaviour: section 2.6 (the gate); the shard and sidecar files are hashed
  in a pool of N workers; of each shard only the small arrays are read.
- Outputs: on success `<bank_root>/BANK_RECORD.json` and `.sha256`, last line
  `wrote <bank_root>/BANK_RECORD.json  sha256 <16 hex>` (exit 0); otherwise
  every problem as a `[gate] FAIL` line and the last line
  `REFUSED: <n> problem(s), nothing written` (exit 1).
- Test oracles: on the fixture's bank, the record's counts equal the markers'
  sums (24 of 32 rows kept at the fixture's spike counts) and its contract
  digest the recomputed one; each of these refuses and writes nothing: a
  missing marker, a shard changed by one byte, a stray shard_0099.npz, a
  marker of another plan, a shard whose well array was rewritten with its
  marker's hashes updated, a shard file for a chunk whose marker keeps no row.
- Confirmed: no
- Status: tested

#### Block 7.4: launcher and job scripts

- Files: `export_windows/launch_bank.sh`; `export_windows/run_bank_task.pbs`;
  `export_windows/run_bank_gate.pbs`
- Behaviour: `launch_bank.sh` modes `plan` (runs bank_plan.py here), `test`
  (one task as a job, TEST_INDEX), `array` (one element per task,
  `-J 0-(n-1)%CONCURRENCY`, a plain job when the plan has one task, then the
  gate with `-W depend=afterok:<array>`), `gate` (the gate alone), `real`
  (runs bank_real.py here); DRYRUN=1 prints every command and submits
  nothing; QSUB substitutes the submit command; WALLTIME is required for
  `array`, as hh:mm:ss or `auto`: twice the largest task's simulations times
  the test task's seconds per simulation (from its marker, which must be this
  plan's), plus 10 min, rounded up to a quarter hour, at least 30 min.
  [contract amendment 2, 2026-11-17, the final check's F3/S3: a test task
  that read 0 simulations (possible since Block 10 drops partial
  topologies) gives no pace, so `array` with WALLTIME=auto then refuses,
  exit 3, submitting nothing, with `ABORT: ERROR WALLTIME=auto: the test
  task <i> read 0 simulations, so it gives no pace: run the test on a task
  that holds simulations (TEST_INDEX=<j>, the plan's first)`, <j> the
  smallest task index whose plan `n_iters` is above 0; `test` itself is
  unchanged (an empty task still runs, as the gate's reruns need).
  [2026-11-17, the second final check's F2 and F3, NOTEs, not changed in
  code: by hand, after this refusal, pass TEST_INDEX=<j> to `test` AND to
  `array` (the array reads the test task's marker by TEST_INDEX, default
  0); the SBI bank stage does (its amendment 4). `array` does not validate
  TEST_INDEX: a value that is not an integer gives a traceback and an empty
  `ABORT: ` (exit 3, nothing submitted), a known gap.]]
  Every job writes its log to an absolute path under
  `export_windows/<work>/logs/`. The job scripts activate ENV_NAME (default
  sbi_export) with the environment block of
  `sim_reextract/run_sim_reextract_gate.pbs` (-u armed only after the
  activation), source `../env.sh`, and print their environment before the
  work.
- Test oracles: with a fake qsub, `array` submits one array of the plan's
  task count and a gate that depends on it, `test` one job with its index,
  and DRYRUN=1 submits nothing; `array` refuses without WALLTIME, with
  WALLTIME=auto before any test task, and with a WALLTIME that is not
  hh:mm:ss; WALLTIME=auto after the fixture's tasks gives 00:30:00 (the
  floor); [amendment 2] WALLTIME=auto after a test task with 0 simulations
  refuses with the line above, naming the first task with simulations, and
  submits nothing; the job scripts, run directly with a fake conda, end in
  `TASK <N> OK` and `wrote ... BANK_RECORD.json`, refuse another
  environment and another submission folder; every script passes `bash -n`
  and holds no CR byte.
- Confirmed: no
- Status: tested in the sandbox (fake qsub, fake conda). [Reopened
  2026-11-17 by contract amendment 2 (F3); smoke-tested again 2026-11-17
  (merged 5935eb0): `smoke_test_bank_export.py` 22 pass, 1 skip, its new
  `test_74_auto_walltime_empty_test_task` (task 0 empty -> `ABORT: ERROR
  WALLTIME=auto: the test task 0 read 0 simulations, ... (TEST_INDEX=1,
  the plan's first)`, exit 3, no qsub; task 1 empty -> 0; a test on task 0
  of an unchanged plan -> 00:30:00), the cohort map, bank plan and partial
  topologies suites as before (12/2, 41/2, 11/2); six mutants caught; with
  SBI 03a0085's bank stage (TEST_INDEX = the plan's first task with
  simulations) SBI's `test_smoke_block2.py` 15 of 16 pass, 1 skip, its
  `test_test_task` end to end `[SANDBOX 2026-11-17]`. Accepted deviations:
  the launcher's usage header unchanged; <j> by min() with no fallback (a
  plan with no simulation is refused by bank_plan.py).]
- Amended 2026-10-29 (b) (D-113): with `PIPELINE_JOBS_DIR` in its
  environment (the pipeline's stages pass it, with WORK_ROOT, CHAIN_NAME,
  AVOID_FILE, AVOID_HOLD_S), the launcher appends those that are set to the
  `-v` list of every job it submits -- the test task, the array or the plain
  job, the gate, the dry run's printed lines -- through `env.sh`'s
  `sbix_pipeline_v`, which refuses (exit 3, `ABORT: <V> contains whitespace
  or a comma, which qsub -v cannot carry` / `ABORT: PIPELINE_JOBS_DIR=<d> has
  no stage_job.sh ...`) a value qsub -v cannot carry or a folder without the
  protocol; without it the lines are as before. Each job script, before
  `set -u`: with `PIPELINE_JOBS_DIR`, `source "$PIPELINE_JOBS_DIR/
  stage_job.sh"` (exit 2 when it cannot), `pipeline_stage_job_start
  "$ENV_NAME" || exit $?` (0; 94 on a host of the avoid list, after the hold;
  96 when neither conda nor the environment's own folder starts, after the
  hold) and `trap 'pipeline_stage_job_end' EXIT` (the chain's watchdog);
  without it, the conda block of before, unchanged. The job's own exit
  status is unchanged. Test oracles (`smoke_test_bank_export.py`
  `test_75_pipeline_protocol`, SBI_HPC_DIR at or after D-113): the dry
  run's gate line and the three submitted lines carry `ENV_NAME=sbi_export,
  PIPELINE_JOBS_DIR=<d>,WORK_ROOT=<w>,CHAIN_NAME=pl_bank,AVOID_HOLD_S=0`; a
  comma in WORK_ROOT and a PIPELINE_JOBS_DIR without stage_job.sh are
  refused with nothing submitted; on a node without conda (no `conda` on
  PATH, the environment's folder recorded under WORK_ROOT/envs) the three
  tasks end `TASK <i> OK` and the gate writes its record, each log showing
  the protocol's line and `sbi_export activated from its folder <p>`; no
  environment anywhere: exit 96, `RUN_ARGV ENV FAULT`, no `[job]` line, no
  marker; a host on the avoid list: exit 94, `RUN_ARGV AVOID`, no marker.
  Mutations caught `[SANDBOX 2026-10-29]`: the task script ignoring a failed
  start; the array's `-v` without the protocol; the gate never under the
  protocol.

### Block 8: the real bank (B5.5)

- Module: `export_windows/bank_real.py`; command
  `python3 export_windows/bank_real.py --profile giulia [--out-root DIR]`
- Public API: `build_real(cfg) -> (arrays, info)`;
  `windows_of(K, W) -> [start, ...]`; `RealRefused`
- Inputs: the frozen cohort manifest (digest prefix checked,
  electrodes_per_subset = n_e) and its wells' archives.
- Outputs: `<real_bank_root>/shard_0000.npz` and `.json` (section 2.6); per
  class the wells, windows and windows below the floor; last line
  `REAL BANK OK` (exit 0) or `REFUSED: <reason>` (exit 1).
- Errors (REFUSED): a manifest without `.sha256` or of another digest;
  electrodes_per_subset != n_e; a well whose folder names no class; a missing
  archive; K differing from T_rec / Delta_t; no window at all; an existing
  shard_0000.npz. [contract amendment 2, 2026-11-17, the final check's F5: a
  manifest well whose `out_dir` has fewer than three components
  (`<class>/<root>/<well...>`) is refused, `<culture>: its folder <out_dir>
  has no <class>/<root>/ prefix`, checked on every well of the manifest
  before any archive is read -- the roots are computed over every well, the
  ones a cohort map leaves out included -- never an uncaught IndexError.]
- Too-short traces [contract amendment 2, 2026-11-17, the final check's
  F4/S2: section 4's rule, "a trace too short for one window is counted and
  reported, never silently skipped", binds this block]: a subregion trace
  with K < W gives no row, as before, and is counted; per class the count is
  printed, `[real] <class>: <n> trace(s) shorter than one window (K < W, W
  = <W> samples): no row`, only when n > 0; a well left with no row at all
  is named, `[real]   <culture> (<out_dir>): every trace shorter than one
  window, no row`; the sidecar's `provenance` (the `extra` of
  `latent_bank.build_sidecar`, deliberately outside the contract digest,
  beside `per_class`, `below_floor` and `n_wells`) gains `too_short`:
  {"traces": <total>, "wells_without_rows": [<out_dir>, ...]} (0 and []
  when none); `latent_spec` and the contract digest are unchanged
  [contract amendment 3, 2026-11-17: amendment 2 had said "the provenance
  (the sidecar's latent_spec)", two different fields; the implementer's
  issue showed that latent_spec would change every real bank's digest and
  Block 9's version-1 check, so the provenance, where the final check's F4
  read its evidence]. The rows, ids and every other output are unchanged.
  [2026-11-17, the second final check's S1-S3 and F1, recorded:
  `wells_without_rows` is in the manifest's order; an included well left
  with no row keeps its label ids (Block 9 numbers the included wells'
  labels), so a donor or rep_group id may carry no row -- every consumer
  counts rows (SBI's within_group rule weights a group by its rows' pairs,
  cross_well and the diagnostics enumerate rows), so nothing is drawn from
  it; an empty archive (K = 0) stays refused by `real_source.
  read_real_trace`, the count being for 0 < K < W; the out_dir check counts
  components with split("/"), so an empty component (`a//b`) is not
  refused -- the extractor's manifests, written from folder names, hold
  none.]
  `per_class[c]["wells"]` keeps counting the wells with rows.
- The donor on the real arm [2026-11-17, the final check's S5, the
  orchestrator's reading of the consumer]: `donor` is the cohort map's donor
  (Block 9; without a map, the well). The SBI runner never splits the real
  bank: its donor-grouped split is applied to the simulated bank's donors
  alone (`hpc/joint/stage3/run_joint_arms.py` `grouped_split(sim["donor"],
  ...)` at SBI 88c32e5); on the real arm the donor is the unit of block 14's
  cross_well replicate pairs, of the diagnostics' counts and of the per-row
  file's group label. So LindDUP's two donors (D-144: the conditions) hold
  out nothing. The sentence "a culture is the unit that is never split" in
  this block's earlier reading is the simulated arm's.
- Library calls relied on: `cohort_manifest.read_manifest`,
  `sim_preprocessing_from_manifest`; `real_source.read_real_trace`;
  `latent_bank.build_sidecar`, `write_shard`.
- Test oracles: windows_of(30000, 18000) = [0], (36000) = [0, 18000],
  (60000) = [0, 18000, 36000], (17999) = []; on the fixture (two 300 s wells
  of class 0, one 600 s well of each other class, 9 subregions each) 18, 27
  and 27 windows, 9 below the floor (the 0.05 Hz well); each row's x equals
  the archive's slice [j W, (j + 1) W) exactly; cls, donor, well, batch (the
  sorted roots), subregion and window_idx as section 2.6; the sidecar's arm
  "R", theta (n, 0), generator_sha256 the manifest's digest; an existing
  shard, a missing archive and another manifest digest refuse.
  [amendment 2] a well whose traces are all shorter than W: no row, the
  class's count line and the well named, the sidecar's
  `provenance.too_short` = {"traces": 9, "wells_without_rows": [its
  out_dir]} and its digest unchanged, the other rows bit for bit those of
  the same fixture without that well; an out_dir `control` (one component)
  refused as above, also when the cohort map excludes that well.
- Data flow: consumes the frozen manifest; feeds arm A1's REAL_SHARDS.
- Confirmed: no (Q13)
- Status: tested. [Reopened 2026-11-17 by contract amendments 2 and 3 (F4,
  F5); smoke-tested again 2026-11-17 (merged 5935eb0): `test_81_real_too_
  short` (9 short traces and the well named; the provenance's `too_short`;
  latent_spec and the contract digest equal the uncut fixture's; 12 traces
  with a second well partly cut, that well not named) and `test_81_real_
  out_dir_refusals` (`control` and `70N30A/AraC_70N30A` refused, also with a
  cohort map excluding the well, before any archive is read); the cohort map
  suite 12/2 (its version-1 check unchanged); nine mutants caught
  `[SANDBOX 2026-11-17]`. Accepted deviations: each class's too-short lines
  follow its summary line; `<out_dir>` printed without quotes ("/"-normalised
  in the well line and `wells_without_rows`); components counted with
  split("/"); a cohort map's refusal still comes first; build_real's info
  gains `too_short`, `too_short_per_class`, `too_short_wells`.]

### Block 9: the cohort map of the real bank (added 2026-11-17; SBI D-148 (4), D-144..D-146; wave W3 of the SBI pipeline)

A project gives each well of its cohort a donor and a replicate pairing
group, and may leave wells out, through one file; the real bank (Block 8)
applies it. [the user's call of 2026-11-17, SBI D-148 (4): LindDUP's donor =
condition (D-144), pairing group = condition x batch (D-146), the five
copied wells of DATA_P/Batch4 left out (D-145); the file's format Claude's,
approved with the plan; Confirmed: yes 2026-11-17]

- Modules: `export_windows/cohort_map.py` (the contract's stub; the body),
  `export_windows/bank_real.py` (applies the map; `REAL_VERSION` 2),
  `export_windows/smoke_test_cohort_map.py` (new). The profile key
  `cohort_map` (`bank_plan_config.py`) is the contract's.
- The file: CSV, ASCII, comma-separated (the csv module), a header row;
  the required columns `out_dir`, `donor`, `rep_group`, `include`, in any
  order; any other column is allowed and ignored. One row per well of the
  manifest, matched on the manifest's `out_dir` with os.sep replaced by
  "/"; `donor` and `rep_group` non-empty labels (surrounding blanks
  stripped); `include` one of yes, no, true, false, 1, 0 (case-insensitive).
- Refusals (`CohortMapError`, printed by bank_real.py as `REFUSED: ...`): a
  required column missing; a row whose out_dir names no well of the manifest;
  a well with no row, or with two rows; an empty label; an include value
  outside the set; every well excluded; a non-ASCII file. [amendment 1,
  2026-11-17, from the implementer's report: also a row whose number of
  fields differs from the header's -- an unquoted comma in a free-text
  column, which would otherwise shift or drop values silently -- naming the
  line and both counts (a free-text field holding a comma must be quoted, as
  a spreadsheet writes it); [2026-11-17, the final check's S6, the code's
  behaviour recorded: a line of blanks only is a row of one field, so it is
  refused by the field-count rule; `latent_spec.cohort_map.excluded` lists
  the excluded out_dirs in the manifest's order of wells]; and the refusals
  the implementation added: a
  required column named twice, a line the csv module cannot parse, a missing
  file, a manifest without wells, a well without out_dir, an out_dir listed
  twice.]
- Ids: the donor ids are 0..D-1 in the sorted order of the distinct donor
  labels of the included wells, the rep_group ids 0..G-1 likewise.
- The bank (Block 8, amended): an excluded well contributes no row. For an
  included well w: `donor` = its donor id; a new array `rep_group` (n,)
  int64 = its rep_group id (the stage-1 contract's optional row array,
  SBI `hpc/joint/stage1/latent_bank.py` `OPTIONAL_ROW_ARRAYS`); `well` and
  `realisation_id` = w's index in the manifest, `batch`, `subregion`,
  `window_idx`, `cls` and x as before. Without a map (`cohort_map` null):
  `donor` = `well` = the manifest index (as before) and `rep_group` =
  `donor`; the rows are those of REAL_VERSION 1.
- The sidecar: `latent_spec` (inside the contract digest) gains
  `"cohort_map"`: null without a map, else {"sha256", "donor_labels",
  "rep_group_labels", "excluded": [out_dir, ...], "n_wells_included"};
  `per_class` and `n_wells` count the included wells only; `real_version` 2.
- Printed: before the per-class lines, `[real] cohort map <path> sha256
  <16 hex>: <k> of <n> wells excluded; <D> donors; <G> pairing groups` and
  one line `[real]   excluded <out_dir>` per excluded well; without a map
  `[real] cohort map: none (donor = rep_group = well)`. Last line
  unchanged: `REAL BANK OK`.
- Test oracles (`export_windows/smoke_test_cohort_map.py`): on Block 8's
  fixture (two 300 s wells of class 0, one 600 s well of each other class,
  9 subregions) with a map that excludes one class-0 well, gives the two
  other classes one donor label and two groups: the excluded well's rows
  absent; donor and rep_group ids by the sorted labels; every other row's x
  equal to the archive's slice, as Block 8's oracle; the shard passes the
  stage-1 `check_arrays` with its `rep_group`; the latent_spec block; the
  printed lines. Each refusal above on a small map. Without a map: rows
  identical to REAL_VERSION 1's and `rep_group` == `donor` == `well`.
- Regression: `smoke_test_bank_export.py` (Block 8's checks) passes with
  `cohort_map` null.
- Custom code: none (csv, hashlib).
- Status: tested 2026-11-17 (wave W3, merged 0c32a44, with amendment 1):
  `export_windows/smoke_test_cohort_map.py` 12 pass, 2 skip; the bank
  export suite 19 pass, 1 skip and the bank plan suite 41 pass, 2 skip, as
  at the contract commit; under a Python 3.11 venv 12/2, 18/2 (no torch),
  41/2; 33 mutants of the two modules, each caught `[SANDBOX 2026-11-17]`.
  Accepted deviations: the refusals added (a required column named twice, a
  line the csv module cannot parse, a missing file, a manifest without
  wells, a well without out_dir, an out_dir listed twice); only donor and
  rep_group are stripped; labels non-empty for excluded wells too; excluded
  wells are skipped before Block 8's per-well checks (their archives are not
  read; batch and class_roots still cover every manifest well); the map's
  lines print after the shard is written, before the per-class lines;
  bank_real.py refuses a stage-1 latent_bank without the optional rep_group
  (SBI 88c32e5). Not run on davinci.

### Block 10: partial topologies dropped whole (added 2026-11-17; SBI D-148 (5), D-143; wave W3 of the SBI pipeline)

A topology whose task was killed before every simulation dispatched on it
finished holds only the runs that ended first -- the quieter networks --
so the bank drops it whole. [the user's call of 2026-11-17, SBI D-143; the
rule's reading of the files from the ANN project's reply of 2026-11-17
(sec. 2.2); Confirmed: yes 2026-11-17]

- Modules: `export_windows/bank_plan_load.py` (`dispatch_size`,
  `raw_finished_counts`: the contract's stubs, the bodies),
  `export_windows/bank_plan.py` (the rule, the plan's record and lines),
  `export_windows/bank_export.py` (cuts the plan's kept topologies only),
  `export_windows/bank_plan_model.py` (if a helper belongs there),
  `export_windows/smoke_test_partial_topologies.py` (new). The profile key
  `drop_partial_topologies` is the contract's.
- The rule, with `drop_partial_topologies` true. For each task t of the
  record: K(t) = `_resolved_n_workers` x `n_params_per_worker` of the raw
  task's job_args.json (both positive integers, else the plan refuses
  naming the task and the key). For each folder `topo_<k>` of the raw task
  (`campaign_dir`), f(t, k) = the number of its `iter_<i>.json` files +
  the number of non-blank lines of its `_failures.jsonl` (0 without the
  file). Topology k is partial iff f(t, k) < K(t); f(t, k) > K(t) refuses
  (the task holds more runs than it dispatched). Every partial topology is
  removed from Top(t) and from E(t) before anything else is computed from
  them -- the donors (D-076), the seed groups and twins, the per-topology
  sample, the kept share, the shard layout, the counts -- so it gives no row
  and no donor. The record checks of Block 6.2 (n_topos and n_iters against
  REEXTRACTION_RECORD.json) are made on the full tree before the drop,
  unchanged.
- The plan records per task `partial_topos`: [{"topo": k, "finished": f,
  "expected": K}, ...] (sorted by k; empty list when none) and
  `n_dropped_partial` (its simulations: the detections of those topologies);
  `n_iters`, `topo_counts`, `positions_sha256` and the layout are those of
  the kept topologies; the plan's top level records
  `drop_partial_topologies` true and the totals. Printed: `[plan] partial
  topologies (drop_partial_topologies): <n> dropped in <m> task(s), <s>
  simulations; bank_plan.json tasks[].partial_topos` and the first ten, one
  per line `[plan]   <task> topo <k>: <f> of <K>`.
- With `drop_partial_topologies` false nothing is read beyond what the
  parent commit reads and the plan's JSON is the parent commit's
  (regression), with the line `[plan] partial topologies: not checked
  (drop_partial_topologies false)`. [2026-11-17, the final check's S4: "the
  parent commit" is the wave's contract commit ae71f33. Against a plan
  written before the wave (4955e8d or earlier) every plan now differs by the
  two profile keys `cohort_map` and `drop_partial_topologies`, so its digest
  differs and a bank folder holding a pre-wave plan's markers refuses a
  re-planned run (one folder, one plan, Block 7). No such folder is in use:
  LindDUP's banks are new folders; Giulia's `giulia_real` (planned before
  the wave) is rebuilt into an emptied or new folder if Giulia is re-planned
  (SBI D-117 deleted its simulated bank).]
- The export (Block 7.1): it re-loads each task as now, removes from its
  Top(t) and E(t) the topologies its plan entry lists in `partial_topos`
  (a listed topology absent from its tree refuses), then compares
  `positions_sha256` and cuts the chunks; a dropped topology's simulations
  are in no shard. The gate (Block 7.3) is unchanged: it compares with the
  plan's post-drop counts.
- Test oracles (`export_windows/smoke_test_partial_topologies.py`, on the
  bank-plan fixture with K = 4 per topology): topologies with 4 json; 3 json
  and 1 failure line (complete); 2 json (partial); 0 json with
  topology_meta.json (partial, in E(t) if it has no detection); the plan
  drops exactly the partial ones, their donors are absent, the counts and
  the digest are the kept ones'; a topology with 5 refuses; a job_args
  without `n_params_per_worker` refuses with true and is not read with
  false; the export's shards hold no row of a dropped topology and the gate
  passes; with false the plan's JSON equals the parent commit's byte for
  byte on the same fixture.
- Regression: `smoke_test_bank_plan.py` and `smoke_test_bank_export.py`
  pass (their profiles say false).
- Custom code: none.
- Status: tested 2026-11-17 (wave W3, merged 99c9af1):
  `export_windows/smoke_test_partial_topologies.py` 11 pass, 2 skip; the
  bank plan suite 41 pass, 2 skip and the export suite 19 pass, 1 skip, as
  at the contract commit; with false the plan's JSON byte-identical to the
  parent commit's on two fixtures (`created`, `git`, `free_space` pinned);
  nine mutations, each caught `[SANDBOX 2026-11-17]`. Accepted deviations:
  per-task n_topos and empty_topos recorded post-drop (the export rebuilds
  the record's counts for 6.2's full-tree check); the totals
  `n_partial_topos`, `n_partial_tasks`, `n_dropped_partial`; with true the
  raw task's topology folders must be exactly Top(t) and E(t) (else the plan
  refuses, naming both sides); an empty bank after the drop refuses; refused
  tasks reported in Block 6.2's format; a positive integer is a JSON integer
  >= 1; the scan carries a `# Custom:` note. Not run on davinci.

### Block 11: the upper rate threshold `mfr_max` on the real arm (added 2026-12-01; SBI D-214, D-225, D-227, D-226; wave P of the tool's plan)

The user's decision D-214 ("Upper rate threshold. Make it enter also the model extraction"), with the rule
confirmed in D-225 and its reach on simulated data settled in D-227 (as D-005: applied on the real arm,
recorded and never applied on the simulated arm). The tool's own extraction already applies it
(`sbitool/windows.py` `subregions`, the tool's block 63, key `mfr_max_hz`); this block brings the same rule to
this repository's real extraction, so that a model and the recordings it is applied to are cut by one rule.

- Rule. For a well recorded for T_rec seconds, let N_e be the number of spikes of electrode e over the whole
  recording and MFR_e = N_e / T_rec [Hz]. With theta_lo = `mfr_threshold` [Hz] and theta_hi = `mfr_max` [Hz]
  or none, electrode e is VALID iff theta_lo <= MFR_e and (theta_hi is none or MFR_e <= theta_hi): both ends
  inclusive. Everything downstream of the valid set (the ranking by (MFR_e descending, index ascending), the
  greedy disjoint partition into C = `n_subsets` subregions of E = `electrodes_per_subset`, the pooled trace)
  is unchanged. `mfr_max` none is today's rule exactly.
- Compatibility (the constraint every item below serves). A cohort whose `mfr_max` is none produces, byte for
  byte, what it produces at `0ff531d`: the same `extraction_flags.sh` line, the same fragment
  (`traces_meta.json`), the same archive keys, the same cohort manifest and digest; and every archive and
  manifest written before this block stays valid against such a cohort. So `mfr_max` is an OPTIONAL
  preprocessing field: it is written only where it is set, and an absent key means none.
- Modules and interface:
  - `hpc/dsn/cohort.py` of Simulation-Based-Inference, branch `sci/pipeline` (that repository's SPEC, Block 77):
    `CohortConfig.mfr_max: Optional[float] = None`; `__post_init__` refuses a value that is not none and is
    below `mfr_threshold` or not finite (`ValueError`, naming both values).
  - `cohort_config.py`: `OPTIONAL_PREPROCESSING_FIELDS = ("mfr_max",)`; `PREPROCESSING_FIELDS` unchanged;
    `preprocessing_dict(cohort)` holds `"mfr_max": float` only when the cohort's is not none;
    `build_extra_flags(cohort)` appends ` --mfr-max %.10g` only then. Against a `CohortConfig` class that has no
    `mfr_max` field (an older DSN tree) the value is none (`getattr(cohort, "mfr_max", None)`).
  - `extractor/channel_subset_extraction.py`: `partition_subregions(coords, mfrs, n_subsets=9,
    electrodes_per_subset=9, mfr_threshold=0.1, mfr_max=None)` applies the rule; its second return value,
    `discarded`, is the sorted indices of every electrode that is not valid (below theta_lo or above theta_hi);
    the functions that call it take and pass `mfr_max=None` likewise. `InsufficientElectrodesError`'s message
    counts the electrodes left out above theta_hi when there are any.
  - `extractor/run_channel_subset_extraction.py`: `--mfr-max` (float, default none); recorded in the fragment
    and the archive under the key `mfr_max` only when given.
  - `extractor/probe_ptrain_tree.py`: `--mfr-max` and the cohort block's `mfr_max` (same precedence as
    `mfr_threshold`); its count of valid electrodes per well uses the rule; printed and written when set.
  - `cohort_manifest.py`: the manifest's `preprocessing` holds `mfr_max` only when the cohort's is set; the
    fragments must agree with the plan and with each other on it (absent = none; a mismatch raises
    `ManifestError` as for any gating field); `assert_archive_matches_manifest` compares it the same way (an
    archive without the key against a manifest with it, or the reverse, is a mismatch and raises);
    the manifest's lists of field roles name it (`GATING_REAL`-like role on the real arm, recorded on the
    simulated arm) only when it is held. `sim_preprocessing_from_manifest(manifest)` returns it in its
    `recorded` dict when the manifest holds it (D-227: recorded, never applied). `MANIFEST_VERSION` stays 1.
  - `raster/raster_data.py`: the active set V of a well is the valid set of the rule above when the manifest
    holds `mfr_max` (today: MFR_e >= `mfr_threshold`); the common-preprocessing check carries `mfr_max` when
    held. (The figure's title text is `raster/raster_plot.py`'s and is not changed by this block: reported
    as NOT DONE.)
- Not changed, and why: the simulated arm applies nothing (D-227); `hpc/gate_run.py`'s `--min_rate` on
  `sci/pipeline` is a selection of simulated rows, which D-227 leaves undecided; `real_cohort_filter.py` reads
  no rate.
- Validation (a new suite `smoke_test_mfr_max.py`, synthetic data, seeded; each check prints one line):
  - T11a the rule: on a seeded set of (coords, mfrs), `partition_subregions(..., mfr_max=h)` equals
    `partition_subregions` called without `mfr_max` on the mfrs restricted to MFR_e <= h (same subregions, in
    order), `discarded` is exactly the complement of the valid set, an electrode with MFR_e == h is valid and
    one with MFR_e == theta_lo is valid; `mfr_max=None` equals the call without the argument.
  - T11b byte identity without it: for a cohort with `mfr_max` none, `build_extra_flags`, `preprocessing_dict`,
    a fragment, an archive's key set and a built manifest (its bytes and digest) equal those made by the code
    at `0ff531d` (taken with `git show 0ff531d:<file>` into a temporary folder, or by fixed expected strings
    for the flags line of the tracked `extraction_flags.sh`).
  - T11c with it: the flags line ends with ` --mfr-max <value>`; the fragment, the archive and the manifest
    hold `mfr_max`; a full run of the real extraction on a synthetic well with one electrode above theta_hi
    leaves that electrode out of every subregion and lists it in `discarded`.
  - T11d gating: an archive without `mfr_max` against a manifest with it, the reverse, and two different
    values each raise; equal values pass; two fragments that differ on it refuse the manifest.
  - T11e the simulated arm: `sim_preprocessing_from_manifest` returns `mfr_max` in `recorded` when held, the
    same four values as before otherwise, and no function of the simulated export changes a trace with it
    (the row built with and without the key in the manifest is identical).
  - T11f the cohort class: none is accepted; a value below `mfr_threshold`, NaN and inf are refused.
  - The existing suites (`smoke_test_cohort_manifest.py`, `smoke_test_real_source.py`,
    `smoke_test_real_cohort_filter.py`, `smoke_test_sbi_export.py`, `smoke_test_trim.py`, the raster's and the
    extractor's own) pass unchanged.
- Depends on: Blocks 1 to 5 of this file; Simulation-Based-Inference `sci/pipeline` Block 77.
- Settled at the gate (2026-12-01; SBI D-231; the implementer's report):
  - `cohort_config.cohort_mfr_max(cohort)` (public): the value as a float or None, None against a cohort class
    without the field. The flags line puts ` --mfr-max` last, after the ptrain flags when present.
  - The extraction's command line refuses `--mfr-max` not finite or below `--mfr-threshold` before any I/O;
    `partition_subregions` itself does not validate it. `EXTRACTOR_VERSION` unchanged (version 4): the key's
    presence is the mark.
  - The manifest: `mfr_max` is appended to `gating.real` and `gating.sim_recorded` only when held; fragments
    are compared with absent = None.
  - `raster/raster_data.py`: `CohortInfo` and `SpikeTable` gain `mfr_max` as their last field (None); the cache
    stores and compares it only when set.
  - WITH THE DSN TREE: `ExperimentConfig.to_json` on `sci/pipeline` (dataclasses.asdict) now writes
    `"mfr_max": null` into every cohort block it serialises (refit configurations, a checkpoint's embedded
    configuration). With matched versions nothing refuses it. An Sbi-extractor paired with a DSN tree OLDER
    than Block 77 refuses such a file ("unknown field"): pull the two repositories together.
  - NOT DONE: the raster figure's title text (`raster/raster_plot.py`) still names only the lower threshold;
    `extractor/channel_subset_viz.py` has no `--mfr-max` flag (it runs with none).
- Status: implemented 2026-12-01 (wave P, an implementer agent; `53c42d6`); verified: `smoke_test_mfr_max.py`
  6 of 6 (the implementer's run and the orchestrator's at the gate, after the merge with Block 12): T11b
  compares against the code at `0ff531d` run in a subprocess (flags, fragments' bytes, archives' keys and
  arrays, the manifest's bytes and digest; the two tracked flags files regenerated byte for byte). Existing
  suites: cohort_manifest 18/18, real_source 9/9, sbi_export 12 pass (6 skipped: need simulation data), trim
  6/6, raster 12/12, the extractor's own pass. NOT RUN HERE: `smoke_test_real_cohort_filter.py` (no parquet
  library in the session). `extractor/smoke_test_ptrain_formats.py` fails 5 of 73 (F13h to F13l) identically
  on the code before this block: its checks read the last line of stdout+stderr, which in this session's
  scipy is a warning line; not caused by this block, not fixed.

### Block 12: the banks' sidecars record the extraction (added 2026-12-01; SBI D-227, D-226; wave P of the tool's plan)

The tool's export (`sbitool/export.py`, the tool's block 61) compares a model's extraction with the bank it
was trained on wherever the bank's sidecar holds `provenance.extraction`; no bank records it yet. This block
writes it. `provenance` is outside the contract digest (`latent_bank.build_sidecar`'s `extra`), so no
digest, no plan and no row changes.

- Interface. Every shard's sidecar written by the two modules below holds
  `provenance["extraction"] = {"gaussian_window_s": float, "mfr_threshold_hz": float, "mfr_max_hz": float or
  null, "rate_rule": str}`:
  - `gaussian_window_s` [s]: the smoothing width sigma_sm the rows were built with (the plan's
    `window.sigma_sm` in `bank_export.py`; the cohort manifest's `preprocessing.gaussian_window` in
    `bank_real.py`).
  - `mfr_threshold_hz`, `mfr_max_hz` [Hz]: the cohort manifest's `preprocessing.mfr_threshold` and
    `preprocessing.get("mfr_max")` (null when the manifest has no upper threshold, Block 11).
  - `rate_rule`: `"applied"` in `bank_real.py` (the real arm's electrodes were selected by the two
    thresholds), `"recorded, not applied"` in `bank_export.py` (D-227, D-005). These two strings are the
    tool's constants and are compared literally.
- Modules: `export_windows/bank_real.py` (the manifest is already read there);
  `export_windows/bank_export.py` (reads the cohort manifest named by the plan's `inputs.cohort_manifest`,
  whose sha256 the export already checks against the plan, once per task, for the two thresholds; the
  smoothing width is the plan's own value and must equal the manifest's `gaussian_window`, else the export
  refuses as for any input that does not match the plan).
- Not changed: the plan's bytes and schema, the contract fields and digests, the rows, the markers. A bank
  written before this block has no `provenance.extraction`, which the tool reads as "not compared".
  `hpc/joint/stage1/build_latent_bank.py` on `sci/pipeline` (the bench bank) is NOT changed: its rows come
  from a latent generator with no electrodes, no rate rule and no smoothing of spikes, so it has no
  extraction to record [orchestrator, 2026-12-01; the tool's plan had listed it].
- Validation (a new suite `export_windows/smoke_test_bank_extraction_provenance.py`, on the fixtures of
  `bank_plan_fixture.py`):
  - T12a a simulated bank's every sidecar holds the four keys with the plan's sigma_sm, the manifest's
    thresholds and `"recorded, not applied"`; with a manifest that has `mfr_max`, `mfr_max_hz` is that value,
    without, null.
  - T12b the real bank's sidecar likewise with `"applied"`.
  - T12c nothing else moved: for the same fixture the contract digest, the arrays and every other
    provenance key of each shard equal those written by the code at `0ff531d` (host and time aside).
  - T12d the tool reads it: `sbitool.export.compare_with_bank` (branch `sci/tool`, if importable in the
    session: `PYTHONPATH` to a checkout; SKIP with the reason otherwise) on a configuration equal to the
    sidecar gives "equal" on the three values for the real bank and "not compared" on the two rates for the
    simulated one.
  - `smoke_test_bank_export.py`, `smoke_test_bank_plan.py`, `smoke_test_cohort_map.py`,
    `smoke_test_partial_topologies.py` pass unchanged.
- Depends on: Blocks 7, 8; Block 11 only through the manifest key `mfr_max` (read with `.get`).
- Settled at the gate (2026-12-01; SBI D-231): the two strings and the builder
  `extraction_provenance(manifest, gaussian_window_s, rate_rule)` live in `bank_export.py`, which `bank_real.py`
  imports; `plan_extraction(plan)` reads the manifest once per task. The refusal on a smoothing width that
  differs from the manifest's can only fire on a plan edited and resealed by hand (a normal plan takes the
  value from the manifest): kept as a guard, tested by such a plan. The tool's outcome for the simulated
  bank's rates is its "recorded by the bank, not applied to simulated data".
- Status: implemented 2026-12-01 (wave P, an implementer agent; `0b75089`); verified:
  `export_windows/smoke_test_bank_extraction_provenance.py` 4 of 4 (the implementer's run and the
  orchestrator's at the gate, twice, the second after the merge with Block 11); T12c against the code at
  `0ff531d`: contract digests, arrays and every other provenance key equal. bank_export 22 pass, bank_plan 41
  pass, cohort_map 11 pass, partial_topologies 10 pass (their skips are the ones they had before).

### Block 13: the simulated bank's pooling (added 2026-12-04; SBI D-257 (2), D-262; the LindDUP retraining)

The window test of SBI (`specs/LINDDUP_WINDOW_TEST.md` on SBI `sci/window_test`, D-257) pools a
recorded window by dividing each electrode's trace by its own mean in the window before the average
(its x^N, eq. (W8)). The retraining (D-262) needs the simulated bank pooled the same way. This block adds
the choice to the simulated bank, as an optional profile key; the default changes nothing.

- The key. `pooling` in the bank profile (`bank_plan_config.BankPlanConfig`), one of `"mean"` (the
  default; absent = `"mean"`) and `"normalised"`; any other value refused (ConfigError). The plan's
  `window` block holds `"pooling": "normalised"` only when it is `"normalised"`: a profile without the key,
  or with `"mean"`, gives a plan byte for byte equal to the one written before this block (the
  `mfr_max` pattern of Block 11). The export reads `plan["window"].get("pooling", "mean")`.
- The mathematics, for one simulation (one window, the whole run: K = int(T / Delta_t) = W bins, D-041),
  its n_e electrodes e (D-043) and their detected spike times S_e (det_t of det_ch == e):
  - (N1) c_e[k] = |S_e intersect [k Delta_t, (k+1) Delta_t)|, k = 0..K-1 (np.histogram on the edges
    arange(K+1) Delta_t, the last bin closed, as compute_ifr_trace).
  - (N2) s_e = the DSN tree's compute_ifr_trace on the single electrode e (`reference_compute_ifr_trace`
    with one group), as float64: spikes per bin.
  - (N3) m_e = (1/K) sum_k c_e[k]; F = {e : m_e > 0}; n_F = |F|.
  - (N4) `"mean"`: x = (1/n_e) sum_e s_e, cast to float32 -- today's `build_pooled_ifr` (per-electrode
    mean, spikes per bin per electrode), unchanged.
  - (N5) `"normalised"`: x[k] = (1/n_F) sum_{e in F} s_e[k] / m_e, cast to float32: each firing
    electrode's trace divided by its own mean count, then averaged over the firing electrodes;
    dimensionless, mean 1 up to the smoothing's leakage at the run's two ends (none: mode "reflect").
    This is SBI's x^N (W8) for one window of W = K bins.
  - (N6) The floor (D-075) is decided on the mean pooling's rate in every case: rate = mean_rate_hz of
    the (N4) x, so a `"normalised"` bank keeps exactly the rows a `"mean"` bank of the same plan keeps,
    and n_F = 0 (no detection) is always below the floor (rate 0) and dropped; `kept` and `rate_hz` of the
    marker are those of (N4).
- Interface. `sim_observable.build_normalised_ifr(spike_times_s, n_electrodes, T, dt, sigma_sm) ->
  np.ndarray (K,) float32` implements (N1)-(N5) (raises ValueError for n_F = 0);
  `bank_row.window_from_detections(det_t, det_ch, n_e, T, dt, sigma_sm, pooling="mean")` returns (N4)
  or (N5); `bank_row.build_row(..., pooling="mean")` computes the rate from (N4) and x from the pooling;
  `bank_export.export_task` passes the plan's pooling through.
- The sidecar. `scale_convention` is `"per_electrode_mean"` (`bank_export.SCALE_CONVENTION`, unchanged)
  for `"mean"`, and `"per_electrode_normalised"` (`bank_export.SCALE_CONVENTION_NORMALISED`, new) for
  `"normalised"`: a contract field, so a normalised bank has its own contract digest and cannot be
  concatenated with a mean bank. `provenance["pooling"]` = `"normalised"` is written only for a normalised
  bank (outside the digest).
- Not changed: launch_bank.sh, the gate, the markers' schema, the real bank (bank_real.py), every bank
  written with `"mean"`.
- Validation (a new suite `export_windows/smoke_test_bank_pooling.py`, on `bank_plan_fixture.py`'s
  fixtures):
  - T13a known answer: n_e identical spike trains give x = s / m (one electrode's trace over its mean);
    every electrode's counts doubled exactly (each spike repeated) leaves (N5) unchanged, changes (N4).
  - T13b reference: (N5) equals SBI's `wt_pool.pool_windows(counts, smoothed, W=K, pool="N")` on the same
    spike times (SBI `hpc/pipeline/projects/linddup/window_test/wt_pool.py`, imported from the checkout
    named by the environment variable `SBI_WINDOW_TEST_DIR`; SKIP with the reason when it is not set or not
    importable), max |difference| <= 1e-5 x max(x) (float32 rounding of the two paths).
  - T13c nothing else moved: a profile without `pooling` and one with `"mean"` give the plan's bytes and,
    for the fixture's tasks, the shards' arrays and contract digests equal to the code at `78ec33a`.
  - T13d a `"normalised"` plan of the same fixture keeps the same rows (theta, ids, markers' kept counts)
    as the `"mean"` plan, every kept x is finite with mean within 2 % of 1 (the fixture's runs; the
    tolerance from the smoothing's float32 rounding only, mode reflect), the sidecar's scale_convention is
    `"per_electrode_normalised"`, and the gate accepts the bank.
  - T13e refusals: `pooling` "sum" in the profile (ConfigError); a hand-edited plan whose window.pooling is
    unknown (ExportError).
  - `smoke_test_bank_export.py`, `smoke_test_bank_plan.py`, `smoke_test_bank_extraction_provenance.py`,
    `smoke_test_partial_topologies.py`, `smoke_test_cohort_map.py` pass unchanged.
- Depends on: Blocks 6.x (the profile and the plan), 7.1-7.2 (the rows and the export).
- Status: implemented 2026-12-04 (an implementer agent, Sonnet, SBI D-259/D-262; `cbd0445`, merged `26fa614`); smoke `export_windows/smoke_test_bank_pooling.py` 5 of 5 (the implementer's run and the orchestrator's at the gate; T13b against SBI's wt_pool: max difference 0); the five existing suites unchanged; final check `specs/test_reports/2026-12-04_1944_incremental.md` PASS WITH ISSUES (F1-F3 MINOR/NOTE, accepted; tests on `tester/2026-12-04_1944`).

## 6. Pipeline entry points

Setup in a fresh environment (cloud sandbox or laptop):

    git clone https://github.com/Leonardodm00/Simulation-Based-Inference.git ../Simulation-Based-Inference
    git clone https://github.com/Leonardodm00/Astro-Neuron-Network.git ../Astro-Neuron-Network
    export SBI_HPC_DIR=$(cd ../Simulation-Based-Inference/hpc && pwd)
    export SIM_MAIN_DIR=$(cd ../Astro-Neuron-Network/hpc/Phenomenological_finalv1 && pwd)
    export MPLBACKEND=Agg
    pip install numpy scipy pyarrow torch matplotlib

Both public repositories are used at the head of their default branch; record
their commit hashes.

| Command | Purpose | Minimal configuration for testing | Expected runtime |
|---|---|---|---|
| `python smoke_test_sbi_export.py` | the existing smoke tests | setup above | < 2 min |
| `python example_export.py --mode synthetic --out <dir>/sbi_demo_0000 --n_sims 16` | end-to-end run without data | setup above; `<dir>` outside the repository | < 1 min |

Both commands ran to completion with this setup in a cloud sandbox on
2026-10-06.

Block 6 (added 2026-10-09; the same setup, plus `SBI_HPC_DIR` for
`cohort_manifest.py`'s DSN-tree imports):

| Command | Purpose | Minimal configuration for testing | Expected runtime |
|---|---|---|---|
| `python3 export_windows/smoke_test_bank_plan.py` | Block 6's smoke tests, on a fixture written to a temporary folder (its own stand-in registry) | setup above | < 1 min |

Blocks 7 and 8 (added 2026-10-10; the same setup; `SBI_HPC_DIR` must hold
`joint/stage1/latent_bank.py`, Simulation-Based-Inference at `9fcbc88` or
later [2026-11-17: at `88c32e5` or later for Block 8 since Block 9 -- the real
shard's `rep_group` is the stage-1 contract's optional array; with an older
`latent_bank` bank_real.py refuses, naming the commit]):

| Command | Purpose | Minimal configuration for testing | Expected runtime |
|---|---|---|---|
| `python3 export_windows/smoke_test_bank_export.py` | Blocks 7 and 8: the export, the array element, the gate, the launcher (fake qsub and conda) and the real bank, on the fixture; since 2026-10-29 (b) the job protocol (D-113, `test_75`) | setup above, SBI_HPC_DIR at or after D-113; bash | < 2 min |
| `python3 export_windows/bank_plan.py --profile <json>` | the plan step | a profile from `bank_plan_fixture.write_profile` | < 10 s on the fixture |
| `python3 export_windows/bank_task.py --plan <plan> --task-index N` | one task | after the plan | < 10 s per fixture task |
| `python3 export_windows/bank_gate.py --plan <plan>` | the gate and the record | after every task | < 10 s on the fixture |
| `python3 export_windows/bank_real.py --profile <json>` | the real bank | the fixture's profile | < 10 s |

On davinci the sequence is `launch_bank.sh plan`, `test`, `array`, then the
gate's line, then `real` (the launcher's header).

## 7. Not executable in the sandbox

- A real campaign export: the trained checkpoint and the campaign directories
  live on the cluster. Substitute: the demo backbone (or a checkpoint saved
  from it) and a small fabricated campaign directory with the npz schema of
  section 3.
- The real-recording arm (extractor/): out of coverage.
- A8 and A10: cross-file properties of a set of shards.
- GPU execution: everything runs on CPU here.
- Blocks 6-8 on the real record and cohort: the record, the detections
  (about 1.26 million files), the freeze, the frozen manifest and the real
  archives live on the cluster. Substitute: the smoke fixture (three tasks
  in two O_N boxes, one twin pair with a shared, an unshared and a disjoint
  topology; four real wells in three classes), with a stand-in registry of
  the hhgap registry's shape.
- LindDUP's inputs (amended 2026-10-29): the MEAMA campaign and its
  re-detections live on davinci, and the MEAMA sweep source that writes
  stoa_gate_p is not in the Astro-Neuron-Network repository at `d0ced88`
  (only its test, `hpc/Phenomenological_finalv1/smoke_test_stoa_gate.py`,
  and the launchers under `MEAMA/` are). The key names (stoa_gate_p in the
  raw iteration files; stoa_gate_lo and stoa_gate_hi in job_args.json) are
  read from that test and those launchers, not from the data. Substitute:
  the gate fixture (`bank_plan_fixture.write_fixture(root, gate=...)`); the
  names are checked on the data by a read-only look at the campaign before
  the bank is planned.
- The PBS submission (Block 7.4): run here with a fake qsub that records its
  arguments and a fake conda; the scheduler itself, the queue's limits and
  the walltime per task are measured on davinci by the launcher's `test`
  mode. The job protocol (amended 2026-10-29 (b)): a node without conda is
  modelled by a PATH without any `conda` and an environment folder whose
  `bin/python` runs the suite's interpreter; davinci's real nodes, conda
  hooks and activate.d scripts are not.
- Training on the banks: `run_joint_arms.py --dry-run` reads the fixture's
  banks (3 shards, 24 rows, W 18000, d_theta 23; 72 real rows); a training
  element stops where the runner builds its prior from the bench's
  latent_spec (`run_joint_arms.py:390` at SBI `9fcbc88`), until B6.

## 8. Open questions

- Q4 (raised 2026-10-06): batch-size invariance of Z: exact, or within float32
  rounding?
- Q5 (raised 2026-10-06): the decision log (D-061, D-063, D-064 are cited in
  commits) is not in this repository. Which decisions constrain the covered
  files and should be stated in section 4?

Raised 2026-10-09 for Block 6, each with Claude's proposal; open until the
user confirms:

- Q6: which simulation per topology is sampled. Proposed: one iteration
  drawn uniformly, seeded per donor key, so that both sides of a twin pair
  are read at the same index (section 2.5). Alternative: the lowest index.
- Q7: the floor at exactly 18 spikes. Proposed: compare r with
  floor_hz * (1 - 1e-6), so that float32 rounding cannot drop a window of
  18 spikes; equivalently, at least 18 detections in [0, 180) s. The same
  rule then binds B5.2's filter.
- Q8: the estimator of the kept share. Proposed: the row-weighted share
  p_hat of section 2.5 with a 95% percentile bootstrap interval over donors
  (2000 resamples; revised 2026-10-10 from "over topologies", so that the two
  sides of a twin pair are not resampled as independent draws). Alternative:
  the unweighted share of topologies.
- Q9 (an observation for the triage of Blocks 1 and 5): section 3's
  detection row predates the G2 tools. At ANN `d0ced88` a `mea_iter` file
  stores det_t as float32 and det_ch as int32, and carries conn_prob,
  iter_idx, noise_entropy and the G2 noise scheme in meta_json
  (`process_campaign.py:274-293`). Block 6 states those types; Blocks 1 and
  5 are unchanged until reviewed.

Raised 2026-10-10 for Blocks 6-8, each with Claude's proposal (implemented
as proposed; open until the user confirms):

- Q10: the simulated rows' id fields. Proposed (section 2.6): well = the
  task's index in the record; batch = the campaign version; realisation_id =
  seed_run; window_idx = the iteration index; cls = -1; nu = zeros;
  subregion 0. Only donor is decided (D-076); the runner reads donor (the
  split) and, on the real arm, cls and donor (the replicate pairs).
- Q11: theta is stored in the unit box, coord "unit_box", with bounds_theta
  the declared box in each axis's physical coordinate, so that a prior on
  the unit box is D-078's box. B6 reads it; the alternative is theta in the
  physical coordinate with coord "physical" (the plan's bounds unchanged).
- Q12: rows_per_shard = 10000 (at most 0.72 GB of float32 windows in one
  task's memory, before compression), bytes_sample_rows = 500, and the donor
  numbering by sorted (seed key, topology) keys.
- Q13: the real bank's id fields. Proposed: donor = well = realisation_id =
  the well's index in the frozen manifest (a culture is never split, and its
  windows form the replicate pairs); batch = the index of its class root;
  cls = the index of its class in the manifest's classes.
- Q14: one bank_root per plan, and no written bank overwritten (sections 2.6
  and Block 8): a second plan, or a re-run of the real mode, needs another
  folder or the old bank moved aside by the user.

Resolved by the author on 2026-10-06:

- Q1: a spike at exactly t = K Delta_t is not part of the contract
  (section 2.1).
- Q2: rule 1 is ">= 1", decided robustly to floating-point rounding
  (section 2.2).
- Q3: count conservation is part of the contract (section 2.1).
