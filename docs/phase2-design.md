# Phase 2 design: Sionna SNR traces → ns-3 3-slice scenario → warning-driven slicing

Status (2026-12-26): single gNB = no-go (§7); second gNB = go, but prediction adds ≈ 0.1 pp over
reacting (§8.4). No RL. Design + minimal coupling from 2026-12-25. Phase-0 reference: `sim/beamslice-baseline`
(unchanged). Phase-2 program: `sim/beamslice-phase2/beamslice-phase2.cc`.

**Main finding (kept as such): with dual connectivity, prediction is about equal to reactive
switching.** One 100 ms window of 96 per seed in ns-3, 0.11 pp in the trace-level estimate; the reasons
and limits are in §8.4.

## 1. Goal and question

Phase 1 produced a drop predictor (docs/phase1-model.md §7.25: LightGBM-window + hybrid TCN
ensemble). Phase 2 asks whether **warnings of a link drop 100–300 ms ahead** reduce URLLC SLA
violations in the ns-3 3-slice scenario (docs/scenario.md), at an acceptable eMBB / mMTC
cost, compared with static sharing and a reactive controller.

Before any learning (no RL), a **go/no-go test with perfect (oracle) warnings** bounds the
benefit: if even perfect warnings do not help with the available actions, a predictor cannot
either.

## 2. How the Sionna traces drive ns-3

- **Source:** a held-out Sionna run (default `test_cars`, never a training split, never
  `test_etoile_final`): per UE, the true best-beam SNR every 10 ms, the blockage label and
  the observable drop state. Exporter: `experiments/phase2/export_trace.py` → CSV, one row
  per 10 ms step (`att0..att11, drop0..drop11, obs0..obs11`).
- **UE mapping:** URLLC robot i ← trace UE i of run A; eMBB pedestrian i ← trace UE i of run
  B (two runs, so the two slices do not share blockages); mMTC sensors: no trace (static,
  near the gNB).
- **Coupling:** `TraceAttenuationLossModel`, a scalar `PropagationLossModel` chained in front
  of the 3GPP UMi loss model on the band's spectrum channel
  (`band.GetBwpAt(0,0)->GetChannel()->AddPropagationLossModel`). For a link with a traced UE
  it subtracts `att(t) + offset` dB, where att(t) = (UE's unblocked median best SNR) −
  (best SNR at t). The attenuation applies to the whole link, every beam equally. That is
  what a Sionna blockage is (§7.11 of phase1-model: a labelled drop is a drop of every
  beam), so ideal CellScan beamforming still picks the best beam, at the attenuated level.
  DL and UL are both affected.
- **Absolute alignment:** ns-3's own geometry gives per-UE SINRs from about −15 to +70 dB,
  unrelated to the Sionna levels (40–53 dB unblocked, down to −50 dB blocked). A calibration
  run per seed without the trace measures each UE's median ns-3 SINR. offset = that median
  − the trace's unblocked level, so the ns-3 SINR follows the trace's absolute SNR (§5).
- **Time:** step-hold at 10 ms; `--traceOffsetMs` selects the trace window. The 10 s window
  with the most URLLC drop onsets is used: trace 2–12 s, 8 onsets, 940 blocked UE-steps.

## 3. How warnings reach the xApp, and what the xApp can do

Target architecture (O-RAN-like, as docs/scenario.md §4):

1. The near-RT RIC (ns3-ai, Python side) receives, every 10 ms, the per-UE drop
   probabilities of the phase-1 model, computed from the E2 measurement report (held SSB
   sweep + serving SNR). The predictor runs in the RIC, not in ns-3.
2. The xApp turns probabilities into warnings with the per-site calibrated thresholds
   (phase1-model §7.21/7.23).
3. The xApp acts on the scheduler through E2 control.

For the go/no-go, warnings come straight from the trace (`--policy oracle`: a drop onset
within the next `--warnMs` = 200 ms, or in drop now), with no RIC round trip. ns3-ai is
needed only once a learned predictor is in the loop.

**Actions available in the phase-2 program** (`BoostPfScheduler`, a subclass of 5G-LENA's
OFDMA PF scheduler), applied to the warned URLLC UEs:
- **priority:** warned UEs are served first in every slot (a dynamic, per-UE share of RBs
  taken from eMBB);
- **mcs:** a DL MCS lowered by `--mcsBackoff` steps (more robust transport blocks before
  and during the fade);
- **both.**

**RB quotas per slice** (docs/scenario.md §4: a share of RBs per slice every 100 ms, PF
inside each slice) are the general form of "priority". A full quota scheduler is planned
after the go/no-go. Priority is its upper bound for URLLC: URLLC takes every RB it needs.

## 4. Controllers compared in the go/no-go

| controller | warning source | action |
|---|---|---|
| static | none | PF, no boost (phase-0 behaviour) |
| reactive | observable drop state (what the gNB measures), kept `--holdMs` = 200 ms after | priority |
| oracle-priority | true future drop onsets (perfect warnings, 200 ms ahead) | priority |
| oracle-mcs | same | MCS backoff 4 |
| oracle-both | same | priority + MCS backoff |

Metrics (per 100 ms window, docs/scenario.md §5–6): URLLC SLA violation rate (p99 ≤ 5 ms and
no lost packet), eMBB violation rate and throughput, mMTC violation rate. Seeds 1–3, the same
seeds for every controller (paired).

## 5. Risks and fallbacks

| risk | effect | fallback |
|---|---|---|
| ns-3 is slow (≈ 60 × real time with 42 UEs) | 60 s runs take ≈ 1 h | 10 s windows chosen for blockage density; 4 runs in parallel; fewer mMTC UEs if needed |
| SINR level mismatch (ns-3 geometry vs Sionna) | blockages too shallow or too deep in ns-3 | per-UE calibration offset (§2); report the SINR-vs-trace error |
| the action cannot reach the cause | a URLLC loss in a deep fade is a radio loss; more RBs do not help | MCS backoff, PDCP duplication over a second link, handover / dual connectivity (needs a 2nd gNB) |
| warnings arrive too late or too early | the boost misses the onset, or wastes RBs | warning horizon 100–300 ms (phase-1 horizons); the oracle bounds the gain |
| eMBB cost | priority takes RBs from eMBB | measure the eMBB violation and throughput change; cap the boosted share |
| CQI staleness | MCS follows a stale CQI into the fade | the MCS lever targets exactly that |
| single cell | no alternative link | 2-gNB scenario (phase1-model §7.11 next steps) |

## 6. What is built (2026-12-25)

- `export_trace.py` (trace CSV), `beamslice-phase2.cc` (trace loss, calibration offsets,
  boost scheduler, policies, DL SINR log).
- Verification of the coupling, the re-measured static baseline and the go/no-go results:
  §7 below.

## 7. Results (2026-12-25)

All runs: 10 s trace window (trace 2–12 s of test_cars run_300 / run_301), seeds 1–3
(paired), optimized build, per-seed calibration offsets. Raw outputs in
`experiments/results/phase2/` (calib/, gonogo/).

### 7.1 Does the ns-3 SINR follow the trace?

`calib_offsets.py verify` on the static runs (3 seeds × 12 traced UEs; the ns-3 DL SINR per
transport block, averaged per 10 ms step, against the trace target ref − att(t)):
- **Shape:** median correlation **0.94**; 28 of 36 UE-runs at ≥ 0.8. The low ones are UEs
  with no blockage in the window, where ns-3's own geometry dominates the small trace
  variation.
- **Level:** median absolute error **4.9 dB**. Unblocked median 47.5 dB in ns-3 vs 46.7 dB
  in the trace; blocked median 39.4 vs 38.5 dB.
- **Deep blockages are reproduced** (e.g. −23 / −27 dB in ns-3 vs −23 / −28 dB in the
  trace).
- The offset is a per-run median, so UEs whose ns-3 geometry changes within the window are
  off by up to ~20 dB.

**The coupling works.** Next step: an online per-UE offset.

### 7.2 Static baseline on these traces (re-measured)

| slice | SLA violation % (mean ± std, 3 seeds) | throughput (Mb/s) | URLLC loss % |
|---|---|---|---|
| URLLC | **30.9 ± 1.8** | 4.65 | 3.2 ± 0.3 |
| eMBB | **14.2 ± 0.5** | 147.0 ± 1.0 | – |
| mMTC | **0.0 ± 0.0** | 0.24 | – |

- This replaces the phase-0 44.6 % (another channel, random air losses, no blockers) as
  the phase-2 reference.
- URLLC windows with no blockage have **no** violations here (the absolute SNR alignment
  removes phase 0's residual air losses). 71 % of the windows contain a URLLC blockage.
- eMBB is now stressed by its own blockages (14 % of windows below 20 Mb/s per UE).

### 7.3 Go/no-go with perfect warnings

| controller | URLLC viol. % | eMBB viol. % | eMBB Mb/s | mMTC viol. % | Δ URLLC vs static (paired, pp) |
|---|---|---|---|---|---|
| static | 30.9 ± 1.8 | 14.2 ± 0.5 | 147.0 | 0.0 | – |
| reactive (priority, measured drop state) | 32.3 ± 0.9 | 14.2 | 147.0 | 0.0 | +1.4 ± 1.0 |
| oracle warnings, priority | 31.6 ± 1.3 | 14.2 | 147.0 | 0.0 | +0.7 ± 1.0 |
| oracle warnings, MCS −4 | 31.2 ± 1.5 | 14.2 | 147.0 | 0.0 | +0.3 ± 0.5 |
| oracle warnings, priority + MCS −4 | 31.2 ± 1.7 | 14.2 | 147.0 | 0.0 | +0.3 ± 1.3 |
| oracle warnings, lowest MCS (backoff 28) | 73.3 ± 0.5 | 14.2 ± 0.5 | 146.8 | 0.0 | +42.4 |

(Warned URLLC UE-steps: 17.7 % for oracle, 18.5 % for reactive.)

**Answer: no-go for scheduler-side actions in a single cell.** Perfect warnings 200 ms ahead,
acted on with priority and/or a lower MCS, do not reduce URLLC violations (every difference
within ±1.4 pp, inside the seed spread). eMBB and mMTC are unaffected, so there is no cost,
and no gain. Forcing the lowest MCS during warnings is much worse (p99 delay 99–175 ms: the
tiny transport blocks queue up).

### 7.4 Why

Windows classified by the trace's target SNR (`why_gonogo.py`; the logged SINR misses deep
fades, because no transport block is received there):

| window class (static; identical for every controller) | % of URLLC windows | violation rate | % of URLLC violations |
|---|---|---|---|
| deep fade: some URLLC UE below −5 dB (under the lowest MCS) | 23 % | 100 % | **74 %** |
| shallow blockage (blocked, ≥ −5 dB) | 48 % | 17 % | 26 % |
| clear (no URLLC blockage) | 29 % | 0 % | 0 % |

- **Three quarters of the URLLC violations happen while a robot's link is below what any
  MCS can decode.** Sionna's blockages are drops of every beam by 10–60 dB (phase1-model
  §7.11). No RB share, priority or MCS on the same cell delivers packets there: the
  warning arrives, but there is nothing to act on in one cell.
- **The shallow-blockage violations are not resource-limited either.** URLLC needs ≈ 5 Mb/s
  of a ≈ 290 Mb/s cell and already waits only ~1.8 ms between grants; priority changes
  nothing. A 4-step MCS backoff does not change their loss, and a full backoff adds delay.
- This is the same conclusion as phase 1's proactive-beam test (§7.11): **within one cell,
  a link drop cannot be avoided by acting on that link.**
- **Correction (2026-12-26, found while analysing §8.3).** The bullet on shallow-blockage
  violations is wrong for the burst at sim 2.7–3.7 s, which holds most of them. In these windows
  an *eMBB* user is fully blocked, its queue stays full, and 5G-LENA's default symbol
  allocation between beams (`LOAD_BASED`: proportional to the beams' queue sizes) gives that
  beam almost every slot (520 → 790 of 800 used per window); the robots' small queues on
  other beams get none. That *is* a resource problem, and the `priority` lever could not show
  it because it only reorders users *within* a beam. The no-go for deep fades (74 % of the
  violations) is unchanged.

### 7.5 Alternatives (where warnings can pay off)

1. **A second link: dual connectivity / proactive handover to a second gNB** with a
   different angle (phase1-model §7.11). A warning 100–300 ms ahead is enough to set up
   PDCP duplication or switch the URLLC bearer before the drop. Needs a 2-gNB Sionna scene
   + a 2-gNB ns-3 scenario. This is the main candidate.
2. **Application-level pre-transmission:** a robot's controller buffers or sends ahead its
   next commands when warned. This avoids loss only if the traffic is predictable; the
   phase-0 CBR is not a fair test.
3. **Re-define the URLLC SLA for the drop:** in these traces, deep blockages (below −5 dB,
   41 % of the 46 blockages) last 0.5–2.7 s (10th–90th percentile, median 1.5 s). A warning lets
   the application enter a safe mode (slow down, stop) instead of losing control packets.
   That is a safety metric, not a network one.
4. **eMBB protection** (not URLLC): eMBB is also hit (14 % violations). Rate adaptation /
   buffering ahead of a warned eMBB drop could reduce stalls. Measurable with the current
   program (eMBB slots are traced).

**Not started:** RL, the quota scheduler, ns3-ai coupling of the predictor. All are moot
until an action that can use a warning exists.

## 8. Second gNB (2026-12-25, branch wip/phase2-2gnb)

### 8.1 Feasibility: is a second gNB usable while gNB 1 is blocked?

`experiments/phase2/second_gnb.py` re-traces held-out runs with Sionna (test_cars runs 0 and 1,
the runs replayed in ns-3; same scene, codebook, power, noise and solver as the dataset). The
mobility is rebuilt from the run seed and checked against the stored positions. gNB 1 is
re-traced in the same solve as a check: median |ΔSNR| 0.000 dB, p99 0.002 dB vs the stored
run. Three gNB-2 candidates, all at 10 m on free ground: opposite facade at the same x
(`opp_x0`, [0, 8, 10]), opposite facade 50 m along the street (`opp_x50`), same facade 60 m
along (`same_x60`). Sampled every 100 ms.

gNB 1 blocked = the phase-1 drop label (≥ 10 dB under its pre-drop reference R1); gNB 2
"usable" = its best-beam SNR ≥ R1 − 10 dB (not itself in drop territory relative to gNB 1's
normal level; in ns-3 trace terms, attenuation ≤ 10 dB).

| gNB 2 | usable while gNB 1 blocked | ≥ R1 − 3 dB | ≥ gNB 1 + 10 dB | URLLC robots usable | joint outage (all UE-steps) | gNB 2 median SNR |
|---|---|---|---|---|---|---|
| opp_x0 | **98.7 %** | 78.0 % | 81.9 % | 100.0 % | **0.08 %** | 49.6 dB |
| opp_x50 | 62.5 % | 44.9 % | 65.6 % | 75.8 % | 2.42 % | 50.8 dB |
| same_x60 | 52.7 % | 26.8 % | 58.6 % | 65.1 % | 3.06 % | 43.0 dB |

(gNB 1 alone: blocked 6.46 % of UE-steps, median level 46.1 dB.) **A gNB on the opposite
facade is usable in almost every gNB-1 blockage** and cuts the outage from 6.5 % to 0.08 %:
a bus that blocks the far-side LOS to gNB 1 is on the near side for gNB 2. Offsetting gNB 2
along the street or keeping it on the same facade gives much less (53–63 %).
**Caveat: the gNB-2 positions were compared on the same test_cars runs that ns-3 replays**
(runs 0 and 1). The choice is therefore not independent of the go/no-go traces; the
feasibility will be confirmed on another scene (planned: munich, a different straight
canyon) before any conclusion is generalized.

**A static rule is nearly as good at `opp_x0`.** Outage (serving-link SNR < R1 − 10 dB) with
no prediction at all, same runs and sampling:

| gNB 2 | gNB 1 only | static: near-side gNB | static: better median SNR | perfect switching |
|---|---|---|---|---|
| opp_x0 | 6.46 % | **0.54 %** | 1.28 % | 0.08 % |
| opp_x50 | 6.46 % | 12.89 % | 11.64 % | 2.42 % |
| same_x60 | 6.46 % | 20.15 % | 10.56 % | 3.06 % |

**Correction (2026-12-26): "R1 − 10 dB" is the wrong criterion for URLLC.** The links here
are at 45–60 dB, so a link 10 dB lower still delivers every packet; URLLC is lost only below
about −5 dB (§7.4). Share of UE-time with the serving link below −5 dB (same runs, 16 UEs,
t ≥ 1 s):

| gNB 2 | gNB 1 only | gNB 2 only | static: better median SNR | static: near-side gNB | perfect switching |
|---|---|---|---|---|---|
| opp_x0 | 2.34 % | 0.21 % | 0.21 % | **0.00 %** | 0.00 % |
| opp_x50 | 2.34 % | 0.47 % | 1.22 % | **0.00 %** | 0.00 % |
| same_x60 | 2.34 % | 6.24 % | 4.72 % | 5.14 % | 0.00 % |

- **With gNB 2 on the opposite facade, attaching each UE to the gNB on its own side of the
  street loses nothing, at both positions, with no prediction and no switching.** The reason is
  the scenario: the only moving blockers are buses in the lanes, and the lanes lie between a
  sidewalk and the gNB *across* the street. All six replayed robots walk on the +y sidewalk,
  gNB 1 is on the −y side.
- "Better median SNR" is a worse rule at `opp_x50`: it picks gNB 1 for robots that are closer to
  it although the bus lane is in between. It also uses the median of the replayed period itself
  (hindsight).
- An earlier version of this section said that no static association beats gNB 1 alone at
  `opp_x50`. That holds only under the relative criterion.
- Prediction can only matter for URLLC here if the near-side rule is unavailable: gNBs on one
  side only (`same_x60`: 5.14 % static, 0 % with perfect switching), blockers on the sidewalk,
  or a near-side gNB without capacity.

The go/no-go runs at both opposite positions: `opp_x50` with the full set of strategies,
`opp_x0` trimmed (single, static association, oracle switching, always-on duplication).

### 8.2 Two-gNB ns-3 program and assumptions

`sim/beamslice-2gnb/beamslice-2gnb.cc` (the phase-2 program is unchanged):
- **Two gNBs**, gNB 2 on the opposite side and on its own 100 MHz carrier (28.2 GHz; no
  inter-gNB interference). Each URLLC robot has a link to each gNB (the gNB-2 radio is a
  co-located twin node: two NR devices on one ns-3 node break the EPC; the twin's receiver
  feeds the same per-UE accounting, first copy wins = one DC UE whose two MAC entities merge
  at the PDCP). eMBB and mMTC stay on gNB 1.
- **Both links follow the traces**: gNB 1 = `att`, gNB 2 = `g2att` = ref − SNR_gNB2(t) from a
  full-rate (10 ms) Sionna trace, with ref = gNB 1's unblocked level, so one
  calibration offset per link maps both to the absolute Sionna SNR.
- **Calibration fix** (§7.1 left errors up to ~20 dB): the traced UEs are static and LOS in
  ns-3 (`--fixedGeometry`), because the trace already carries the mobility and the blockage;
  ns-3's own random walk and LOS/NLOS draws were double-counting geometry. One offset per
  (slot, gNB) from a no-trace calibration run per seed (`calib_offsets2.py`). **Check** (3 seeds,
  trace on, both links active): median |ns-3 SINR − target| per link 1.3 / 2.2 / 1.0 dB for seeds
  1 / 2 / 3, worst link p95 8.4 dB (run at `opp_x0`; the offsets do not depend on the gNB-2
  trace). In the window every traced link is either ≥ 18.7 dB or ≤ −18.4 dB, both far from the
  −5 dB decoding limit, so the remaining error cannot turn a delivered step into a lost one.
- **Warnings** (gNB 1's link only; gNB 2 is the backup), per URLLC robot every 10 ms:
  reactive = observed drop (`obs_drop`, what the gNB measures) acted on 10 ms later
  (`--detectMs`, our assumption: one measurement report) and held 200 ms; oracle = in a
  drop or an onset within 200 ms; **predictor** = the frozen phase-1 model (0.6 LightGBM-window
  + 0.4 hybrid TCN, model seed = ns-3 seed − 1) at horizon 200 ms, threshold from the
  final-exam per-site calibration on test_cars run 2 (not replayed; first 60 s, observed
  labels, 5 FA/UE-min ÷ frozen bias ratio), alarm held 200 ms, OR the observed drop
  (`export_trace2.py`).
- **Strategies** (URLLC only):
  - `single`: gNB 1 only (the baseline).
  - `static`: each robot attached to one gNB for the whole run, the one with the better median
    SNR over the traced period; variant `nearside`: the gNB on the robot's side of the street.
  - `ho`: break-before-make handover to gNB 2 while warned, back afterwards; each switch
    interrupts for **50 ms** (packets buffered at the sender and released to the new gNB:
    lossless, but late). Source: baseline L3 handover interruption "typically between
    50–90 ms" (Ericsson, *5G Advanced handover: triggered mobility*, Wallentin et al.,
    2024-08-28); Rel-18 L1/L2-triggered mobility "typically between 20–30 ms" (same source).
  - `dcswitch`: dual connectivity, the UE is connected to both gNBs and only the data path
    is switched: per-packet routing at gNB 1's PDCP, no radio-side interruption; packets
    sent via gNB 2 cross the MN–SN user-plane interface with **1 ms** extra delay. Source for
    the mechanism: TS 37.340 V15.13.0 §3.1 / §4.3.2.1 (a split bearer has RLC bearers in
    both MCG and SCG, "both MCG and SCG radio resources are involved", PDCP data transferred
    between MN and SN over the MN–SN user-plane interface) and §4.2.1 (for the split SRB the
    downlink path selection "depends on network implementation"; the spec defines no UE
    procedure for the downlink path of a split DRB either). The 1 ms is **our assumption** for
    the Xn-U forwarding delay (co-sited or fibre-connected gNBs); stage 2 tests 0 and 5 ms.
  - `dupsel`: DC duplication of URLLC packets over both gNBs only while warned (a false
    alarm costs PRBs, not an interruption).
  - `dupall`: always duplicate.
- **Attribution**: every URLLC packet carries the cause tag of its generation time (0 none,
  1 = during a switch whose warning episode was true, 2 = false alarm; an episode is true if
  gNB 1 is in a drop within its warning + hold window, judged in hindsight from the trace).
  A violated 100 ms window is "caused by a false-alarm switch" if it would not violate without
  the cause-2 packets, "caused by a true switch" if it would not violate without the cause-1
  and cause-2 packets.
- **Resource cost**: PRB-slot equivalents per gNB and slice = TB bits / spectral efficiency of
  the MCS (the AMC's MCS table) / 168 RE, as a % of the carrier's PRB-slots (66 PRBs at
  100 MHz, μ = 3). DMRS/control overhead ignored (same for every strategy).

### 8.3 Results (2026-12-26)

**Trace-level estimate, full runs** (`estimate_full.py`: test_cars runs 0 + 1, 16 UEs × 59 s,
26 deep fades of gNB 1; a 100 ms UE-window is violated if any 10 ms step of it is lost), `opp_x50`:

| strategy | static (median SNR) | reactive | oracle | real predictor | time duplicating |
|---|---|---|---|---|---|
| one gNB | 2.54 % | | | | |
| static association | 1.29 % (near-side rule: 0.00 %, §8.1) | | | | |
| DC switching | | 0.18 % | 0.07 % | 0.07 ± 0.01 % | – |
| DC selective duplication | | 0.18 % | 0.07 % | 0.07 ± 0.01 % | 7.8 / 7.5 / 8.9 % |
| handover, 50 ms | | 1.85 % | 1.32 % | 2.19 ± 0.04 % | – |
| always-on duplication | | | 0.00 % | | 100 % |

**Oracle vs reactive: 0.11 pp.** (The oracle's remaining 0.07 % is one labelling artefact: a
0.6 s stretch where the drop label ends while the link is still down.)

**ns-3 stage 1, `opp_x50`** (10 s window, 6 robots, 3 seeds, mean ± std; 36 planned runs + 3 near-side runs):

| strategy | trigger | URLLC viol. % | … while eMBB saturates gNB 1 | … other windows | caused by switches % (true / false alarm) | switches /UE-min | URLLC PRB % gNB 1 / gNB 2 |
|---|---|---|---|---|---|---|---|
| gNB 1 only | – | 29.9 ± 4.2 | 8.7 | 21.2 ± 0.5 | – | – | 1.9 / 0 |
| static (median SNR) | – | 4.9 ± 5.5 | 4.5 | 0.3 ± 0.5 | – | – | 0.6 / 0.6 |
| **static (near-side gNB)**, added | – | **0.0 ± 0.0** | 0 | 0 | – | – | 0 / 1.3 |
| handover 50 ms | reactive | 19.8 ± 4.4 | 5.9 | 13.9 ± 0.5 | 10.8 / 2.1 | 11.3 | 0.9 / 0.3 |
| | oracle | 18.8 ± 3.1 | 7.3 | 11.5 ± 0.0 | 12.2 / 0 | 12.4 | 0.9 / 0.3 |
| | predictor | 28.8 ± 1.8 | 8.3 | 20.5 ± 1.0 | 15.3 / 6.9 | 21.3 | 0.9 / 0.3 |
| DC switching | reactive | 7.3 ± 4.4 | 5.9 | **1.4 ± 0.5** | 0 / 0 | 11.3 | 0.9 / 0.3 |
| | oracle | 6.6 ± 4.4 | 6.2 | **0.3 ± 0.5** | 0 / 0 | 12.4 | 0.9 / 0.2 |
| | predictor | 6.6 ± 5.1 | 6.2 | **0.3 ± 0.5** | 0 / 0 | 24.1 | 0.9 / 0.2 |
| DC selective duplication | reactive | 9.4 ± 5.9 | 7.6 | 1.7 ± 0.5 | 0 / 0 | – | 1.9 / 0.3 |
| | oracle | 9.4 ± 5.9 | 7.6 | 1.7 ± 0.5 | 0 / 0 | – | 1.9 / 0.2 |
| | predictor | 8.3 ± 5.9 | 7.6 | 0.7 ± 0.5 | 0 / 0 | – | 1.9 / 0.2 |
| DC always-on duplication | – | **0.0 ± 0.0** | 0 | 0 | – | – | 1.9 / 1.3 |

eMBB violations are 14.6 % and mMTC 0.0 % in **every** case: URLLC is ≈ 5 Mb/s of the cell,
so moving it changes nothing for the others. Warned share of URLLC UE-time: reactive 18.5 %, oracle
17.7 %, predictor 17.2 ± 0.4 %.

**ns-3 stage 1, `opp_x0`** (trimmed set, 15 runs):

| strategy | URLLC viol. % | … while eMBB saturates gNB 1 | … other windows | URLLC PRB % gNB 1 / gNB 2 |
|---|---|---|---|---|
| gNB 1 only | 29.9 ± 4.2 | 8.7 | 21.2 ± 0.5 | 1.9 / 0 |
| static (median SNR) | 4.2 ± 5.9 | 3.8 | 0.3 ± 0.5 | 0.4 / 0.9 |
| handover 50 ms, oracle | 18.8 ± 3.1 | 7.3 | 11.5 ± 0.0 | 0.9 / 0.3 |
| DC switching, oracle | 6.6 ± 4.4 | 6.2 | 0.3 ± 0.5 | 0.9 / 0.2 |
| DC always-on duplication | **0.0 ± 0.0** | 0 | 0 | 1.9 / 1.3 |

Same numbers as `opp_x50` wherever the strategy is shared, except static: gNB 2 is never the
weak link in this window.

**Check with another beam allocation (36 runs).** The remaining 5–9 % is not blockage of the
robots. At sim 2.6–3.9 s eMBB user 0 is fully blocked, its queue fills, and 5G-LENA's default
load-based allocation gives its beam almost all slots of gNB 1 (§7.4, correction). One or more
robots with a good link (≥ 27 dB) then wait ~100 ms; which ones depends on the seed, hence the
large ± values. No warning about a robot's own link can help there. The same `opp_x50` cases
with `--symPerBeam=ROUND_ROBIN` (5G-LENA option; everything else equal, eMBB throughput
unchanged at 146.4 Mb/s):

| strategy | reactive | oracle | predictor |
|---|---|---|---|
| handover 50 ms | 15.3 ± 1.0 (14.9) | 14.9 ± 1.0 (13.5) | 25.7 ± 1.0 (24.3) |
| DC switching | 2.1 ± 1.5 (**1.4 ± 0.5**) | 1.7 ± 1.3 (**0.3 ± 0.5**) | 1.7 ± 1.3 (**0.3 ± 0.5**) |
| DC selective duplication | 3.1 ± 1.5 (**1.0 ± 0.0**) | 2.8 ± 1.3 (**0.3 ± 0.5**) | 2.4 ± 1.8 (**0.0 ± 0.0**) |

gNB 1 only 23.6 ± 1.8 (23.3); static median SNR 1.4 ± 1.0 (0.3); always-on duplication 0.0.
eMBB 14.6 % and mMTC 0.0 % violated, as before.

In brackets: **edge-corrected**. The per-window SLA metric (from phase 0) counts packets in flight at
the window edge as lost: 2–4 of 300 packets "lost" in one window and received in the next, while
the run-wide loss of the static and DC runs is ≤ 0.003 %. A window violated by loss only is dropped if its whole deficit
arrives within the next two windows with every p99 ≤ 5 ms (`aggregate_2gnb.py`). With the default
allocation this changes no value by more than 0.4 pp.

**Reading the tables.**
- **Oracle vs reactive: one window of 96, in every seed** (DC switching, round robin,
  edge-corrected: reactive 1 / 2 / 1, oracle 0 / 1 / 0, predictor 0 / 1 / 0). It is the one abrupt
  fade of the window, at sim 0.37 s. In the planned setup the difference is −0.7 ± 1.3 pp, lost in
  the seed spread.
- **The near-side rule needs no warning**: 0 violations, 1.3 % of gNB 2's PRBs and nothing on
  gNB 1. Part of this is that gNB 2 carries no eMBB. Always-on duplication also reaches 0, using
  1.9 % of gNB 1 and 1.3 % of gNB 2.
- **Handover does not pay**: each switch is itself a violation (10.8–15.3 pp from true alarms).
  The predictor's false alarms cost another 6.9 pp, and with twice the switches it ends level with a
  single gNB.
- With DC, false alarms cost nothing measurable: 37 % of the predictor's switches are false, and no
  violation is attributed to them. Duplicating only while warned costs 0.2–0.3 % of gNB 2 instead of
  1.3 %, but all of these are small: URLLC is ≈ 1–2 % of a carrier.
- Selective duplication is not better than switching: gNB 2 was never blocked in the window, so
  the second copy never helped.

![ns-3 URLLC violations per strategy](figures/phase2_2gnb_stage1.png)

### 8.4 Conclusion: go for the second gNB, no-go for prediction in this scenario

**A second gNB removes the URLLC blockage problem that one gNB cannot solve. Predicting the
blockage adds almost nothing on top of reacting to it, and a static near-side association
needs neither.** This is a negative result for the AI part in this scenario; the scenario was not
changed to turn it around.

**Why prediction ≈ reactive** (`why_reactive.py`, `estimate_full.py`):
1. **Reacting late costs very little.** Most outages are cliffs: 11 of 17 separate ones come with no
   earlier drop, and the link falls 70–115 dB within one 10 ms step. But they then last hundreds of
   ms to seconds, while a DC path switch acts ~10 ms after the drop. Reactive loses one 10 ms step
   per abrupt outage and saves the rest; prediction can only save that one step.
2. **Such outages are rare**: 11 in 16 UE-minutes. One or two 100 ms windows each make 12 lost
   windows of 9440, i.e. 0.13 % of the UE-windows. That is the ceiling for any predictor here,
   however good.
3. **The real predictor already takes most of it.** It warns before 8 of the 11 abrupt outages in
   every seed (median lead ≈ 195 ms). Leaving out the labelling artefact, the lost windows are 12
   for reactive, 1–3 for the predictor (3 seeds) and 0 for the oracle: about 6× fewer losses, but
   0.11 pp in absolute terms. ns-3 agrees: one window of 96 per seed. A better model could win at
   most another 0.02 pp.
4. **Its false alarms are free with DC and expensive with handover**, so the one mechanism where an
   early switch could matter (handover) is the one it cannot afford (+9 pp vs reactive).

![one blockage](figures/phase2_2gnb_fade.png)

**What decides the value of prediction is the reaction delay**, our assumption of 10 ms from the
measured drop to the switched path. Same estimate with slower reactions, DC switching:

| reaction delay | reactive | real predictor (falls back to the same reaction) | oracle |
|---|---|---|---|
| 10 ms (used above) | 0.18 % | 0.07 % | 0.07 % |
| 50 ms | 0.20 % | 0.08 % | 0.07 % |
| 100 ms | 0.32 % | 0.10 % | 0.07 % |
| 200 ms | 0.44 % | 0.12 % | 0.07 % |

![violations vs reaction delay](figures/phase2_2gnb_delay.png)

Even at 200 ms the gain (0.3 pp) is small next to what the second gNB itself brings (2.4 pp).

**At most three realistic cases where prediction should matter more** (proposals, nothing run):
1. **The application must be told before the link is lost.** With one gNB, or where gNB 2 is
   blocked too, a robot can only be protected by slowing down or receiving its next commands early.
   After the loss nothing can be sent to it, so a reactive rule fails by construction. Measured
   here: a warning ≥ 100 ms before the loss exists for 61 % of outages with the predictor, 24 %
   without. Metric: outages entered in safe mode against unnecessary slow-downs.
2. **Slow path switching.** If the second leg must first be added, or the drop is only reported
   after layer-3 filtering and a time-to-trigger, the reaction takes 100 ms or more. Needs a
   sourced delay before any run; the table above gives the expected size (0.2–0.3 pp).
3. **A loaded gNB 2, or no near-side gNB.** gNB 2 is empty here, so a late switch finds free
   PRBs. If it carried its own eMBB, or both gNBs were on the same facade (`same_x60`: static
   loses ≥ 4.7 % of UE-time), RBs would have to be reserved in time. At 5 Mb/s of URLLC the stakes
   are ≈ 1 % of a carrier, so this needs many more robots to matter.

**Limits.**
- One scene, one 10 s ns-3 window with one robot in deep blockage and a single abrupt outage; the
  17 outages come from two 60 s runs. The seeds change ns-3's channel, scheduling and the
  predictor, not the trace.
- The gNB-2 positions were compared on the same test_cars runs that are replayed. The conclusion
  is negative for prediction, so it was not extended to munich; "a second gNB on the opposite
  facade is enough" must be checked there before it is generalized.
- 10 ms detection and 1 ms between the gNBs are assumptions, not sourced values.
- Stage 2 was not run in ns-3: 25 or 90 ms handover interruptions both exceed the 5 ms budget, so
  handover stays unusable, and 0 ms instead of 1 ms on the inter-gNB link leaves DC as it is. A
  5 ms link would by itself use up the whole delay budget and rule out DC switching for every
  trigger alike. None of these changes oracle vs reactive.

## 9. Two use cases where a warning could matter (trace level, 2026-12-26)

### 9.1 Protocol, fixed and committed before any result

**Use case A: gNB 2 sleeps to save energy** and is woken before (or after) a gNB-1 outage.
**Use case B: a remotely operated delivery robot** (1–2 m/s) is warned before its link is lost.
No ns-3, no RL, no new training: the frozen 20-scene model (§7.27 of phase1-model.md).

**Base-station power** — 3GPP TR 38.864 V18.1.0 (2023-03), Set 3 = FR2, 100 MHz, 120 kHz SCS:

| state | relative power, Cat 1 / Cat 2 (Table 5.1-3) | total transition time, down + up (Table 5.1-4) | additional transition energy, power × ms (Table 5.1-5) |
|---|---|---|---|
| deep sleep | 1 / 1 | 50 ms / 10 s | 1000 / 17000 |
| light sleep | 25 / 2.1 | 6 ms / 640 ms | 90 / 1088 |
| micro sleep | 38 / 3 | 0 / 0 | 0 |
| active DL | 152 / 17.6 | – | – |

The TR notes that these are simplified evaluation values and implementation specific. It gives the
sum of the down and up transitions; **we assume half for waking up** (sensitivity: all of it).
Partial-band DL power: the TR's scaling, static part P3, A = 0.4, η = 1. An SSB burst is 64 beams × 4
symbols (2.29 ms) on 28.8 of 100 MHz: power 103 (Cat 1), 11.4 (Cat 2). A served robot adds 2 full-band DL
symbols every 2 ms (assumption).

**UE side** — gNB 2 is configured as a *deactivated* secondary cell group (SCG). TS 38.133 V18.15.0
§8.17.2: T_activation = T_RRC + T_processing + T_search + T_Δ + T_IU + 2 ms, an upper bound for the UE, with
T_RRC = 16 ms (TS 38.331 V18.12.0 Table 12.1-1, SCG modification), T_processing = 5 ms, T_search = 0 if the FR2
cell is "known" (reported within 5 s and its SSB still detectable) else 24 × T_rs, T_Δ = T_rs, T_IU up to
the SSB-to-PRACH association period + 10 ms (20 ms here). SSB period T_rs = 20 ms (assumption). The base
station wakes in parallel with T_RRC + T_processing; 1 ms between the gNBs (assumption, as in §8.2).

| configuration | gNB 2 while asleep | wake-up time, decision → usable |
|---|---|---|
| **A1 (primary)** Cat 1, SSB kept | deep sleep, one SSB burst every 160 ms, cell stays known | 1 + max(25, 21) + 0 + 20 + 20 + 2 = **68 ms** |
| A2 Cat 1, silent | deep sleep, no SSB, cell unknown | 1 + 25 + 480 + 20 + 20 + 2 = **548 ms** |
| A3 Cat 2, SSB kept | micro sleep (640 ms does not fit between bursts) | 1 + 21 + 20 + 20 + 2 = **64 ms** |
| A4 Cat 2, silent | light sleep, no SSB | 1 + 320 + 480 + 20 + 20 + 2 = **843 ms** |

Sensitivity: wake-up time swept over 10–1000 ms; all of the transition for waking up; warnings held
2 s instead of 200 ms.

**Strategies** (every robot starts on gNB 1; it is delivered if gNB 1 ≥ −5 dB, or if its gNB-2 leg is up
and gNB 2 ≥ −5 dB):
- *always on*: gNB 2 awake (SSB every 20 ms), legs active, 10 ms reaction to a measured drop;
- *sleep + reactive*: measured drop (`obs_drop`) + 10 ms starts the wake-up;
- *sleep + predictor*: the model's alarm starts it, with the reactive rule as fallback;
- *sleep + simple rule*: the same with the best non-AI score instead of the model;
- *sleep + oracle*: starts exactly one wake-up time before each outage, never otherwise.
gNB 2 sleeps again when no leg has been requested for 200 ms. **This favours reactive**: after an abrupt
loss the activation command cannot reach the robot over gNB 1, so a robot that starts the
activation by itself is assumed. Horizon of the model: 200 ms (300 ms for A2 and A4).
*Others keep gNB 2 awake*: legs stay active and gNB 2 costs its always-on power whatever we do; also
50 % of the time, as a linear mix.

**Simple rules.** Scores from what the gNB measures (reported serving SNR): low level; fall below the max
of the last 1 s; below the median of the last 3 s; slope over 50 and 200 ms; std over 500 ms; recent end
of the robot's own last drop; number of other robots now in a measured drop. The best one is picked on
the selection scenes (val, val_gen, munich) by outages warned ≥ 70 ms ahead at 1 false alarm per
robot-minute, then used everywhere.

**Equal false alarms.** An alarm episode = alarms merged over the 200 ms hold, started outside a measured
drop. It is false if the robot has no outage from its start to 200 ms after its end. For each scene
group and each model seed, the predictor's and the rule's thresholds are set so that both give the
same false-alarm rate **on the evaluated runs** (hindsight, for both alike): primary **1 per
robot-minute**, also 0.5, 2 and 5. Also reported: thresholds fixed on `val` only.

**Scenes.** gNB 2 on the opposite facade, 50 m along the street towards its middle. *Not used for
model selection*: test_cars, test_seen, etoile (dev). *Used for selection* (reported apart): 5
generated scenes (val_gen), munich (val_shift). All 8 UEs of a run (1–2 m/s) count as robots; t = 1–59 s.
test_etoile_final is not used. gNB 2 is traced every 100 ms, only while some robot has lost gNB 1.

**Metrics A**: interruptions (runs of undelivered 10 ms steps) per robot-hour, their duration, violated 100 ms
robot-windows, gNB-2 energy relative to always on, wake-ups of gNB 2 without any outage per hour.
**Metrics B**: separate outages (≥ 1 s after the previous one) with ≥ 100 ms of warning; false
alarms (= unnecessary slowdowns) per robot-minute; time lost. The robot brakes at 1 m/s² (assumption)
while warned and then returns to 1.5 m/s (also 1 and 2 m/s); also with a minimum stop of 2 s. In B no
reactive fallback counts: after the loss nobody can warn the robot.

**What counts as winning.** The predictor wins against the best simple rule if, at 1 false alarm per
robot-minute and configuration A1, its primary metric is better (A: fewer violated windows; B: more
outages warned ≥ 100 ms ahead), with a 95 % bootstrap interval over runs that excludes 0 on all
scenes pooled, and the sign is the same on the three scenes not used for selection. The gain over
*sleep + reactive* is reported the same way.
