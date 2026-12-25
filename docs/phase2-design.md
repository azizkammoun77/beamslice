# Phase 2 design: Sionna SNR traces → ns-3 3-slice scenario → warning-driven slicing

Status: design + minimal coupling (2026-12-25). Phase-0 reference: `sim/beamslice-baseline`
(unchanged). Phase-2 program: `sim/beamslice-phase2/beamslice-phase2.cc`.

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
- Verification of the coupling, the re-measured static baseline, and the go/no-go results:
  `docs/phase2-design.md` §7.
