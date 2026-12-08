# BeamSlice — Scenario and SLA specification

## 1. Research question
Does using **predicted radio conditions** (best beam, link quality, blockages) reduce **SLA violations**
of 5G network slices, compared with (a) reactive control and (b) proactive control based on traffic only,
at equal radio resources?

## 2. Environment
| Item | Value | Notes |
|---|---|---|
| Simulator | ns-3.48 + 5G-LENA (`nr`), ns3-ai | |
| Scene | urban street, ~200 m long, buildings on both sides | 3GPP TR 38.901 **UMi Street Canyon** |
| Carrier | **28 GHz (FR2)**, 100 MHz | narrow beams, sensitive to blockage |
| Numerology | µ = 3 (slot 0.125 ms) | shared BWP; a dedicated URLLC BWP is an option |
| gNB | 1 gNB, 10 m high, on the side of the street; antenna array 8×8 | a 2nd gNB may be added later |
| UE antennas | 1×2 | |
| Beamforming | **baseline:** realistic (SRS-based, periodic) · **oracle:** cell scan (best beam, instant) | the gap between them = room for improvement |
| Blockers | buses / trucks crossing the street at ~10 m/s | blockage events, later driven by Sionna RT traces |

## 3. Slices, traffic and SLAs
| Slice | Users | Traffic | SLA (per 100 ms window) |
|---|---|---|---|
| **URLLC** — delivery robots | 6, moving 1–2 m/s on sidewalks | 200 B every 2 ms (~0.8 Mb/s per UE), uplink + downlink control | p99 delay ≤ 5 ms **and** loss ≤ 0.1 % |
| **eMBB** — pedestrians (video/AR) | 6, walking ~1.4 m/s | ~25 Mb/s per UE, downlink | throughput ≥ 20 Mb/s per UE |
| **mMTC** — street sensors | 30, static | 100 B every 100 ms, uplink | delivery ≥ 99 % with delay ≤ 100 ms |

Simplification (documented limit): 3GPP URLLC targets reach 1 ms at 99.999 % reliability. We use
p99 ≤ 5 ms so violations are measurable in simulations of a few minutes.

**eMBB count (calibrated in step 0.6):** 6 eMBB UEs, each offered ~25 Mb/s (above its
20 Mb/s SLA, so the SLA is testable rather than capped by the source). 6 × 25 = 150 Mb/s
is ~50 % of the single 100 MHz cell's deliverable throughput (~290 Mb/s), i.e. a
moderate load: eMBB meets its SLA in normal conditions and violates only during radio
events, rather than being saturated (10 × 25 = 250 Mb/s) or starved of its own SLA.

**URLLC loss granularity:** URLLC generates ~300 packets per 100 ms window (6 UEs ×
200 B every 2 ms = 3000 pkt/s × 0.1 s). The loss SLA of ≤ 0.1 % is then < 1 packet per
window — i.e. **"no lost packet in the window"**. So the URLLC loss criterion flips on a
single drop, and (because p99 delay now sits below 5 ms, see section 9) the URLLC
**violation rate ≈ the share of windows with ≥ 1 lost packet**. This makes URLLC
violations a near-direct count of windows hit by a radio loss — the quantity BeamSlice's
radio prediction is meant to drive down.

**Load scope (phase 0):** only the steady traffic mix above is simulated. eMBB and mMTC
are **not yet stressed**: the blockers (buses/trucks crossing, section 2) and traffic
surges (crowd arrival / eMBB surge, robots entering NLOS, section 8) are introduced in
**phases 2–3**, and those are what will exercise the eMBB and mMTC SLAs. In phase 0 they
pass almost always by design.

## 4. Control loop
- Every **100 ms**, the gNB sends a **KPI report** to the xApp (O-RAN E2 / KPM-like), through ns3-ai.
- The xApp answers with the **share of radio resources (RBs) per slice**, with a guaranteed minimum per slice.
- Inside each slice, users are scheduled with **Proportional Fair**.

## 5. KPIs (per slice, per 100 ms window)
throughput · mean delay · p99 delay · packet loss · SINR and MCS per UE · RBs used · buffer occupancy

## 6. Main metric
**SLA violation rate** = share of 100 ms windows in which a slice's SLA is not met.
Secondary: resource efficiency (RBs used), throughput of best-effort traffic.

## 7. Controllers to compare
| Controller | Traffic forecasting | Radio prediction |
|---|---|---|
| Static sharing (fixed quotas) | no | no |
| Reactive (adjusts after a violation) | no | no |
| Proactive, traffic only | yes | no |
| **BeamSlice** (proactive, traffic + radio) | yes | yes |
| Oracle (perfect knowledge) — upper bound | perfect | perfect |

## 8. Experimental protocol
- Runs of **60 s**, at least **10 seeds** per configuration; results as **mean ± std** (95 % CI when relevant).
- Same seeds for all controllers (paired comparison).
- Stress events: bus blockage, crowd arrival (eMBB surge), robots entering NLOS zones.

## 9. Known limits and choices
- One cell, simplified mobility, synthetic traffic.
- Blockage model: 3GPP / ray-tracing approximations.
- URLLC targets relaxed (see section 3).
- **RLC UM t-Reordering timer = 10 ms** (3GPP TS 38.322 §5.2.2.2; `ms10` is a valid
  value in the TS 38.331 RLC-Config IE). ns-3/5G-LENA defaults to 100 ms, an LTE-era
  value: when an RLC PDU is missing (e.g. a HARQ failure on the mmWave link) the UM
  receiver holds the following in-sequence PDUs for up to the timer before flushing,
  so a single air loss becomes a ~100 ms delivery stall that dominates the p99 tail.
  Measured effect, 3 s / seed 1 / 6×25 Mb/s eMBB (`--rlcReorderingTimerMs`):

  | t-Reordering | URLLC p99 | URLLC viol. | eMBB p99 | eMBB viol. |
  |---|---|---|---|---|
  | 100 ms (default) | 92.6 ms | 65.4 % | 98.4 ms | 26.9 % |
  | **10 ms (used)** | **2.55 ms** | **46.2 %** | **3.67 ms** | **0 %** |

  At 10 ms the reordering-stall tail is gone (URLLC p99 drops below its 5 ms SLA); the
  remaining URLLC violations come from the *loss ≤ 0.1 %* criterion, i.e. genuine air
  losses (~0.2 %) — which is the effect BeamSlice's radio prediction is meant to reduce.
- **Per-bearer RLC buffer = 64 KB** (not the demo's ~1 GB): bounds queueing delay to a
  realistic scale instead of unbounded bufferbloat. One value for all bearers; a
  dedicated smaller URLLC buffer comes with the per-slice config in phase 2.
- **UE Tx power = 23 dBm** (3GPP Power Class 3). LENA's 2 dBm default starved the mMTC
  uplink; 23 dBm is a realistic handset/sensor power.
- **mMTC sensors clustered within ±50 m of the gNB** (`--sensorSpanM=100`) to keep the
  far sensors out of deep NLOS at 28 GHz.

## 10. Open points
- Single shared BWP vs. dedicated URLLC BWP: decided in phase 2.
- Exact traffic values: calibrated in step 0.6 so the network is neither idle nor saturated.
