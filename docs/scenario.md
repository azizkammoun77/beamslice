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
| **eMBB** — pedestrians (video/AR) | 10, walking ~1.4 m/s | ~25 Mb/s per UE, downlink | throughput ≥ 20 Mb/s per UE |
| **mMTC** — street sensors | 30, static | 100 B every 100 ms, uplink | delivery ≥ 99 % with delay ≤ 100 ms |

Simplification (documented limit): 3GPP URLLC targets reach 1 ms at 99.999 % reliability. We use
p99 ≤ 5 ms so violations are measurable in simulations of a few minutes.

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

## 9. Known limits (to be completed)
- One cell, simplified mobility, synthetic traffic.
- Blockage model: 3GPP / ray-tracing approximations.
- URLLC targets relaxed (see section 3).

## 10. Open points
- Single shared BWP vs. dedicated URLLC BWP: decided in phase 2.
- Exact traffic values: calibrated in step 0.6 so the network is neither idle nor saturated.
