// BeamSlice — Phase 2b: TWO gNBs (docs/phase2-design.md §8). The URLLC robots have a radio link
// to each gNB (two NR UE devices per node, gNB 2 on its own 100 MHz carrier); eMBB and mMTC stay
// on gNB 1. Both links follow Sionna traces (gNB 1: att, gNB 2: g2att, same per-link calibration).
// URLLC strategies (--strategy): single | ho (break-before-make handover, --hoMs interruption,
// packets buffered at the sender and released to the new gNB) | dcswitch (dual connectivity:
// per-packet routing at gNB 1's PDCP, packets via gNB 2 delayed by --xnMs) | dupsel (DC duplication
// only while a warning is active) | dupall (always duplicate). Warnings (--trigger): reactive
// (observed drop, held --holdMs) | oracle (drop now or an onset within --warnMs) | predictor
// (the frozen phase-1 model's alarms, column warn<i>, held --holdMs, OR the observed drop).
// Every lost/late URLLC packet is tagged with the switch that caused it (true / false alarm,
// classified in hindsight from the trace), and PRB use is estimated per gNB and slice.
// Derived from the phase-2 program (sim/beamslice-phase2), whose header follows:
//
// BeamSlice — Phase 2: the phase-0 3-slice baseline driven by Sionna SNR traces, with
// warning-driven URLLC policies (docs/phase2-design.md). Differences from
// sim/beamslice-baseline (kept unchanged as the phase-0 reference):
//   * TraceAttenuationLossModel: a per-UE, time-varying attenuation (dB) read from a trace
//     CSV (experiments/phase2/export_trace.py), chained in front of the 3GPP loss model on
//     the band's spectrum channel; URLLC UE i <- trace slot i, eMBB UE i <- slot 6+i,
//     mMTC: none. It lowers every beam of the link equally (a drop of the best beam).
//   * BoostPfScheduler (OFDMA PF subclass): for the RNTIs in g_boost, strict priority over
//     the others (--lever priority) and/or a DL MCS lowered by --mcsBackoff (--lever mcs).
//   * --policy static | reactive | oracle: which URLLC UEs are boosted, updated every
//     10 ms from the trace: reactive = while the observable drop state is set (what the
//     gNB measures) and --holdMs after; oracle = a drop onset within the next --warnMs or
//     in drop now (perfect warnings).
//   * DL SINR log per URLLC / eMBB UE (sinr_<tag>_run<k>.csv) to check the trace coupling.
//
// Phase-0 header (unchanged below):
// BeamSlice — Phase 0, step 0.6: first 3-slice baseline simulation.
//
// SPDX-License-Identifier: GPL-2.0-only
//
// This program is derived from contrib/nr/examples/cttc-nr-demo.cc (5G-LENA),
// which is the reference example that is known to compile against this exact
// nr version. The 5G-LENA API calls below are reused from that example on
// purpose — do not "guess" the API from memory, it changes between releases.
//
// What this baseline does (see docs/scenario.md, sections 2 and 3):
//   * One gNB on the side of a ~200 m urban street (3GPP UMi Street Canyon).
//   * 28 GHz (FR2), 100 MHz, ONE bandwidth part, numerology mu = 3.
//   * gNB antenna 8x8, UE antenna 1x2, ideal CellScan beamforming.
//   * OFDMA Proportional-Fair scheduler, NO per-slice resource quotas yet
//     (that is phase 2). All UEs share the same BWP and the default bearer.
//   * Three "slices" (here: just three traffic groups), each with its own SLA:
//       - URLLC : 6 delivery robots, 200 B every 2 ms, DOWNLINK.
//       - eMBB  : 10 pedestrians, ~25 Mb/s each, DOWNLINK.
//       - mMTC  : 30 static sensors, 100 B every 100 ms, UPLINK.
//   * Per-packet one-way delay is measured with the SeqTsSizeHeader carried by
//     ns-3 OnOff/PacketSink applications (the header stores the send timestamp).
//   * Every 100 ms we dump, per slice, a row of KPIs + an SLA-violation flag
//     to a CSV, and at the end we print a per-slice summary.
//
// The comments are intentionally verbose: this repo is also a way to learn
// 5G-LENA.

/*
 * ---------------------------------------------------------------------------
 * Includes. In ns-3 you usually pull in a whole module with "<name>-module.h".
 * ---------------------------------------------------------------------------
 */
#include "ns3/antenna-module.h"      // antenna array models
#include "ns3/applications-module.h" // OnOff / PacketSink + SeqTsSizeHeader
#include "ns3/core-module.h"         // CommandLine, Simulator, RNG, logging
#include "ns3/internet-module.h"     // IP stack + static routing (for uplink)
#include "ns3/mobility-module.h"     // positions and mobility models
#include "ns3/nr-module.h"           // all of 5G-LENA (nr) lives here
#include "ns3/point-to-point-module.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <array>
#include <deque>
#include <utility>
#include <sstream>
#include <string>
#include <sys/stat.h> // mkdir, to create --outDir if it is missing
#include <sys/types.h>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("BeamSlice2Gnb");

// ===========================================================================
// 0. PHASE 2: TRACE COUPLING, BOOST SCHEDULER, POLICY
// ===========================================================================
static const int N_SLOT = 12;            // trace slots: URLLC 0-5, eMBB 6-11
static std::vector<std::array<float, N_SLOT>> g_att;    // per 10 ms step, dB
static std::vector<std::array<uint8_t, N_SLOT>> g_drop; // true blockage label
static std::vector<std::array<uint8_t, N_SLOT>> g_obs;  // observable drop state
static double g_traceOffsetMs = 0.0;     // trace time at simulation t = 0
static std::set<uint16_t> g_boost;       // RNTIs boosted by the policy right now
static std::array<std::array<float, N_SLOT>, 2> g_slotOffset{}; // [gnb][slot] calibration [dB]
static const int N_U = 6;                // URLLC trace slots (links to both gNBs)
static std::vector<std::array<float, N_U>> g_att2;    // gNB-2 attenuation per URLLC slot, dB
static std::vector<std::array<uint8_t, N_U>> g_warnP; // predictor alarm per URLLC slot
static bool g_haveG2 = false, g_haveWarn = false;

// Per-slot offsets (CSV "slot,offset_db"): ns-3's unblocked SINR minus the trace's unblocked
// SNR, so that att + offset makes the ns-3 SINR follow the trace's absolute SNR.
static bool
LoadOffsets(const std::string& path)
{
    std::ifstream f(path);
    if (!f)
    {
        return false;
    }
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line))
    {
        std::stringstream ss(line);
        std::vector<std::string> v;
        std::string tok;
        while (std::getline(ss, tok, ','))
        {
            v.push_back(tok);
        }
        if (v.size() < 2)
        {
            continue;
        }
        int k = std::stoi(v[0]);
        int g = v.size() >= 3 ? std::stoi(v[1]) : 0;
        float off = std::stof(v.back());
        if (k >= 0 && k < N_SLOT && g >= 0 && g < 2)
        {
            g_slotOffset[g][k] = off;
        }
    }
    return true;
}

static size_t
TraceStep(double simMs)
{
    double t = simMs + g_traceOffsetMs;
    size_t k = t <= 0 ? 0 : static_cast<size_t>(t / 10.0);
    return std::min(k, g_att.empty() ? size_t(0) : g_att.size() - 1);
}

static bool
LoadTrace(const std::string& path)
{
    std::ifstream f(path);
    if (!f)
    {
        return false;
    }
    std::string line, tok;
    std::getline(f, line); // header: column positions by name
    std::map<std::string, int> col;
    {
        std::stringstream ss(line);
        int c = 0;
        while (std::getline(ss, tok, ','))
        {
            col[tok] = c++;
        }
    }
    g_haveG2 = col.count("g2att0") > 0;
    g_haveWarn = col.count("warn0") > 0;
    while (std::getline(f, line))
    {
        std::stringstream ss(line);
        std::vector<std::string> v;
        while (std::getline(ss, tok, ','))
        {
            v.push_back(tok);
        }
        std::array<float, N_SLOT> a{};
        std::array<uint8_t, N_SLOT> d{};
        std::array<uint8_t, N_SLOT> o{};
        std::array<float, N_U> a2{};
        std::array<uint8_t, N_U> w{};
        for (int i = 0; i < N_SLOT; ++i)
        {
            a[i] = std::stof(v.at(col.at("att" + std::to_string(i))));
            d[i] = static_cast<uint8_t>(std::stoi(v.at(col.at("drop" + std::to_string(i)))));
            o[i] = static_cast<uint8_t>(std::stoi(v.at(col.at("obs" + std::to_string(i)))));
        }
        for (int i = 0; i < N_U; ++i)
        {
            a2[i] = g_haveG2 ? std::stof(v.at(col.at("g2att" + std::to_string(i)))) : 70.0f;
            w[i] = g_haveWarn ? static_cast<uint8_t>(std::stoi(v.at(col.at("warn" + std::to_string(i)))))
                              : 0;
        }
        g_att.push_back(a);
        g_drop.push_back(d);
        g_obs.push_back(o);
        g_att2.push_back(a2);
        g_warnP.push_back(w);
    }
    return !g_att.empty();
}

// Per-UE attenuation from the trace, chained in front of the 3GPP propagation loss.
class TraceAttenuationLossModel : public PropagationLossModel
{
  public:
    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("ns3::TraceAttenuationLossModel")
                                .SetParent<PropagationLossModel>()
                                .AddConstructor<TraceAttenuationLossModel>();
        return tid;
    }

    void SetSlot(Ptr<MobilityModel> ue, int slot)
    {
        m_slot[PeekPointer(ue)] = slot;
    }

    void SetGnb(Ptr<MobilityModel> gnb, int idx)
    {
        m_gnb[PeekPointer(gnb)] = idx;
    }

  private:
    double DoCalcRxPower(double txPowerDbm,
                         Ptr<MobilityModel> a,
                         Ptr<MobilityModel> b) const override
    {
        auto it = m_slot.find(PeekPointer(a));
        auto gt = m_gnb.find(PeekPointer(b));
        if (it == m_slot.end())
        {
            it = m_slot.find(PeekPointer(b));
            gt = m_gnb.find(PeekPointer(a));
        }
        if (it == m_slot.end() || gt == m_gnb.end() || g_att.empty())
        {
            return txPowerDbm;
        }
        size_t k = TraceStep(Simulator::Now().GetMilliSeconds());
        int slot = it->second, g = gt->second;
        double att = g == 0 ? g_att[k][slot] : (slot < N_U ? g_att2[k][slot] : 70.0);
        return txPowerDbm - att - g_slotOffset[g][slot];
    }

    int64_t DoAssignStreams(int64_t) override
    {
        return 0;
    }

    std::map<const MobilityModel*, int> m_slot;
    std::map<const MobilityModel*, int> m_gnb;
};

NS_OBJECT_ENSURE_REGISTERED(TraceAttenuationLossModel);

// OFDMA PF with a warning boost: strict priority and/or a lower DL MCS for g_boost RNTIs.
class BoostPfScheduler : public NrMacSchedulerOfdmaPF
{
  public:
    static bool s_priority;
    static uint8_t s_mcsBackoff;

    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("ns3::BoostPfScheduler")
                                .SetParent<NrMacSchedulerOfdmaPF>()
                                .AddConstructor<BoostPfScheduler>();
        return tid;
    }

  protected:
    std::function<bool(const NrMacSchedulerNs3::UePtrAndBufferReq& lhs,
                       const NrMacSchedulerNs3::UePtrAndBufferReq& rhs)>
    GetUeCompareDlFn() const override
    {
        auto pf = NrMacSchedulerOfdmaPF::GetUeCompareDlFn();
        if (!s_priority)
        {
            return pf;
        }
        return [pf](const NrMacSchedulerNs3::UePtrAndBufferReq& lhs,
                    const NrMacSchedulerNs3::UePtrAndBufferReq& rhs) {
            bool bl = g_boost.count(lhs.first->m_rnti) > 0;
            bool br = g_boost.count(rhs.first->m_rnti) > 0;
            if (bl != br)
            {
                return bl; // boosted UEs first
            }
            return pf(lhs, rhs);
        };
    }

    std::shared_ptr<DciInfoElementTdma> CreateDlDci(
        PointInFTPlane* spoint,
        const std::shared_ptr<NrMacSchedulerUeInfo>& ueInfo,
        uint32_t maxSym) const override
    {
        if (s_mcsBackoff == 0 || g_boost.count(ueInfo->m_rnti) == 0)
        {
            return NrMacSchedulerOfdmaPF::CreateDlDci(spoint, ueInfo, maxSym);
        }
        uint8_t mcs = ueInfo->m_dlMcs;
        ueInfo->m_dlMcs = mcs > s_mcsBackoff ? mcs - s_mcsBackoff : 0;
        auto dci = NrMacSchedulerOfdmaPF::CreateDlDci(spoint, ueInfo, maxSym);
        ueInfo->m_dlMcs = mcs;
        return dci;
    }
};

bool BoostPfScheduler::s_priority = false;
uint8_t BoostPfScheduler::s_mcsBackoff = 0;
NS_OBJECT_ENSURE_REGISTERED(BoostPfScheduler);

// ---------------------------------------------------------------------------
// Two-gNB URLLC strategies: warnings, routing state, per-packet sender, attribution.
// ---------------------------------------------------------------------------
static std::string g_policy = "static";   // kept for the summary line (unused here)
static std::string g_strategy = "single"; // single | static | ho | dcswitch | dupsel | dupall
static std::vector<int> g_staticG2;        // static: 1 = URLLC UE i served by gNB 2 throughout
static std::string g_trigger = "oracle";  // reactive | oracle | predictor
static double g_warnMs = 200.0;
static double g_holdMs = 200.0;
static double g_hoMs = 50.0;  // handover interruption [ms]
static double g_detectMs = 10.0; // decision/execution delay after the observed drop flag [ms]
static double g_xnMs = 1.0;   // DC: extra delay of packets routed via gNB 2 (MN -> SN, Xn-U) [ms]
static std::vector<uint16_t> g_urllcRnti;          // URLLC UE i -> RNTI at gNB 1
static std::vector<double> g_lastObsMs;            // reactive: last time obs_drop was set
static std::vector<double> g_lastAlarmMs;          // predictor: last alarm
static uint64_t g_boostSteps = 0, g_policySteps = 0;  // warned / all URLLC UE-steps

// Per URLLC UE routing state. mask: bit 0 = via gNB 1, bit 1 = via gNB 2.
// cause: tag of packets generated now (0 none, 1 true-alarm switch, 2 false-alarm switch).
struct Route
{
    uint8_t mask = 1;
    int serving = 0;          // ho: gNB the UE is (or will be, after the interruption) served by
    double hoEndMs = -1.0;    // ho: interruption until (packets buffered meanwhile)
    uint8_t hoCause = 0;      // ho: class of the switch in progress
    bool warned = false;      // warning active at the last controller step
    uint8_t epClass = 0;      // class of the current warning episode (1 true, 2 false)
    uint8_t cause = 0;        // tag for packets generated now (dc / dup strategies)
};
static std::vector<Route> g_route;
static uint64_t g_switches[3] = {0, 0, 0};  // by class (index 1 true, 2 false)
static uint64_t g_episodes[3] = {0, 0, 0};  // warning episodes by class
static uint64_t g_dupRx = 0;                // duplicate copies received (discarded)

// A warning episode starting at step k is "true" if gNB 1 is in a drop at some step of
// [k, k + (warn + hold) / 10 ms] (hindsight, from the trace; used only for attribution).
static uint8_t
EpisodeClass(size_t k, size_t i)
{
    size_t kw = std::min(g_drop.size() - 1, k + static_cast<size_t>((g_warnMs + g_holdMs) / 10.0));
    for (size_t j = k; j <= kw; ++j)
    {
        if (g_drop[j][i])
        {
            return 1;
        }
    }
    return 2;
}

static bool
WarningNow(size_t k, size_t i, double now)
{
    // the observed drop flag is acted on --detectMs later (the predictor's alarms are not delayed:
    // its inputs are the same 10 ms reports and the score is computed at the report time)
    size_t lag = static_cast<size_t>(g_detectMs / 10.0 + 0.5);
    size_t ko = k >= lag ? k - lag : 0;
    if (g_obs[ko][i])
    {
        g_lastObsMs[i] = now;
    }
    if (g_trigger == "reactive")
    {
        return g_lastObsMs[i] >= 0 && now - g_lastObsMs[i] <= g_holdMs;
    }
    if (g_trigger == "predictor")
    {
        if (g_warnP[k][i])
        {
            g_lastAlarmMs[i] = now;
        }
        bool alarm = g_lastAlarmMs[i] >= 0 && now - g_lastAlarmMs[i] <= g_holdMs;
        return alarm || g_obs[ko][i];
    }
    // oracle: in a drop now, or an onset within the warning horizon
    bool on = g_drop[k][i] != 0;
    size_t kw = std::min(g_drop.size() - 1, k + static_cast<size_t>(g_warnMs / 10.0));
    for (size_t j = k + 1; !on && j <= kw; ++j)
    {
        on = g_drop[j][i] && !g_drop[j - 1][i];
    }
    return on;
}

class UrllcPathSender;
static std::vector<Ptr<UrllcPathSender>> g_senders;
static void ReleaseBuffered(size_t i);

static void
Controller()
{
    double now = Simulator::Now().GetMilliSeconds();
    size_t k = TraceStep(now);
    for (size_t i = 0; i < g_route.size() && i < (size_t)N_U; ++i)
    {
        Route& r = g_route[i];
        bool w = (g_strategy == "single" || g_strategy == "dupall" || g_strategy == "static")
                     ? false
                     : WarningNow(k, i, now);
        if (w && !r.warned)
        {
            r.epClass = EpisodeClass(k, i);
            g_episodes[r.epClass]++;
        }
        r.warned = w;
        g_boostSteps += w;
        g_policySteps += 1;
        if (g_strategy == "ho")
        {
            int want = w ? 1 : 0;
            if (want != r.serving && now >= r.hoEndMs)
            {
                r.serving = want;
                r.hoEndMs = now + g_hoMs;
                r.hoCause = r.epClass ? r.epClass : 1;
                g_switches[r.hoCause]++;
                Simulator::Schedule(MilliSeconds(g_hoMs), &ReleaseBuffered, i);
            }
            r.mask = r.serving == 0 ? 1 : 2;
        }
        else if (g_strategy == "dcswitch")
        {
            uint8_t m = w ? 2 : 1;
            if (m != r.mask)
            {
                g_switches[r.epClass ? r.epClass : 1]++;
            }
            r.mask = m;
            r.cause = w ? r.epClass : 0;
        }
        else if (g_strategy == "dupsel")
        {
            r.mask = w ? 3 : 1;
            r.cause = w ? r.epClass : 0;
        }
        else if (g_strategy == "dupall")
        {
            r.mask = 3;
        }
        else if (g_strategy == "static")
        {
            r.mask = (i < g_staticG2.size() && g_staticG2[i]) ? 2 : 1;
        }
        else
        {
            r.mask = 1;
        }
    }
    Simulator::Schedule(MilliSeconds(10), &Controller);
}

// DL SINR log (linear -> dB), per (cell, RNTI).
static std::ofstream g_sinr;
static std::map<std::pair<uint16_t, uint16_t>, std::string> g_rntiLabel;

static void
DlSinrTrace(uint16_t cellId, uint16_t rnti, double sinr, uint16_t)
{
    auto it = g_rntiLabel.find({cellId, rnti});
    if (it != g_rntiLabel.end() && g_sinr.is_open())
    {
        g_sinr << Simulator::Now().GetMilliSeconds() << "," << it->second << ","
               << 10.0 * std::log10(std::max(sinr, 1e-12)) << "\n";
    }
}

// ===========================================================================
// 1. SLICE BOOKKEEPING AND MEASUREMENT STATE
// ===========================================================================
//
// We keep the measurement machinery in a few plain structs and free functions.
// 5G-LENA does not measure "per slice" for us here (there are no slice quotas
// yet), so we attribute every packet to a slice ourselves, through the trace
// callbacks connected to each application.

// The three slices / traffic groups.
enum SliceId
{
    URLLC = 0,
    EMBB = 1,
    MMTC = 2,
    N_SLICES = 3
};

static const char* kSliceName[N_SLICES] = {"URLLC", "eMBB", "mMTC"};

// Per-UE accumulators. We keep one of these per *application endpoint* (one per
// UE per slice). Trace callbacks write into it; the periodic window dump reads
// and then resets the "window" fields.
struct UeAcc
{
    SliceId slice = URLLC;
    uint32_t idInSlice = 0; // UE index within its slice (0..N-1), for logging

    // --- current 100 ms window ---
    uint64_t rxBytesWin = 0;        // application bytes received this window
    uint64_t rxPktsWin = 0;         // packets received this window
    uint64_t txPktsWin = 0;         // packets SENT this window (for loss)
    std::vector<double> delaysWin;  // per-packet one-way delays (ms), this window
    // URLLC attribution: per-packet cause (0 none, 1 true-alarm switch, 2 false-alarm switch)
    std::vector<uint8_t> causeWin;  // parallel to delaysWin
    uint64_t txWinC[3] = {0, 0, 0};
    uint64_t rxWinC[3] = {0, 0, 0};
    std::vector<uint8_t> seqCause;  // per sequence number: cause tag at generation
    std::vector<bool> seqSeen;      // per sequence number: first copy already received

    // --- whole simulation (for the final summary) ---
    uint64_t rxBytesTot = 0;
    uint64_t rxPktsTot = 0;
    uint64_t txPktsTot = 0;
};

// All per-UE accumulators, grouped by slice. Pointers into these vectors are
// bound into the trace callbacks, so the vectors must not reallocate after the
// callbacks are connected -> we reserve() them up front.
static std::vector<UeAcc> g_ue[N_SLICES];

// Per-slice history over the whole run, filled once per window, used for the
// final summary and for the SLA-violation RATE.
struct SliceHistory
{
    std::vector<double> winThroughputMbps; // one entry per window
    std::vector<double> allDelaysMs;        // every packet delay over the run
    uint64_t txTot = 0;
    uint64_t rxTot = 0;
    uint32_t windows = 0;
    uint32_t violations = 0; // number of windows whose SLA was violated
};

static SliceHistory g_hist[N_SLICES];
// URLLC windows violated only because of switch-affected packets (see DumpWindow)
static uint32_t g_violByFa = 0, g_violByTrue = 0;

// SLA thresholds (from docs/scenario.md, section 3). Exposed so the plot script
// and the CSV reader can use the same numbers.
struct Sla
{
    // URLLC
    double urllcP99DelayMs = 5.0;
    double urllcLossPct = 0.1;
    // eMBB
    double embbPerUeMbps = 20.0;
    // mMTC
    double mmtcDeliveryPct = 99.0;   // => loss <= 1 %
    double mmtcDelayMs = 100.0;      // delivered within 100 ms (checked on p99)
};

static Sla g_sla;

// --- Scheduler airtime / beam time-sharing instrumentation (decision #4) ---
//
// With ANALOG beamforming the gNB points ONE beam per OFDM symbol. The 5G-LENA
// scheduler therefore time-division-multiplexes UEs that sit on different beams:
// they get DIFFERENT symbols (and often different slots), not the same ones.
// So a URLLC packet can wait in its OWN (per-bearer) RLC buffer simply because
// the beam is pointing at other UEs — this is airtime starvation, NOT queueing
// behind eMBB in a shared buffer.
//
// To see this directly we tap the gNB MAC "DlScheduling"/"UlScheduling" traces,
// which report, per grant: the slice's RNTI, the number of symbols (m_numSym),
// the TB size, and the slot. From that we measure, per slice per window:
//   * symbols granted  -> the share of symbol-airtime the slice received,
//   * the gap in slots between two consecutive grants to the SAME UE -> how
//     long that UE waited for its beam's turn (independent of its buffer).
struct AirAcc
{
    uint64_t symbolsWin = 0;         // granted symbols this window
    uint64_t tbBytesWin = 0;         // granted TB bytes this window
    uint64_t grantsWin = 0;          // number of grants this window
    std::set<uint32_t> slotsWin;     // distinct slots used this window
    std::vector<double> gapSlotsWin; // per-grant service gaps (in slots)
    // whole-run totals (for the final summary)
    uint64_t symbolsTot = 0;
    std::vector<double> gapSlotsAll;
};

static AirAcc g_air[N_SLICES];
static std::map<std::pair<int, uint16_t>, SliceId> g_rntiSlice; // (gnb, RNTI) -> slice
static std::map<std::pair<int, uint16_t>, int64_t> g_lastSlot;  // (gnb, RNTI) -> last slot
// PRB use: PRB-slot equivalents = TB bits / spectral efficiency(MCS) / (12 x 14 RE)
static double g_prbSlots[2][N_SLICES] = {{0, 0, 0}, {0, 0, 0}};
static double g_prbSlotsWin[2][N_SLICES] = {{0, 0, 0}, {0, 0, 0}};
static Ptr<NrErrorModel> g_seModel;   // spectral efficiency per MCS (the AMC's MCS table)
static uint32_t g_rbNum[2] = {0, 0};
static uint32_t g_slotsPerSubframe = 8;         // 2^numerology (set in main)
static double g_slotMs = 0.125;                 // slot duration in ms (set in main)

// The CSV output stream (one row per window per slice).
static std::ofstream g_csv;
static Time g_window = MilliSeconds(100); // KPI reporting window
static Time g_appStart;                   // when traffic starts
static Time g_simStop;                    // when the simulation stops

// --- small helper: percentile of a vector (p in [0,1]) ---
static double
Percentile(std::vector<double> v, double p)
{
    if (v.empty())
    {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    // "nearest rank" style index, clamped to valid range.
    size_t idx = static_cast<size_t>(std::ceil(p * v.size()));
    if (idx > 0)
    {
        idx -= 1;
    }
    if (idx >= v.size())
    {
        idx = v.size() - 1;
    }
    return v[idx];
}

static double
Mean(const std::vector<double>& v)
{
    if (v.empty())
    {
        return 0.0;
    }
    double s = 0.0;
    for (double x : v)
    {
        s += x;
    }
    return s / v.size();
}

// ===========================================================================
// 2. TRACE CALLBACKS
// ===========================================================================
//
// These are connected to the applications below with MakeBoundCallback, so the
// first argument (a UeAcc*) tells us which UE/slice the packet belongs to.
//
// The OnOff sender fires "TxWithSeqTsSize" when it creates a packet; the
// PacketSink receiver fires "RxWithSeqTsSize" when it delivers one. Both use
// the same callback signature (p, from, to, header). The SeqTsSizeHeader stores
// the SEND time, so the one-way delay is simply Now() - header.GetTs().

static void
TxCallback(UeAcc* ue,
           Ptr<const Packet> /*p*/,
           const Address& /*from*/,
           const Address& /*to*/,
           const SeqTsSizeHeader& /*header*/)
{
    ue->txPktsWin++;
    ue->txPktsTot++;
}

static void
RxCallback(UeAcc* ue,
           Ptr<const Packet> /*p*/,
           const Address& /*from*/,
           const Address& /*to*/,
           const SeqTsSizeHeader& header)
{
    // One-way (application) delay from send to receive.
    double delayMs = (Simulator::Now() - header.GetTs()).GetSeconds() * 1000.0;

    ue->rxBytesWin += header.GetSize(); // GetSize() == full intended packet size
    ue->rxPktsWin++;
    ue->delaysWin.push_back(delayMs);

    ue->rxBytesTot += header.GetSize();
    ue->rxPktsTot++;
}

// URLLC receive: first copy only (duplicates discarded), delay from generation time.
static void
UrllcRxCallback(UeAcc* ue,
                Ptr<const Packet> /*p*/,
                const Address& /*from*/,
                const Address& /*to*/,
                const SeqTsSizeHeader& header)
{
    uint32_t seq = header.GetSeq();
    if (seq < ue->seqSeen.size() && ue->seqSeen[seq])
    {
        g_dupRx++;
        return;
    }
    if (seq >= ue->seqSeen.size())
    {
        ue->seqSeen.resize(seq + 1024, false);
    }
    ue->seqSeen[seq] = true;
    uint8_t c = seq < ue->seqCause.size() ? ue->seqCause[seq] : 0;
    double delayMs = (Simulator::Now() - header.GetTs()).GetSeconds() * 1000.0;
    ue->rxBytesWin += header.GetSize();
    ue->rxPktsWin++;
    ue->delaysWin.push_back(delayMs);
    ue->causeWin.push_back(c);
    ue->rxWinC[c]++;
    ue->rxBytesTot += header.GetSize();
    ue->rxPktsTot++;
}

// URLLC downlink sender on the remote host: one packet every period, routed per packet by
// the UE's Route (gNB 1 address, gNB 2 address, or both; handover: held during the
// interruption, then sent to the new gNB).
class UrllcPathSender : public Application
{
  public:
    void Setup(size_t ue, Ipv4Address a1, Ipv4Address a2, uint16_t port, uint32_t size,
               double periodMs)
    {
        m_ue = ue;
        m_dst[0] = InetSocketAddress(a1, port);
        m_dst[1] = InetSocketAddress(a2, port);
        m_size = size;
        m_period = MilliSeconds(periodMs);
    }

    void Release()
    {
        while (!m_buf.empty())
        {
            Ptr<Packet> p = m_buf.front();
            m_buf.pop_front();
            SendVia(g_route[m_ue].serving, p);
        }
    }

  private:
    void StartApplication() override
    {
        for (int g = 0; g < 2; ++g)
        {
            m_sock[g] = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
            m_sock[g]->Bind();
        }
        m_ev = Simulator::ScheduleNow(&UrllcPathSender::Generate, this);
    }

    void StopApplication() override
    {
        Simulator::Cancel(m_ev);
    }

    void SendVia(int g, Ptr<Packet> p)
    {
        m_sock[g]->SendTo(p, 0, m_dst[g]);
    }

    void Generate()
    {
        UeAcc& acc = g_ue[URLLC][m_ue];
        Route& r = g_route[m_ue];
        double now = Simulator::Now().GetMilliSeconds();
        SeqTsSizeHeader h;   // time stamp = now (generation time)
        h.SetSeq(m_seq);
        h.SetSize(m_size);
        Ptr<Packet> p = Create<Packet>(m_size - h.GetSerializedSize());
        p->AddHeader(h);
        uint8_t cause = 0;
        if (g_strategy == "ho" && now < r.hoEndMs)
        {
            cause = r.hoCause;
            m_buf.push_back(p);
        }
        else
        {
            cause = r.cause;
            bool viaXn = g_strategy == "dcswitch" || g_strategy == "dupsel" || g_strategy == "dupall";
            if (r.mask & 1)
            {
                SendVia(0, (r.mask & 2) ? p->Copy() : p);
            }
            if (r.mask & 2)
            {
                if (viaXn && g_xnMs > 0)
                {
                    Simulator::Schedule(MilliSeconds(g_xnMs), &UrllcPathSender::SendVia, this, 1, p);
                }
                else
                {
                    SendVia(1, p);
                }
            }
        }
        if (acc.seqCause.size() <= m_seq)
        {
            acc.seqCause.resize(m_seq + 1024, 0);
        }
        acc.seqCause[m_seq] = cause;
        acc.txPktsWin++;
        acc.txPktsTot++;
        acc.txWinC[cause]++;
        m_seq++;
        m_ev = Simulator::Schedule(m_period, &UrllcPathSender::Generate, this);
    }

    size_t m_ue = 0;
    Address m_dst[2];
    Ptr<Socket> m_sock[2];
    uint32_t m_size = 200;
    Time m_period = MilliSeconds(2);
    uint32_t m_seq = 0;
    EventId m_ev;
    std::deque<Ptr<Packet>> m_buf;
};

static void
ReleaseBuffered(size_t i)
{
    if (i < g_senders.size())
    {
        g_senders[i]->Release();
    }
}

// Absolute slot index from a scheduling callback (monotonic over the run).
// With numerology mu there are 2^mu slots per 1 ms subframe, 10 subframes/frame.
static int64_t
AbsSlot(const NrSchedulingCallbackInfo& info)
{
    return ((int64_t)info.m_frameNum * 10 + info.m_subframeNum) * g_slotsPerSubframe +
           info.m_slotNum;
}

// Connected to the gNB MAC "DlScheduling" and "UlScheduling" traces. Attributes
// each grant to a slice (via the RNTI map) and records airtime + service gaps.
static void
SchedTrace(int gnb, NrSchedulingCallbackInfo info)
{
    auto it = g_rntiSlice.find({gnb, info.m_rnti});
    if (it == g_rntiSlice.end())
    {
        return; // not one of our UEs (e.g. broadcast / not yet mapped)
    }
    SliceId s = it->second;
    int64_t slot = AbsSlot(info);
    if (g_seModel && info.m_tbSize > 0 && info.m_tbSize != UINT32_MAX)
    {
        double se = std::max(0.05, g_seModel->GetSpectralEfficiencyForMcs(info.m_mcs));
        double prb = info.m_tbSize * 8.0 / se / (12.0 * 14.0);
        g_prbSlots[gnb][s] += prb;
        g_prbSlotsWin[gnb][s] += prb;
    }
    if (gnb != 0)
    {
        return; // airtime / gap statistics: gNB 1 only (as in phase 2)
    }

    g_air[s].symbolsWin += info.m_numSym;
    g_air[s].tbBytesWin += info.m_tbSize;
    g_air[s].grantsWin++;
    g_air[s].symbolsTot += info.m_numSym;
    g_air[s].slotsWin.insert((uint32_t)slot);

    // Gap since this UE was last served = how long its packets waited for airtime.
    auto lit = g_lastSlot.find({gnb, info.m_rnti});
    if (lit != g_lastSlot.end() && slot > lit->second)
    {
        double gap = (double)(slot - lit->second);
        g_air[s].gapSlotsWin.push_back(gap);
        g_air[s].gapSlotsAll.push_back(gap);
    }
    g_lastSlot[{gnb, info.m_rnti}] = slot;
}

// ===========================================================================
// 3. PERIODIC KPI WINDOW DUMP
// ===========================================================================
//
// Scheduled every 100 ms. For each slice it aggregates the per-UE window
// accumulators into one CSV row, evaluates the slice SLA, then clears the
// window state so the next window starts fresh.

static void
DumpWindow()
{
    double winSec = g_window.GetSeconds();
    double tEnd = Simulator::Now().GetSeconds();
    double tStart = tEnd - winSec;

    for (int s = 0; s < N_SLICES; ++s)
    {
        // Aggregate this slice over its UEs.
        uint64_t rxBytes = 0;
        uint64_t rxPkts = 0;
        uint64_t txPkts = 0;
        uint32_t activeUes = 0;
        std::vector<double> delays;
        std::vector<double> perUeMbps; // per-UE throughput (for eMBB SLA)

        for (UeAcc& ue : g_ue[s])
        {
            rxBytes += ue.rxBytesWin;
            rxPkts += ue.rxPktsWin;
            txPkts += ue.txPktsWin;
            if (ue.rxPktsWin > 0)
            {
                activeUes++;
            }
            double ueMbps = (ue.rxBytesWin * 8.0) / winSec / 1e6;
            perUeMbps.push_back(ueMbps);
            delays.insert(delays.end(), ue.delaysWin.begin(), ue.delaysWin.end());
        }

        // KPIs.
        double throughputMbps = (rxBytes * 8.0) / winSec / 1e6;
        double meanDelayMs = Mean(delays);
        double p99DelayMs = Percentile(delays, 0.99);
        // NOTE: cast to double BEFORE subtracting. txPkts and rxPkts are
        // uint64_t, so "txPkts - rxPkts" would underflow to a huge positive
        // number when a window receives a packet that was sent in the previous
        // window (in-flight at the window edge).
        double lossPct =
            (txPkts > 0) ? (100.0 * ((double)txPkts - (double)rxPkts) / (double)txPkts) : 0.0;
        if (lossPct < 0.0)
        {
            // rx > tx at a window edge: clamp to 0 so loss stays meaningful.
            lossPct = 0.0;
        }

        // eMBB SLA detail: share of UEs meeting the per-UE throughput target.
        double shareMeeting = 0.0; // fraction in [0,1]; only meaningful for eMBB
        {
            uint32_t meeting = 0;
            uint32_t considered = 0;
            for (double m : perUeMbps)
            {
                considered++;
                if (m >= g_sla.embbPerUeMbps)
                {
                    meeting++;
                }
            }
            if (considered > 0)
            {
                shareMeeting = (double)meeting / (double)considered;
            }
        }

        // SLA evaluation per slice (per window).
        bool violation = false;
        if (s == URLLC)
        {
            violation = (p99DelayMs > g_sla.urllcP99DelayMs) || (lossPct > g_sla.urllcLossPct);
        }
        else if (s == EMBB)
        {
            // Violation if NOT all active UEs meet the per-UE throughput target.
            violation = (shareMeeting < 1.0);
        }
        else // MMTC
        {
            double deliveryPct = 100.0 - lossPct;
            violation = (deliveryPct < g_sla.mmtcDeliveryPct) || (p99DelayMs > g_sla.mmtcDelayMs);
        }

        // URLLC attribution: would the window still violate without the packets generated
        // during a switch caused by a false alarm (cause 2), or by any switch (1 or 2)?
        bool violExFa = violation, violExAll = violation;
        if (s == URLLC)
        {
            auto evalExcl = [&](bool drop1, bool drop2) {
                uint64_t tx = 0, rx = 0;
                std::vector<double> d;
                for (UeAcc& ue : g_ue[s])
                {
                    for (int c = 0; c < 3; ++c)
                    {
                        if ((c == 1 && drop1) || (c == 2 && drop2))
                        {
                            continue;
                        }
                        tx += ue.txWinC[c];
                        rx += ue.rxWinC[c];
                    }
                    for (size_t j = 0; j < ue.delaysWin.size(); ++j)
                    {
                        uint8_t c = ue.causeWin[j];
                        if ((c == 1 && drop1) || (c == 2 && drop2))
                        {
                            continue;
                        }
                        d.push_back(ue.delaysWin[j]);
                    }
                }
                double loss = tx > 0 ? std::max(0.0, 100.0 * ((double)tx - (double)rx) / tx) : 0.0;
                return Percentile(d, 0.99) > g_sla.urllcP99DelayMs || loss > g_sla.urllcLossPct;
            };
            violExFa = evalExcl(false, true);
            violExAll = evalExcl(true, true);
            if (txPkts > 0 && violation)
            {
                if (!violExFa)
                {
                    g_violByFa++;
                }
                else if (!violExAll)
                {
                    g_violByTrue++;
                }
            }
        }
        double slotsW = winSec * 1000.0 / g_slotMs;
        double prbPct1 = g_rbNum[0] ? 100.0 * g_prbSlotsWin[0][s] / (g_rbNum[0] * slotsW) : 0.0;
        double prbPct2 = g_rbNum[1] ? 100.0 * g_prbSlotsWin[1][s] / (g_rbNum[1] * slotsW) : 0.0;
        g_prbSlotsWin[0][s] = 0.0;
        g_prbSlotsWin[1][s] = 0.0;

        // Only count windows where the slice actually had traffic, so an idle
        // warm-up window does not look like a (false) violation.
        bool hadTraffic = (txPkts > 0);
        if (hadTraffic)
        {
            g_hist[s].windows++;
            if (violation)
            {
                g_hist[s].violations++;
            }
        }

        // Accumulate for the final summary.
        g_hist[s].winThroughputMbps.push_back(throughputMbps);
        g_hist[s].allDelaysMs.insert(g_hist[s].allDelaysMs.end(), delays.begin(), delays.end());
        g_hist[s].txTot += txPkts;
        g_hist[s].rxTot += rxPkts;

        // --- scheduler airtime / beam time-sharing metrics (decision #4) ---
        AirAcc& air = g_air[s];
        uint32_t slotsInWin = (uint32_t)std::llround(winSec * 1000.0 / g_slotMs);
        // Share of symbol-airtime: granted symbols / (all slots x 14 symbols).
        double airtimePct =
            (slotsInWin > 0) ? 100.0 * (double)air.symbolsWin / (slotsInWin * 14.0) : 0.0;
        uint32_t slotsUsed = (uint32_t)air.slotsWin.size();
        double meanGapMs = Mean(air.gapSlotsWin) * g_slotMs;
        double p99GapMs = Percentile(air.gapSlotsWin, 0.99) * g_slotMs;

        // Write one CSV row. shareMeeting is only meaningful for eMBB; we still
        // write it for all slices (it is the fraction of UEs at/above 20 Mb/s).
        // The last five columns are the airtime evidence for decision #4.
        g_csv << tStart << "," << tEnd << "," << kSliceName[s] << "," << activeUes << ","
              << throughputMbps << "," << meanDelayMs << "," << p99DelayMs << "," << lossPct << ","
              << shareMeeting << "," << (violation ? 1 : 0) << "," << (hadTraffic ? 1 : 0) << ","
              << airtimePct << "," << slotsUsed << "," << air.symbolsWin << "," << meanGapMs << ","
              << p99GapMs << "," << (violExFa ? 1 : 0) << "," << (violExAll ? 1 : 0) << ","
              << prbPct1 << "," << prbPct2 << "\n";

        // Reset the window accumulators for every UE of this slice.
        for (UeAcc& ue : g_ue[s])
        {
            ue.rxBytesWin = 0;
            ue.rxPktsWin = 0;
            ue.txPktsWin = 0;
            ue.delaysWin.clear();
            ue.causeWin.clear();
            for (int c = 0; c < 3; ++c)
            {
                ue.txWinC[c] = 0;
                ue.rxWinC[c] = 0;
            }
        }
        // Reset this slice's airtime window accumulators.
        air.symbolsWin = 0;
        air.tbBytesWin = 0;
        air.grantsWin = 0;
        air.slotsWin.clear();
        air.gapSlotsWin.clear();
    }
    g_csv.flush();

    // Re-arm for the next window, unless we are at/after the stop time.
    if (Simulator::Now() + g_window <= g_simStop)
    {
        Simulator::Schedule(g_window, &DumpWindow);
    }
}

// ===========================================================================
// 4. MAIN
// ===========================================================================
int
main(int argc, char* argv[])
{
    // -----------------------------------------------------------------------
    // 4.1 Command-line parameters. Defaults == the spec (docs/scenario.md).
    //     Every UE count and traffic parameter is overridable from the CLI.
    // -----------------------------------------------------------------------

    // --- radio / scenario ---
    double centralFrequency = 28e9;  // 28 GHz, FR2
    double bandwidth = 100e6;        // 100 MHz
    uint16_t numerology = 3;         // mu = 3 -> slot 0.125 ms
    double totalTxPower = 40.0;      // gNB total Tx power [dBm] over the BWP (downlink)
    double ueTxPower = 23.0;         // UE transmit power [dBm] (uplink; affects mMTC)
    double streetLength = 200.0;     // street length [m] (x axis)
    double sidewalkY = 4.0;          // sidewalk offset from street centre [m]
    double sensorSpanM = 0.0;        // mMTC span centred on gNB [m]; 0 => whole street

    // Bounded RLC buffer (replaces the demo's ~1 GB buffer; see note below).
    uint32_t rlcBufferBytes = 65536;    // 64 KB per bearer
    double rlcReorderingTimerMs = 10.0; // RLC UM t-Reordering timer [ms] (see note below)

    // --- UE counts per slice ---
    uint32_t nUrllc = 6; // delivery robots
    uint32_t nEmbb = 6;  // pedestrians (6 x 25 Mb/s = 150 Mb/s ~= 50 % cell load)
    uint32_t nMmtc = 30; // static sensors

    // --- traffic: URLLC (downlink CBR) ---
    uint32_t urllcPktBytes = 200;       // 200 B
    double urllcPeriodMs = 2.0;         // every 2 ms  (~0.8 Mb/s per UE)

    // --- traffic: eMBB (downlink CBR) ---
    double embbRateMbps = 25.0;         // ~25 Mb/s per UE
    uint32_t embbPktBytes = 1200;       // packet size for eMBB

    // --- traffic: mMTC (uplink CBR) ---
    uint32_t mmtcPktBytes = 100;        // 100 B
    double mmtcPeriodMs = 100.0;        // every 100 ms

    // --- simulation control ---
    Time simTime = MilliSeconds(10000); // 10 s for now
    Time appStart = MilliSeconds(300);  // let attach/beamforming settle first
    uint32_t rngRun = 1;                // RNG run number (= seed stream)
    std::string outputDir = "./";       // where the CSV goes
    std::string simTag = "baseline";    // tag appended to the CSV filename
    bool logging = false;
    // --- phase 2 ---
    std::string traceFile = "";   // trace CSV (export_trace.py); empty: no trace coupling
    double traceOffsetMs = 1000;  // trace time at simulation t = 0 (skip the label warm-up)
    std::string lever = "priority";
    std::string offsetFile = "";  // per-slot calibration offsets (absolute SNR alignment)
    uint32_t mcsBackoff = 4;
    bool sinrLog = true;
    bool fixedGeometry = true;     // traced UEs static + LOS: the trace alone drives the SINR
    double gnb2Frequency = 28.2e9; // gNB 2's own 100 MHz carrier

    CommandLine cmd(__FILE__);
    cmd.AddValue("centralFrequency", "Carrier centre frequency [Hz]", centralFrequency);
    cmd.AddValue("bandwidth", "System bandwidth [Hz]", bandwidth);
    cmd.AddValue("numerology", "NR numerology (mu) of the single BWP", numerology);
    cmd.AddValue("totalTxPower", "gNB total Tx power over the BWP [dBm] (downlink)", totalTxPower);
    cmd.AddValue("ueTxPower", "UE transmit power [dBm] (uplink; affects mMTC)", ueTxPower);
    cmd.AddValue("rlcBufferBytes", "Per-bearer RLC UM Tx buffer [B] (bounds queueing delay)",
                 rlcBufferBytes);
    cmd.AddValue("rlcReorderingTimerMs",
                 "RLC UM t-Reordering timer [ms] (how long the receiver waits for a missing "
                 "PDU before flushing; bounds reordering-stall delay)",
                 rlcReorderingTimerMs);
    cmd.AddValue("streetLength", "Street length along x [m]", streetLength);
    cmd.AddValue("sidewalkY", "Sidewalk offset from street centre [m]", sidewalkY);
    cmd.AddValue("sensorSpanM",
                 "Street span over which mMTC sensors are placed, centred on the gNB [m]; "
                 "0 = whole street",
                 sensorSpanM);
    cmd.AddValue("nUrllc", "Number of URLLC UEs (robots)", nUrllc);
    cmd.AddValue("nEmbb", "Number of eMBB UEs (pedestrians)", nEmbb);
    cmd.AddValue("nMmtc", "Number of mMTC UEs (sensors)", nMmtc);
    cmd.AddValue("urllcPktBytes", "URLLC packet size [B]", urllcPktBytes);
    cmd.AddValue("urllcPeriodMs", "URLLC inter-packet time [ms]", urllcPeriodMs);
    cmd.AddValue("embbRateMbps", "eMBB per-UE downlink rate [Mb/s]", embbRateMbps);
    cmd.AddValue("embbPktBytes", "eMBB packet size [B]", embbPktBytes);
    cmd.AddValue("mmtcPktBytes", "mMTC packet size [B]", mmtcPktBytes);
    cmd.AddValue("mmtcPeriodMs", "mMTC inter-packet time [ms]", mmtcPeriodMs);
    cmd.AddValue("simTime", "Total simulation time", simTime);
    cmd.AddValue("appStart", "Time at which traffic starts", appStart);
    cmd.AddValue("RngRun", "RNG run number (seed stream) for repeatable runs", rngRun);
    cmd.AddValue("outDir", "Directory where the KPI CSV is written", outputDir);
    cmd.AddValue("simTag", "Tag appended to the CSV filename", simTag);
    cmd.AddValue("logging", "Enable a few ns-3 info logs", logging);
    cmd.AddValue("traceFile", "Per-UE attenuation trace CSV (phase 2)", traceFile);
    cmd.AddValue("traceOffsetMs", "Trace time at simulation t = 0 [ms]", traceOffsetMs);
    cmd.AddValue("offsetFile", "Per-slot calibration offsets CSV (slot,offset_db)", offsetFile);
    std::string staticG2 = "";
    cmd.AddValue("strategy", "single | static | ho | dcswitch | dupsel | dupall", g_strategy);
    cmd.AddValue("staticG2", "static: comma list, 1 = URLLC UE i on gNB 2 (e.g. 1,1,0,1,1,1)",
                 staticG2);
    cmd.AddValue("trigger", "reactive | oracle | predictor", g_trigger);
    cmd.AddValue("warnMs", "oracle: warning horizon [ms]", g_warnMs);
    cmd.AddValue("holdMs", "reactive / predictor: warning kept after the last observation [ms]",
                 g_holdMs);
    cmd.AddValue("hoMs", "ho: interruption per handover [ms]", g_hoMs);
    cmd.AddValue("detectMs", "reactive: delay from the observed drop flag to the action [ms]",
                 g_detectMs);
    cmd.AddValue("xnMs", "dc strategies: extra delay of packets routed via gNB 2 [ms]", g_xnMs);
    cmd.AddValue("fixedGeometry", "traced UEs static and LOS in ns-3 (the trace carries mobility "
                 "and blockage)", fixedGeometry);
    cmd.AddValue("gnb2Frequency", "gNB 2 carrier centre frequency [Hz]", gnb2Frequency);
    cmd.AddValue("sinrLog", "Write the DL SINR log", sinrLog);
    // LOAD_BASED (5G-LENA default) splits a slot's symbols between beams by queue size: a
    // blocked eMBB user with a full queue takes the slots and starves the robots' beams.
    std::string symPerBeam = "LOAD_BASED";
    cmd.AddValue("symPerBeam", "Symbols per beam: LOAD_BASED | ROUND_ROBIN | PROPORTIONAL_FAIR",
                 symPerBeam);
    cmd.Parse(argc, argv);
    lever = "none"; // no scheduler boost in the two-gNB program
    mcsBackoff = 0;
    {
        std::stringstream ss(staticG2);
        std::string tok;
        while (std::getline(ss, tok, ','))
        {
            g_staticG2.push_back(std::stoi(tok));
        }
    }
    NS_ABORT_MSG_IF(g_strategy != "single" && g_strategy != "static" && g_strategy != "ho" &&
                        g_strategy != "dcswitch" &&
                        g_strategy != "dupsel" && g_strategy != "dupall",
                    "unknown --strategy " << g_strategy);
    NS_ABORT_MSG_IF(g_trigger != "reactive" && g_trigger != "oracle" && g_trigger != "predictor",
                    "unknown --trigger " << g_trigger);

    // Make the run repeatable and seed-controlled (step 0.6 asks for --RngRun).
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(rngRun);

    if (logging)
    {
        LogComponentEnable("BeamSliceBaseline", LOG_LEVEL_INFO);
    }

    g_appStart = appStart;
    g_simStop = simTime;
    g_slotsPerSubframe = 1u << numerology; // 2^mu slots per 1 ms subframe
    g_slotMs = 1.0 / g_slotsPerSubframe;   // slot duration in ms

    NS_ABORT_MSG_IF(centralFrequency < 0.5e9 || centralFrequency > 100e9,
                    "Carrier frequency out of the supported 0.5-100 GHz range.");

    // Per-bearer RLC UM transmit buffer. The reference demo set this to ~1 GB,
    // which is unrealistic: under overload the buffer never drops, so congestion
    // shows up as UNBOUNDED delay (bufferbloat) instead of loss, and the per-UE
    // buffer hides which slice is actually starved. We instead bound it.
    //
    // Default 64 KB per bearer is a BDP-scale, realistic value: at the eMBB
    // serving rate (~12-25 Mb/s per UE) it caps the per-bearer queueing delay to
    // ~20-40 ms (a video playout-buffer scale) while still holding several slots
    // of data, so HARQ retransmissions and scheduling jitter do not cause
    // spurious drops. NOTE: this is ONE value for every bearer; a real URLLC
    // slice would get a much smaller dedicated buffer so overload turns into
    // early loss rather than delay. Per-slice buffers come with the slice config
    // in phase 2. Must be set through Config before the devices are built.
    Config::SetDefault("ns3::NrRlcUm::MaxTxBufferSize", UintegerValue(rlcBufferBytes));

    // RLC UM t-Reordering timer (3GPP TS 38.322 section 5.2.2.2). When an RLC PDU
    // is missing (e.g. a HARQ failure on the mmWave link), the UM receiver holds
    // the following in-sequence PDUs and waits up to this timer before flushing
    // and moving on. ns-3/5G-LENA's default is 100 ms, an LTE-era value: for
    // URLLC that turns a single air loss into a ~100 ms delivery stall, which
    // dominates the p99 tail and would inflate any future BeamSlice gain.
    //
    // Default 10 ms here: 10 ms (ms10) is a valid 3GPP t-Reordering value
    // (TS 38.331 RLC-Config IE), and at numerology 3 (0.125 ms slots, HARQ RTT
    // ~1-2 ms) it still covers a couple of HARQ retransmissions, so genuine
    // reordering is recovered, while the worst-case reordering stall is bounded
    // to 10 ms instead of 100 ms. The shorter timer trades a late delivery for an
    // earlier loss declaration, which is the right choice for URLLC.
    Config::SetDefault("ns3::NrRlcUm::ReorderingTimer",
                       TimeValue(MilliSeconds((uint64_t)std::llround(rlcReorderingTimerMs))));

    // -----------------------------------------------------------------------
    // 4.2 Topology and mobility.
    //     Street along the x axis, from x=0 to x=streetLength. The gNB sits on
    //     the side of the street, 10 m high. UEs live near the street centre:
    //       - robots & pedestrians walk (RandomWalk2d) on the sidewalks,
    //       - sensors are static, lined up along both kerbs.
    // -----------------------------------------------------------------------
    NodeContainer gnbNode;
    gnbNode.Create(1);
    NodeContainer gnb2Node;
    gnb2Node.Create(1);

    NodeContainer ueUrllc;
    ueUrllc.Create(nUrllc);
    // The gNB-2 radio of each robot: a co-located twin node (one NR UE device per node; two
    // devices on one node confuse the EPC). Its receiver feeds the same accounting (first copy
    // wins), i.e. one dual-connected UE whose two MAC entities merge at the PDCP.
    NodeContainer ueUrllc2;
    ueUrllc2.Create(nUrllc);
    NodeContainer ueEmbb;
    ueEmbb.Create(nEmbb);
    NodeContainer ueMmtc;
    ueMmtc.Create(nMmtc);

    // --- gNB position: side of the street, mid-way along it, 10 m high ---
    MobilityHelper gnbMobility;
    gnbMobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    Ptr<ListPositionAllocator> gnbPos = CreateObject<ListPositionAllocator>();
    gnbPos->Add(Vector(streetLength / 2.0, sidewalkY + 6.0, 10.0)); // offset to the kerb side
    gnbMobility.SetPositionAllocator(gnbPos);
    gnbMobility.Install(gnbNode);
    {
        // gNB 2: opposite side of the street, same x (the Sionna feasibility position opp_x0)
        MobilityHelper m2;
        m2.SetMobilityModel("ns3::ConstantPositionMobilityModel");
        Ptr<ListPositionAllocator> p2 = CreateObject<ListPositionAllocator>();
        p2->Add(Vector(streetLength / 2.0, -(sidewalkY + 6.0), 10.0));
        m2.SetPositionAllocator(p2);
        m2.Install(gnb2Node);
    }

    // Helper to drop walking UEs onto the street with a RandomWalk2d model.
    // They start at random x along the street, at +/- sidewalkY, 1.5 m high,
    // and keep inside a rectangle covering the street.
    auto installWalkers = [&](NodeContainer c, double vmin, double vmax) {
        MobilityHelper mob;
        Ptr<RandomRectanglePositionAllocator> alloc =
            CreateObject<RandomRectanglePositionAllocator>();
        std::ostringstream xStr;
        xStr << "ns3::UniformRandomVariable[Min=0.0|Max=" << streetLength << "]";
        Ptr<UniformRandomVariable> xRv = CreateObject<UniformRandomVariable>();
        xRv->SetAttribute("Min", DoubleValue(0.0));
        xRv->SetAttribute("Max", DoubleValue(streetLength));
        // y is +sidewalkY or -sidewalkY (one of the two sidewalks).
        Ptr<UniformRandomVariable> yRv = CreateObject<UniformRandomVariable>();
        yRv->SetAttribute("Min", DoubleValue(-sidewalkY));
        yRv->SetAttribute("Max", DoubleValue(sidewalkY));
        alloc->SetX(xRv);
        alloc->SetY(yRv);
        alloc->SetZ(1.5);
        mob.SetPositionAllocator(alloc);

        std::ostringstream speed;
        speed << "ns3::UniformRandomVariable[Min=" << vmin << "|Max=" << vmax << "]";
        if (fixedGeometry)
        {
            mob.SetMobilityModel("ns3::ConstantPositionMobilityModel");
            mob.Install(c);
            return;
        }
        mob.SetMobilityModel(
            "ns3::RandomWalk2dMobilityModel",
            "Mode", StringValue("Time"),
            "Time", TimeValue(Seconds(1.0)),
            "Speed", StringValue(speed.str()),
            "Bounds", RectangleValue(Rectangle(0.0, streetLength, -sidewalkY, sidewalkY)));
        mob.Install(c);
    };

    installWalkers(ueUrllc, 1.0, 2.0); // robots: 1-2 m/s
    NS_ABORT_MSG_IF(!fixedGeometry, "the two-gNB program needs --fixedGeometry=true (twin nodes)");
    {
        MobilityHelper tm;
        tm.SetMobilityModel("ns3::ConstantPositionMobilityModel");
        Ptr<ListPositionAllocator> tp = CreateObject<ListPositionAllocator>();
        for (uint32_t i = 0; i < nUrllc; ++i)
        {
            tp->Add(ueUrllc.Get(i)->GetObject<MobilityModel>()->GetPosition());
        }
        tm.SetPositionAllocator(tp);
        tm.Install(ueUrllc2);
    }
    installWalkers(ueEmbb, 1.2, 1.6);  // pedestrians: ~1.4 m/s

    // --- mMTC sensors: static, evenly spaced along both kerbs ---
    MobilityHelper sensorMobility;
    sensorMobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    Ptr<ListPositionAllocator> sensorPos = CreateObject<ListPositionAllocator>();
    // Spread sensors over a span centred on the gNB's x position. With
    // sensorSpanM < streetLength the far/NLOS sensors move closer to the gNB,
    // which raises their uplink SINR (path loss ~ 20*log10(distance)).
    double gnbX = streetLength / 2.0;
    double span = (sensorSpanM > 0.0) ? std::min(sensorSpanM, streetLength) : streetLength;
    double x0 = std::max(0.0, gnbX - span / 2.0);
    double x1 = std::min(streetLength, gnbX + span / 2.0);
    for (uint32_t i = 0; i < nMmtc; ++i)
    {
        double x = (nMmtc > 1) ? (x0 + (x1 - x0) * i / (nMmtc - 1)) : gnbX;
        double y = (i % 2 == 0) ? sidewalkY : -sidewalkY; // alternate kerbs
        sensorPos->Add(Vector(x, y, 1.5));
    }
    sensorMobility.SetPositionAllocator(sensorPos);
    sensorMobility.Install(ueMmtc);

    // -----------------------------------------------------------------------
    // 4.3 NR helpers (same pattern as cttc-nr-demo.cc):
    //       nrEpcHelper            -> the core network (EPC)
    //       idealBeamformingHelper -> beamforming (here: ideal CellScan)
    //       nrHelper               -> builds and wires the NR stack
    //       channelHelper          -> the spectrum channel (UMi Street Canyon)
    // -----------------------------------------------------------------------
    Ptr<NrPointToPointEpcHelper> nrEpcHelper = CreateObject<NrPointToPointEpcHelper>();
    Ptr<IdealBeamformingHelper> idealBeamformingHelper = CreateObject<IdealBeamformingHelper>();
    Ptr<NrHelper> nrHelper = CreateObject<NrHelper>();

    nrHelper->SetBeamformingHelper(idealBeamformingHelper);
    nrHelper->SetEpcHelper(nrEpcHelper);

    // Scheduler: OFDMA Proportional Fair, as asked (no slice quotas yet).
    nrHelper->SetSchedulerTypeId(BoostPfScheduler::GetTypeId());
    nrHelper->SetSchedulerAttribute("SymPerBeamType", StringValue(symPerBeam));
    BoostPfScheduler::s_priority = (lever == "priority" || lever == "both");
    BoostPfScheduler::s_mcsBackoff =
        static_cast<uint8_t>((lever == "mcs" || lever == "both") ? mcsBackoff : 0);

    // --- Spectrum: ONE operational band, ONE CC, ONE BWP at 28 GHz/100 MHz ---
    BandwidthPartInfoPtrVector allBwps;
    CcBwpCreator ccBwpCreator;
    const uint8_t numCcPerBand = 1;
    CcBwpCreator::SimpleOperationBandConf bandConf(centralFrequency, bandwidth, numCcPerBand);
    OperationBandInfo band = ccBwpCreator.CreateOperationBandContiguousCc(bandConf);
    CcBwpCreator::SimpleOperationBandConf bandConf2(gnb2Frequency, bandwidth, numCcPerBand);
    OperationBandInfo band2 = ccBwpCreator.CreateOperationBandContiguousCc(bandConf2);

    // --- Channel: 3GPP TR 38.901 UMi Street Canyon, ThreeGpp fading ---
    // ConfigureFactories(scenario, condition, fading): "UMi" street canyon,
    // "Default" LOS/NLOS condition model, "ThreeGpp" spectrum/fading.
    Ptr<NrChannelHelper> channelHelper = CreateObject<NrChannelHelper>();
    channelHelper->ConfigureFactories("UMi", fixedGeometry ? "LOS" : "Default", "ThreeGpp");
    // Keep the channel condition static (no re-roll) and shadowing off, so runs
    // are reproducible across seeds for this first baseline. These are the two
    // knobs the reference demo exposes as well.
    if (!fixedGeometry)
    {
    channelHelper->SetChannelConditionModelAttribute("UpdatePeriod", TimeValue(MilliSeconds(0)));
    }
    channelHelper->SetPathlossAttribute("ShadowingEnabled", BooleanValue(false));
    channelHelper->AssignChannelsToBands({band, band2});
    Ptr<TraceAttenuationLossModel> traceLoss;
    g_traceOffsetMs = traceOffsetMs;
    if (!traceFile.empty())
    {
        NS_ABORT_MSG_IF(!LoadTrace(traceFile), "cannot read trace " << traceFile);
        NS_ABORT_MSG_IF(!offsetFile.empty() && !LoadOffsets(offsetFile),
                        "cannot read offsets " << offsetFile);
        traceLoss = CreateObject<TraceAttenuationLossModel>();
        band.GetBwpAt(0, 0)->GetChannel()->AddPropagationLossModel(traceLoss);
        band2.GetBwpAt(0, 0)->GetChannel()->AddPropagationLossModel(traceLoss);
    }
    allBwps = CcBwpCreator::GetAllBwps({band});
    BandwidthPartInfoPtrVector bwps2 = CcBwpCreator::GetAllBwps({band2});

    Packet::EnableChecking();
    Packet::EnablePrinting();

    // --- Beamforming: ideal CellScan (oracle best-beam, instantaneous) ---
    idealBeamformingHelper->SetAttribute("BeamformingMethod",
                                         TypeIdValue(CellScanBeamforming::GetTypeId()));

    // Core latency between the EPC and the remote host (keep it 0 for now).
    nrEpcHelper->SetAttribute("S1uLinkDelay", TimeValue(MilliSeconds(0)));

    // --- Antennas ---
    // UE: 1x2 array of isotropic elements.
    nrHelper->SetUeAntennaAttribute("NumRows", UintegerValue(1));
    nrHelper->SetUeAntennaAttribute("NumColumns", UintegerValue(2));
    nrHelper->SetUeAntennaAttribute("AntennaElement",
                                    PointerValue(CreateObject<IsotropicAntennaModel>()));
    // UE transmit power (uplink). 5G-LENA's default is only 2 dBm, which is far
    // below a real handset and starves the mMTC uplink; 23 dBm is the 3GPP
    // Power Class 3 maximum UE output power and a realistic baseline.
    nrHelper->SetUePhyAttribute("TxPower", DoubleValue(ueTxPower));
    // gNB: 8x8 array of isotropic elements.
    nrHelper->SetGnbAntennaAttribute("NumRows", UintegerValue(8));
    nrHelper->SetGnbAntennaAttribute("NumColumns", UintegerValue(8));
    nrHelper->SetGnbAntennaAttribute("AntennaElement",
                                     PointerValue(CreateObject<IsotropicAntennaModel>()));

    // -----------------------------------------------------------------------
    // 4.4 Install the NR stack on the devices.
    //     With a single BWP, every UE and every bearer maps to BWP 0, so we do
    //     not need the BwpManager routing or dedicated QoS flows yet.
    // -----------------------------------------------------------------------
    NetDeviceContainer gnbDev = nrHelper->InstallGnbDevice(gnbNode, allBwps);
    NetDeviceContainer gnb2Dev = nrHelper->InstallGnbDevice(gnb2Node, bwps2);
    NetDeviceContainer urllcDev = nrHelper->InstallUeDevice(ueUrllc, allBwps);
    NetDeviceContainer urllcDev2 = nrHelper->InstallUeDevice(ueUrllc2, bwps2); // link to gNB 2
    NetDeviceContainer embbDev = nrHelper->InstallUeDevice(ueEmbb, allBwps);
    NetDeviceContainer mmtcDev = nrHelper->InstallUeDevice(ueMmtc, allBwps);

    // Assign deterministic RNG streams to the radio objects (repeatable runs).
    int64_t stream = 1;
    stream += nrHelper->AssignStreams(gnbDev, stream);
    stream += nrHelper->AssignStreams(gnb2Dev, stream);
    stream += nrHelper->AssignStreams(urllcDev2, stream);
    stream += nrHelper->AssignStreams(urllcDev, stream);
    stream += nrHelper->AssignStreams(embbDev, stream);
    stream += nrHelper->AssignStreams(mmtcDev, stream);

    // Per-node (per-BWP) configuration: numerology and Tx power on BWP 0.
    // Single BWP => the whole Tx power budget goes to it.
    double powerLin = std::pow(10, totalTxPower / 10.0);
    NrHelper::GetGnbPhy(gnbDev.Get(0), 0)->SetAttribute("Numerology", UintegerValue(numerology));
    NrHelper::GetGnbPhy(gnbDev.Get(0), 0)
        ->SetAttribute("TxPower", DoubleValue(10 * std::log10(powerLin)));
    NrHelper::GetGnbPhy(gnb2Dev.Get(0), 0)->SetAttribute("Numerology", UintegerValue(numerology));
    NrHelper::GetGnbPhy(gnb2Dev.Get(0), 0)
        ->SetAttribute("TxPower", DoubleValue(10 * std::log10(powerLin)));

    // -----------------------------------------------------------------------
    // 4.5 Internet stack, IP addresses, and attach.
    // -----------------------------------------------------------------------
    // A remote host behind the EPC that is the other end of all traffic.
    auto [remoteHost, remoteHostAddr] =
        nrEpcHelper->SetupRemoteHost("100Gb/s", 2500, Seconds(0.0));

    InternetStackHelper internet;
    internet.Install(ueUrllc);
    internet.Install(ueUrllc2);
    internet.Install(ueEmbb);
    internet.Install(ueMmtc);

    Ipv4InterfaceContainer urllcIp = nrEpcHelper->AssignUeIpv4Address(urllcDev);
    Ipv4InterfaceContainer urllcIp2 = nrEpcHelper->AssignUeIpv4Address(urllcDev2);
    Ipv4InterfaceContainer embbIp = nrEpcHelper->AssignUeIpv4Address(embbDev);
    Ipv4InterfaceContainer mmtcIp = nrEpcHelper->AssignUeIpv4Address(mmtcDev);

    // For UPLINK traffic (mMTC) the UE must know how to reach the remote host:
    // give every UE a default route via the EPC gateway.
    Ipv4StaticRoutingHelper ipv4RoutingHelper;
    auto setDefaultRoute = [&](NodeContainer c) {
        for (uint32_t i = 0; i < c.GetN(); ++i)
        {
            Ptr<Ipv4StaticRouting> r =
                ipv4RoutingHelper.GetStaticRouting(c.Get(i)->GetObject<Ipv4>());
            r->SetDefaultRoute(nrEpcHelper->GetUeDefaultGatewayAddress(), 1);
        }
    };
    setDefaultRoute(ueUrllc);
    setDefaultRoute(ueUrllc2);
    setDefaultRoute(ueEmbb);
    setDefaultRoute(ueMmtc);

    // Attach each UE to the (only) gNB.
    nrHelper->AttachToClosestGnb(urllcDev, gnbDev);
    nrHelper->AttachToClosestGnb(urllcDev2, gnb2Dev);
    nrHelper->AttachToClosestGnb(embbDev, gnbDev);
    nrHelper->AttachToClosestGnb(mmtcDev, gnbDev);

    // --- Decision #4 instrumentation ---
    // Tap the gNB MAC scheduling traces (DL for URLLC/eMBB, UL for mMTC) so we
    // can measure per-slice airtime and per-UE service gaps.
    Ptr<NrGnbMac> gnbMac = NrHelper::GetGnbMac(gnbDev.Get(0), 0);
    gnbMac->TraceConnectWithoutContext("DlScheduling", MakeBoundCallback(&SchedTrace, 0));
    gnbMac->TraceConnectWithoutContext("UlScheduling", MakeBoundCallback(&SchedTrace, 0));
    Ptr<NrGnbMac> gnb2Mac = NrHelper::GetGnbMac(gnb2Dev.Get(0), 0);
    gnb2Mac->TraceConnectWithoutContext("DlScheduling", MakeBoundCallback(&SchedTrace, 1));
    gnb2Mac->TraceConnectWithoutContext("UlScheduling", MakeBoundCallback(&SchedTrace, 1));
    g_seModel = CreateObject<NrLteMiErrorModel>();

    // RNTIs are assigned during RRC connection setup, which completes shortly
    // after the simulation starts. Build the RNTI->slice map just before the
    // traffic (and the first KPI window) begins, so every grant can be attributed.
    Simulator::Schedule(appStart - MilliSeconds(50), [&]() {
        auto reg = [&](NetDeviceContainer devs, SliceId sl, int g) {
            for (uint32_t i = 0; i < devs.GetN(); ++i)
            {
                Ptr<NrUeNetDevice> ued = DynamicCast<NrUeNetDevice>(devs.Get(i));
                g_rntiSlice[{g, ued->GetMac(0)->GetRnti()}] = sl;
            }
        };
        reg(urllcDev, URLLC, 0);
        reg(urllcDev2, URLLC, 1);
        reg(embbDev, EMBB, 0);
        reg(mmtcDev, MMTC, 0);
        uint16_t cell1 = DynamicCast<NrGnbNetDevice>(gnbDev.Get(0))->GetCellId();
        uint16_t cell2 = DynamicCast<NrGnbNetDevice>(gnb2Dev.Get(0))->GetCellId();
        for (uint32_t i = 0; i < urllcDev.GetN(); ++i)
        {
            uint16_t r = DynamicCast<NrUeNetDevice>(urllcDev.Get(i))->GetMac(0)->GetRnti();
            g_urllcRnti.push_back(r);
            g_rntiLabel[{cell1, r}] = "URLLC," + std::to_string(i) + ",0";
            uint16_t r2 = DynamicCast<NrUeNetDevice>(urllcDev2.Get(i))->GetMac(0)->GetRnti();
            g_rntiLabel[{cell2, r2}] = "URLLC," + std::to_string(i) + ",1";
        }
        for (uint32_t i = 0; i < embbDev.GetN(); ++i)
        {
            uint16_t r = DynamicCast<NrUeNetDevice>(embbDev.Get(i))->GetMac(0)->GetRnti();
            g_rntiLabel[{cell1, r}] = "eMBB," + std::to_string(i) + ",0";
        }
        g_rbNum[0] = NrHelper::GetGnbPhy(gnbDev.Get(0), 0)->GetRbNum();
        g_rbNum[1] = NrHelper::GetGnbPhy(gnb2Dev.Get(0), 0)->GetRbNum();
        g_lastObsMs.assign(g_urllcRnti.size(), -1.0);
        g_lastAlarmMs.assign(g_urllcRnti.size(), -1.0);
        if (!traceFile.empty())
        {
            Simulator::ScheduleNow(&Controller);
        }
    });
    if (traceLoss)
    {
        for (uint32_t i = 0; i < ueUrllc.GetN() && i < 6; ++i)
        {
            traceLoss->SetSlot(ueUrllc.Get(i)->GetObject<MobilityModel>(), static_cast<int>(i));
            traceLoss->SetSlot(ueUrllc2.Get(i)->GetObject<MobilityModel>(), static_cast<int>(i));
        }
        for (uint32_t i = 0; i < ueEmbb.GetN() && i < 6; ++i)
        {
            traceLoss->SetSlot(ueEmbb.Get(i)->GetObject<MobilityModel>(), 6 + static_cast<int>(i));
        }
        traceLoss->SetGnb(gnbNode.Get(0)->GetObject<MobilityModel>(), 0);
        traceLoss->SetGnb(gnb2Node.Get(0)->GetObject<MobilityModel>(), 1);
    }
    if (sinrLog)
    {
        auto con = [&](NetDeviceContainer devs) {
            for (uint32_t i = 0; i < devs.GetN(); ++i)
            {
                NrHelper::GetUePhy(devs.Get(i), 0)
                    ->TraceConnectWithoutContext("DlDataSinr", MakeCallback(&DlSinrTrace));
            }
        };
        con(urllcDev);
        con(urllcDev2);
        con(embbDev);
    }

    // -----------------------------------------------------------------------
    // 4.6 Traffic + measurement wiring.
    //     We use OnOff (sender) + PacketSink (receiver) with
    //     "EnableSeqTsSizeHeader" so every packet carries its send timestamp.
    //     We attribute each packet to a UE/slice by binding a UeAcc* into the
    //     Tx/Rx trace callbacks.
    //
    //     DL slices (URLLC, eMBB): OnOff on the remote host -> PacketSink on UE.
    //     UL slice  (mMTC):        OnOff on the UE -> PacketSink on remote host.
    //
    //     To get per-UE attribution on the uplink too, each mMTC UE sends to a
    //     distinct port on the remote host, with one PacketSink per port.
    // -----------------------------------------------------------------------

    // Reserve the per-UE accumulator vectors so pointers stay valid.
    g_ue[URLLC].resize(nUrllc);
    g_route.assign(nUrllc, Route());
    for (Route& r : g_route)
    {
        r.mask = g_strategy == "dupall" ? 3 : 1;
        size_t ui = &r - &g_route[0];
        if (g_strategy == "static" && ui < g_staticG2.size() && g_staticG2[ui])
        {
            r.mask = 2;
        }
    }
    g_ue[EMBB].resize(nEmbb);
    g_ue[MMTC].resize(nMmtc);

    ApplicationContainer serverApps; // the PacketSinks
    ApplicationContainer clientApps; // the OnOff senders

    // CBR via OnOff: always "on" (OffTime = 0), constant DataRate and PacketSize
    // => fixed inter-packet time = PacketSize*8 / DataRate.
    const std::string kOnTime = "ns3::ConstantRandomVariable[Constant=1.0]";
    const std::string kOffTime = "ns3::ConstantRandomVariable[Constant=0.0]";

    // DataRate for a "pktBytes every periodMs" CBR stream.
    auto rateFromPeriod = [](uint32_t pktBytes, double periodMs) {
        return DataRate(static_cast<uint64_t>(pktBytes * 8.0 / (periodMs / 1000.0)));
    };

    // --- URLLC: downlink, pktBytes every periodMs ---
    {
        DataRate rate = rateFromPeriod(urllcPktBytes, urllcPeriodMs);
        for (uint32_t i = 0; i < nUrllc; ++i)
        {
            g_ue[URLLC][i].slice = URLLC;
            g_ue[URLLC][i].idInSlice = i;
            uint16_t port = 10000 + i;

            // Sink on the UE (receiver of downlink).
            PacketSinkHelper sink("ns3::UdpSocketFactory",
                                  InetSocketAddress(Ipv4Address::GetAny(), port));
            sink.SetAttribute("EnableSeqTsSizeHeader", BooleanValue(true));
            ApplicationContainer sinkApp = sink.Install(ueUrllc.Get(i));
            sinkApp.Get(0)->TraceConnectWithoutContext(
                "RxWithSeqTsSize", MakeBoundCallback(&UrllcRxCallback, &g_ue[URLLC][i]));
            serverApps.Add(sinkApp);
            ApplicationContainer sinkApp2 = sink.Install(ueUrllc2.Get(i));
            sinkApp2.Get(0)->TraceConnectWithoutContext(
                "RxWithSeqTsSize", MakeBoundCallback(&UrllcRxCallback, &g_ue[URLLC][i]));
            serverApps.Add(sinkApp2);

            // Per-packet path sender on the remote host (gNB 1 / gNB 2 address of this UE).
            Ptr<UrllcPathSender> snd = CreateObject<UrllcPathSender>();
            snd->Setup(i, urllcIp.GetAddress(i), urllcIp2.GetAddress(i), port, urllcPktBytes,
                       urllcPeriodMs);
            remoteHost->AddApplication(snd);
            g_senders.push_back(snd);
            clientApps.Add(snd);
        }
        (void)rate;
    }

    // --- eMBB: downlink, embbRateMbps per UE ---
    {
        DataRate rate(static_cast<uint64_t>(embbRateMbps * 1e6));
        for (uint32_t i = 0; i < nEmbb; ++i)
        {
            g_ue[EMBB][i].slice = EMBB;
            g_ue[EMBB][i].idInSlice = i;
            uint16_t port = 20000 + i;

            PacketSinkHelper sink("ns3::UdpSocketFactory",
                                  InetSocketAddress(Ipv4Address::GetAny(), port));
            sink.SetAttribute("EnableSeqTsSizeHeader", BooleanValue(true));
            ApplicationContainer sinkApp = sink.Install(ueEmbb.Get(i));
            sinkApp.Get(0)->TraceConnectWithoutContext(
                "RxWithSeqTsSize", MakeBoundCallback(&RxCallback, &g_ue[EMBB][i]));
            serverApps.Add(sinkApp);

            OnOffHelper onoff("ns3::UdpSocketFactory",
                              InetSocketAddress(embbIp.GetAddress(i), port));
            onoff.SetAttribute("EnableSeqTsSizeHeader", BooleanValue(true));
            onoff.SetAttribute("OnTime", StringValue(kOnTime));
            onoff.SetAttribute("OffTime", StringValue(kOffTime));
            onoff.SetAttribute("DataRate", DataRateValue(rate));
            onoff.SetAttribute("PacketSize", UintegerValue(embbPktBytes));
            ApplicationContainer app = onoff.Install(remoteHost);
            app.Get(0)->TraceConnectWithoutContext(
                "TxWithSeqTsSize", MakeBoundCallback(&TxCallback, &g_ue[EMBB][i]));
            clientApps.Add(app);
        }
    }

    // --- mMTC: uplink, pktBytes every periodMs, one port per UE ---
    {
        DataRate rate = rateFromPeriod(mmtcPktBytes, mmtcPeriodMs);
        for (uint32_t i = 0; i < nMmtc; ++i)
        {
            g_ue[MMTC][i].slice = MMTC;
            g_ue[MMTC][i].idInSlice = i;
            uint16_t port = 30000 + i;

            // Sink on the remote host (receiver of uplink), one port per UE.
            PacketSinkHelper sink("ns3::UdpSocketFactory",
                                  InetSocketAddress(Ipv4Address::GetAny(), port));
            sink.SetAttribute("EnableSeqTsSizeHeader", BooleanValue(true));
            ApplicationContainer sinkApp = sink.Install(remoteHost);
            sinkApp.Get(0)->TraceConnectWithoutContext(
                "RxWithSeqTsSize", MakeBoundCallback(&RxCallback, &g_ue[MMTC][i]));
            serverApps.Add(sinkApp);

            // OnOff on the UE, destined to the remote host.
            OnOffHelper onoff("ns3::UdpSocketFactory",
                              InetSocketAddress(remoteHostAddr, port));
            onoff.SetAttribute("EnableSeqTsSizeHeader", BooleanValue(true));
            onoff.SetAttribute("OnTime", StringValue(kOnTime));
            onoff.SetAttribute("OffTime", StringValue(kOffTime));
            onoff.SetAttribute("DataRate", DataRateValue(rate));
            onoff.SetAttribute("PacketSize", UintegerValue(mmtcPktBytes));
            ApplicationContainer app = onoff.Install(ueMmtc.Get(i));
            app.Get(0)->TraceConnectWithoutContext(
                "TxWithSeqTsSize", MakeBoundCallback(&TxCallback, &g_ue[MMTC][i]));
            clientApps.Add(app);
        }
    }

    serverApps.Start(Seconds(0.0)); // sinks listen from the start
    clientApps.Start(appStart);
    serverApps.Stop(simTime);
    clientApps.Stop(simTime);

    // -----------------------------------------------------------------------
    // 4.7 Open the CSV and schedule the first KPI window dump.
    // -----------------------------------------------------------------------
    mkdir(outputDir.c_str(), 0755); // no-op if it already exists
    std::string csvPath = outputDir + "/kpis_" + simTag + "_run" + std::to_string(rngRun) + ".csv";
    g_csv.open(csvPath.c_str(), std::ofstream::out | std::ofstream::trunc);
    if (sinrLog)
    {
        std::string sinrPath =
            outputDir + "/sinr_" + simTag + "_run" + std::to_string(rngRun) + ".csv";
        g_sinr.open(sinrPath.c_str(), std::ofstream::out | std::ofstream::trunc);
        g_sinr << "t_ms,slice,ue,gnb,sinr_db\n";
    }
    if (!g_csv.is_open())
    {
        std::cerr << "Cannot open CSV file " << csvPath << std::endl;
        return 1;
    }
    g_csv.setf(std::ios_base::fixed);
    g_csv << "window_start_s,window_end_s,slice,active_ues,throughput_mbps,mean_delay_ms,"
             "p99_delay_ms,loss_pct,ue_share_meeting_tput,sla_violation,had_traffic,"
             "airtime_pct,slots_used,sched_symbols,mean_service_gap_ms,p99_service_gap_ms,"
             "viol_excl_fa,viol_excl_all,prb_pct_gnb1,prb_pct_gnb2\n";

    // First dump one window after traffic starts, then every window until stop.
    Simulator::Schedule(appStart + g_window, &DumpWindow);

    // -----------------------------------------------------------------------
    // 4.8 Run.
    // -----------------------------------------------------------------------
    NS_LOG_INFO("Starting BeamSlice baseline: " << nUrllc << " URLLC, " << nEmbb << " eMBB, "
                                                << nMmtc << " mMTC UEs");
    Simulator::Stop(simTime);
    Simulator::Run();
    g_csv.close();
    if (g_sinr.is_open())
    {
        g_sinr.close();
    }
    std::cout << "strategy=" << g_strategy << " trigger=" << g_trigger << " hoMs=" << g_hoMs
              << " xnMs=" << g_xnMs << " warned share of URLLC UE-steps="
              << (g_policySteps ? 100.0 * g_boostSteps / g_policySteps : 0.0) << " %\n";
    {
        double measured = (simTime - appStart).GetSeconds();
        double ueMin = measured / 60.0 * nUrllc;
        double slots = measured * 1000.0 / g_slotMs;
        std::cout << "SWITCH switches_true=" << g_switches[1] << " switches_false=" << g_switches[2]
                  << " per_UE_min=" << (ueMin > 0 ? (g_switches[1] + g_switches[2]) / ueMin : 0.0)
                  << " episodes_true=" << g_episodes[1] << " episodes_false=" << g_episodes[2]
                  << " viol_windows_caused_by_false_alarm_switch=" << g_violByFa
                  << " viol_windows_caused_by_true_switch=" << g_violByTrue
                  << " duplicate_copies_rx=" << g_dupRx << "\n";
        for (int g = 0; g < 2; ++g)
        {
            std::cout << "PRB gnb" << (g + 1) << " rb=" << g_rbNum[g];
            for (int s = 0; s < N_SLICES; ++s)
            {
                double pct = g_rbNum[g] ? 100.0 * g_prbSlots[g][s] / (g_rbNum[g] * slots) : 0.0;
                std::cout << " " << kSliceName[s] << "_pct=" << pct;
            }
            std::cout << "\n";
        }
    }

    // -----------------------------------------------------------------------
    // 4.9 Final per-slice summary (printed to stdout).
    // -----------------------------------------------------------------------
    std::cout << "\n================ BeamSlice baseline summary ================\n";
    std::cout << "RngRun=" << rngRun << "  simTime=" << simTime.GetSeconds() << " s  window="
              << g_window.GetMilliSeconds() << " ms\n";
    std::cout << "SLAs: URLLC p99<=" << g_sla.urllcP99DelayMs << " ms & loss<=" << g_sla.urllcLossPct
              << " % | eMBB per-UE>=" << g_sla.embbPerUeMbps
              << " Mb/s | mMTC delivery>=" << g_sla.mmtcDeliveryPct << " % & p99<="
              << g_sla.mmtcDelayMs << " ms\n";
    std::cout << std::fixed;
    std::cout.precision(3);
    std::cout << "\n"
              << std::string(96, '-') << "\n";
    std::cout << "slice | mean_tput(Mb/s) | mean_delay(ms) | p99_delay(ms) | loss(%) | "
                 "SLA_violation_rate\n";
    std::cout << std::string(96, '-') << "\n";

    for (int s = 0; s < N_SLICES; ++s)
    {
        double meanTput = Mean(g_hist[s].winThroughputMbps);
        double meanDelay = Mean(g_hist[s].allDelaysMs);
        double p99Delay = Percentile(g_hist[s].allDelaysMs, 0.99);
        double loss =
            (g_hist[s].txTot > 0)
                ? 100.0 * ((double)g_hist[s].txTot - (double)g_hist[s].rxTot) / g_hist[s].txTot
                : 0.0;
        if (loss < 0.0)
        {
            loss = 0.0;
        }
        double violRate =
            (g_hist[s].windows > 0) ? (double)g_hist[s].violations / g_hist[s].windows : 0.0;

        std::cout << std::setw(5) << kSliceName[s] << " | " << std::setw(15) << meanTput << " | "
                  << std::setw(14) << meanDelay << " | " << std::setw(13) << p99Delay << " | "
                  << std::setw(7) << loss << " | " << std::setw(10) << (violRate * 100.0) << " %  ("
                  << g_hist[s].violations << "/" << g_hist[s].windows << " windows)\n";
    }
    std::cout << std::string(96, '-') << "\n";

    // --- Airtime / beam time-sharing evidence (decision #4) ---
    // "airtime" = share of all symbol-slots the scheduler granted to the slice.
    // "gap between grants" = how long a UE waited between two consecutive grants,
    // i.e. how long its packets sat in its OWN buffer waiting for the beam.
    std::cout << "\nScheduler airtime & beam time-sharing (why URLLC waits):\n";
    double measuredSec = (simTime - appStart).GetSeconds();
    double totalSlots = measuredSec * 1000.0 / g_slotMs;
    for (int s = 0; s < N_SLICES; ++s)
    {
        double airPct = (totalSlots > 0) ? 100.0 * g_air[s].symbolsTot / (totalSlots * 14.0) : 0.0;
        double meanGap = Mean(g_air[s].gapSlotsAll) * g_slotMs;
        double p99Gap = Percentile(g_air[s].gapSlotsAll, 0.99) * g_slotMs;
        std::cout << "  " << std::setw(5) << kSliceName[s] << " : airtime " << std::setw(6) << airPct
                  << " % | mean gap between grants " << std::setw(7) << meanGap << " ms | p99 gap "
                  << std::setw(7) << p99Gap << " ms\n";
    }
    std::cout << "  (slot = " << g_slotMs << " ms; mapped " << g_rntiSlice.size() << " RNTIs)\n";

    std::cout << "\nKPI CSV written to: " << csvPath << "\n";
    std::cout << "============================================================\n";

    Simulator::Destroy();
    return 0;
}
