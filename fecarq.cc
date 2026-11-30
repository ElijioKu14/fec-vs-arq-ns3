/*
 * fecarq.cc - ns-3 validation of the Python FEC vs. ARQ experiment (E3/E4).
 *
 * Two nodes on a 10 Mbps point-to-point link (one-way delay = RTT/2).
 * Data frames are sized to the coded frame length of each method and pass a
 * custom receive error model that
 *   1. draws bit errors from the same channel models as channel.py
 *      (C1 binary symmetric, C2 Gilbert-Elliott with bad-state BER 0.5), as one
 *      continuous stream across all transmitted frames, and
 *   2. decodes them exactly as the Python fast path does (Hamming table,
 *      BCH(63,51) syndrome table, Reed-Solomon t-limit, CRC-32 syndrome).
 * Protocols: FEC only (M1 Hamming, M2 BCH, M3 RS), Stop-and-Wait and
 * Selective Repeat over CRC-32 (window 1 / W / unlimited), Hybrid ARQ with
 * RS(255,227). Retransmissions are timed by the simulator (timeouts, link
 * busy time), not by formula, so the run checks Python's delay model.
 * Options per run: interleaver depth for FEC (cross-frame block interleaver as in
 * interleaver.py; the receiver decodes a codeword only when its group has arrived,
 * so the buffering delay is simulated), and a finite device queue with an unpaced
 * sender (queue > 0), where overflow and timeouts are simulated too.
 *
 *   ./fecarq --tasks=tasks.csv --out=results.csv     run a list of points
 *   ./fecarq --test=vectors.csv                      decoder unit test
 */
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace ns3;

static const uint32_t K_BITS = 1784;  // payload bits per frame
static const uint32_t MAX_ATTEMPTS = 8;

// ------------------------------------------------------------------ decoders
static const std::array<uint32_t, 63> BCH_COLS = {
    2716, 1358, 679,  3023, 3963, 3361, 3084, 1542, 771,  2845, 3858, 1929, 2392, 1196, 598, 299,
    2569, 3992, 1996, 998,  499,  2661, 4014, 2007, 2423, 3623, 3471, 3163, 3249, 3268, 1634, 817,
    2820, 1410, 705,  3068, 1534, 767,  3043, 3949, 3370, 1685, 2518, 1259, 2281, 3816, 1908, 954,
    477,  2674, 1337, 2048, 1024, 512,  256,  128,  64,   32,   16,   8,    4,    2,    1};

struct Decoders
{
    std::array<uint8_t, 128> ham;    // 7-bit error pattern (bit 6 = position 0) -> residual pattern
    std::vector<int64_t> bchCorr;    // syndrome -> correction pattern (bit 62 = position 0), -1 none
    std::vector<uint32_t> crcSyn;    // per-bit CRC syndrome of a 1,816-bit frame

    Decoders()
    {
        // Hamming (7,4): codeword d0 d1 d2 d3 p0 p1 p2, H = [P^T | I3]
        const int P[4][3] = {{1, 1, 0}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};
        uint8_t col[7];
        for (int j = 0; j < 7; j++)
        {
            int s = 0;
            for (int r = 0; r < 3; r++)
            {
                int h = j < 4 ? P[j][r] : (j - 4 == r ? 1 : 0);
                s = (s << 1) | h;
            }
            col[j] = s;
        }
        for (int e = 0; e < 128; e++)
        {
            int s = 0;
            for (int j = 0; j < 7; j++)
            {
                if ((e >> (6 - j)) & 1)
                {
                    s ^= col[j];
                }
            }
            int r = e;
            for (int j = 0; j < 7; j++)
            {
                if (s != 0 && s == col[j])
                {
                    r ^= 1 << (6 - j);
                }
            }
            ham[e] = r;
        }
        // BCH (63,51): bounded-distance decoding, t = 2
        bchCorr.assign(4096, -1);
        bchCorr[0] = 0;
        for (int i = 0; i < 63; i++)
        {
            bchCorr[BCH_COLS[i]] = int64_t(1) << (62 - i);
            for (int j = i + 1; j < 63; j++)
            {
                bchCorr[BCH_COLS[i] ^ BCH_COLS[j]] = (int64_t(1) << (62 - i)) | (int64_t(1) << (62 - j));
            }
        }
        // CRC-32 (zlib) syndromes, bits MSB-first within bytes, as in arq.py
        uint32_t table[256];
        for (uint32_t n = 0; n < 256; n++)
        {
            uint32_t c = n;
            for (int k = 0; k < 8; k++)
            {
                c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            }
            table[n] = c;
        }
        auto crc = [&](const std::vector<uint8_t>& b) {
            uint32_t c = 0xFFFFFFFFu;
            for (uint8_t x : b)
            {
                c = table[(c ^ x) & 0xFF] ^ (c >> 8);
            }
            return c ^ 0xFFFFFFFFu;
        };
        std::vector<uint8_t> buf(223, 0);
        uint32_t zero = crc(buf);
        crcSyn.resize(K_BITS + 32);
        for (uint32_t i = 0; i < K_BITS; i++)
        {
            buf[i / 8] = 0x80 >> (i % 8);
            crcSyn[i] = crc(buf) ^ zero;
            buf[i / 8] = 0;
        }
        for (uint32_t j = 0; j < 32; j++)
        {
            crcSyn[K_BITS + j] = 1u << (31 - j);
        }
    }
};

static Decoders& Dec()
{
    static Decoders d;
    return d;
}

struct MethodSpec
{
    std::string name;   // M1 M2 M3 SW SR HARQ
    std::string kind;   // fec | crc | harq
    uint32_t frameBits; // coded frame length
    uint32_t symBits;
    uint32_t cwSymbols;
    uint32_t t;
};

static MethodSpec GetMethod(const std::string& m)
{
    if (m == "M1")
        return {"M1", "fec", 3122, 1, 7, 1};
    if (m == "M2")
        return {"M2", "fec", 2205, 1, 63, 2};
    if (m == "M3")
        return {"M3", "fec", 2040, 8, 255, 16};
    if (m == "SW" || m == "SR")
        return {m, "crc", 1816, 1, 1816, 0};
    if (m == "HARQ")
        return {"HARQ", "harq", 2040, 8, 255, 14};
    if (m == "ACK")
        return {"ACK", "ack", 56, 1, 56, 0};
    NS_FATAL_ERROR("unknown method " << m);
    return {};
}

/* Outcome of one frame from its sorted error positions (bits of the coded frame).
 * 0 = correct, 1 = detected failure / wrong (FEC: payload wrong; CRC/HARQ: resend),
 * 2 = accepted although wrong (CRC undetected error).                          */
static int Decide(const MethodSpec& m, const std::vector<uint32_t>& pos)
{
    if (pos.empty())
        return 0;
    Decoders& D = Dec();
    if (m.kind == "ack")
        return 1;
    if (m.kind == "crc")
    {
        uint32_t s = 0;
        for (uint32_t p : pos)
            s ^= D.crcSyn[p];
        return s == 0 ? 2 : 1;
    }
    const uint32_t cwBits = m.cwSymbols * m.symBits;
    if (m.symBits == 8)
    {
        // Reed-Solomon: > t byte errors in the codeword = decoder failure
        uint32_t nsym = 0;
        int last = -1;
        bool msgHit = false;
        for (uint32_t p : pos)
        {
            int s = p / 8;
            if (s != last)
            {
                nsym++;
                last = s;
            }
            if (p < (m.kind == "harq" ? 227u : 223u) * 8)
                msgHit = true;
        }
        if (nsym <= m.t)
            return 0;
        (void)msgHit;
        return 1; // decoder reports failure: the frame is lost (as in fec_sim.py)
    }
    // binary codes: decode each codeword's error pattern
    const uint32_t k = m.name == "M1" ? 4 : 51;
    size_t i = 0;
    while (i < pos.size())
    {
        uint32_t cw = pos[i] / cwBits;
        uint64_t e = 0;
        uint32_t cnt = 0;
        while (i < pos.size() && pos[i] / cwBits == cw)
        {
            uint32_t b = pos[i] % cwBits;
            e |= uint64_t(1) << (m.cwSymbols - 1 - b);
            cnt++;
            i++;
        }
        if (cnt <= m.t)
            continue;
        uint64_t res;
        if (m.name == "M1")
        {
            res = D.ham[e];
        }
        else
        {
            uint32_t s = 0;
            for (uint32_t b = 0; b < 63; b++)
                if ((e >> (62 - b)) & 1)
                    s ^= BCH_COLS[b];
            int64_t c = D.bchCorr[s];
            if (c < 0)
                return 1; // decoder reports failure: the frame is lost (as in fec_sim.py)
            res = e ^ uint64_t(c);
        }
        for (uint32_t b = 0; b < k; b++)
        {
            if ((res >> (m.cwSymbols - 1 - b)) & 1)
            {
                if (cw * k + b < K_BITS)
                    return 1;
            }
        }
    }
    return 0;
}

// ------------------------------------------------------------------ channel + error model
class FecChannelErrorModel : public ErrorModel
{
  public:
    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("ns3::FecChannelErrorModel")
                                .SetParent<ErrorModel>()
                                .SetGroupName("Network")
                                .AddConstructor<FecChannelErrorModel>();
        return tid;
    }

    void Setup(MethodSpec m, bool ge, double p, double burst, Ptr<UniformRandomVariable> u)
    {
        m_m = m;
        m_ge = ge;
        m_p = p;
        m_u = u;
        if (ge)
        {
            double piBad = p / 0.5;
            m_r = 1.0 / burst;
            m_q = m_r * piBad / (1.0 - piBad);
            m_bad = m_u->GetValue() < piBad;
            m_remain = Geom(m_bad ? m_r : m_q);
        }
        else
        {
            m_next = Geom(p) - 1;
        }
    }

    uint64_t bits = 0, errors = 0, badBits = 0, bursts = 0, frames = 0, wrongAccepted = 0;
    std::vector<uint64_t>* record = nullptr; // interleaved FEC: keep stream error positions, never drop
    uint64_t streamPos = 0;

    std::vector<uint32_t> FrameErrors(uint32_t n)
    {
        std::vector<uint32_t> pos;
        if (!m_ge)
        {
            while (m_next < n)
            {
                pos.push_back(uint32_t(m_next));
                m_next += Geom(m_p);
            }
            m_next -= n;
        }
        else
        {
            uint32_t at = 0;
            while (at < n)
            {
                uint64_t seg = std::min<uint64_t>(m_remain, n - at);
                if (m_bad)
                {
                    for (uint64_t i = 0; i < seg; i++)
                        if (m_u->GetValue() < 0.5)
                            pos.push_back(uint32_t(at + i));
                    badBits += seg;
                }
                at += seg;
                m_remain -= seg;
                if (m_remain == 0)
                {
                    m_bad = !m_bad;
                    if (m_bad)
                        bursts++;
                    m_remain = Geom(m_bad ? m_r : m_q);
                }
            }
        }
        bits += n;
        errors += pos.size();
        frames++;
        return pos;
    }

  private:
    uint64_t Geom(double p)
    {
        double u = m_u->GetValue();
        while (u <= 0.0)
            u = m_u->GetValue();
        return 1 + uint64_t(std::floor(std::log(u) / std::log1p(-p)));
    }

    bool DoCorrupt(Ptr<Packet> p) override
    {
        if (record)
        {
            for (uint32_t e : FrameErrors(m_m.frameBits))
                record->push_back(streamPos + e);
            streamPos += m_m.frameBits;
            return false;
        }
        int o = Decide(m_m, FrameErrors(m_m.frameBits));
        if (o == 2)
            wrongAccepted++;
        return o == 1;
    }

    void DoReset() override
    {
    }

    MethodSpec m_m;
    bool m_ge = false;
    double m_p = 0, m_q = 0, m_r = 0;
    bool m_bad = false;
    uint64_t m_remain = 0;
    uint64_t m_next = 0;
    Ptr<UniformRandomVariable> m_u;
};

NS_OBJECT_ENSURE_REGISTERED(FecChannelErrorModel);

// ------------------------------------------------------------------ one simulation run
struct Task
{
    std::string method, channel;
    double ber = 0;
    uint32_t burst = 0;
    double rttMs = 50;
    uint32_t window = 0; // 0 = unlimited; SW forces 1
    uint32_t ackLoss = 0; // 1 = ACKs cross the same lossy channel
    uint32_t seed = 0;
    uint32_t frames = 100000;
    uint32_t queue = 0; // 0 = sender paced at line rate; > 0 = unpaced sender, device queue of this many packets
    uint32_t depth = 1; // interleaver depth (FEC methods only)
};

struct Run
{
    Task t;
    MethodSpec m;
    Ptr<NetDevice> d0, d1;
    Address a0, a1;
    Time tWire, tAckWire, rtt, timeout;
    bool arq = false;
    uint32_t window = 0;
    uint32_t pktBytes = 0;
    // sender state
    uint32_t nextNew = 0, outstanding = 0;
    std::deque<uint32_t> retxQ;
    std::vector<uint8_t> attempts, state; // state 0 unsent, 1 outstanding, 2 done, 3 dropped
    std::vector<int64_t> firstSendNs, deliverNs;
    std::vector<EventId> timers;
    Time busyUntil;
    bool sendScheduled = false;
    uint64_t tx = 0;
    Time lastNewSent;
    // interleaved FEC
    uint32_t depth = 1, cpf = 1, nb = 0;
    Time txOffset;                      // transmitter waits for a full interleaver group
    std::vector<uint64_t> streamErr;    // channel errors, stream positions in arrival order
    size_t errIdx = 0;
    std::map<uint64_t, std::vector<uint32_t>> cwErr; // codeword -> error bits inside it
    uint64_t nextFrame = 0;
    bool unpaced = false;
    uint64_t queueDrops = 0;

    Ptr<Packet> Make(uint8_t type, uint32_t seq, uint32_t size)
    {
        std::vector<uint8_t> b(size, 0);
        b[0] = type;
        b[1] = seq >> 24;
        b[2] = seq >> 16;
        b[3] = seq >> 8;
        b[4] = seq;
        return Create<Packet>(b.data(), size);
    }

    static uint32_t Seq(Ptr<const Packet> p, uint8_t& type)
    {
        uint8_t b[5];
        p->CopyData(b, 5);
        type = b[0];
        return (uint32_t(b[1]) << 24) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 8) | b[4];
    }

    void Kick()
    {
        if (!sendScheduled)
            TrySend();
    }

    void TrySend()
    {
        sendScheduled = false;
        Time now = Simulator::Now();
        if (now < busyUntil)
        {
            Simulator::Schedule(busyUntil - now, &Run::TrySend, this);
            sendScheduled = true;
            return;
        }
        int64_t seq = -1;
        while (!retxQ.empty())
        {
            uint32_t s = retxQ.front();
            retxQ.pop_front();
            if (state[s] == 1)
            {
                seq = s;
                break;
            }
        }
        if (seq < 0 && nextNew < t.frames && (window == 0 || outstanding < window))
        {
            seq = nextNew++;
            outstanding++;
            state[seq] = 1;
            firstSendNs[seq] = (now - txOffset).GetNanoSeconds(); // frame generation time
            if (nextNew == t.frames)
                lastNewSent = now;
        }
        if (seq < 0)
            return;
        attempts[seq]++;
        tx++;
        if (!d0->Send(Make(0, uint32_t(seq), pktBytes), a1, 0x0800))
            queueDrops++;
        busyUntil = unpaced ? now : now + tWire;
        if (arq)
        {
            timers[seq] = Simulator::Schedule(tWire + timeout, &Run::Timeout, this, uint32_t(seq));
        }
        else
        {
            state[seq] = 2;
            outstanding--;
        }
        Simulator::Schedule(unpaced ? Time(0) : tWire, &Run::TrySend, this);
        sendScheduled = true;
    }

    void Timeout(uint32_t seq)
    {
        if (state[seq] != 1)
            return;
        if (attempts[seq] >= MAX_ATTEMPTS)
        {
            state[seq] = 3;
            outstanding--;
            Kick();
            return;
        }
        retxQ.push_back(seq);
        Kick();
    }

    void RxData(Ptr<NetDevice>, Ptr<const Packet> p, uint16_t, const Address&, const Address&,
                NetDevice::PacketType)
    {
        uint8_t type;
        uint32_t seq = Seq(p, type);
        if (type != 0)
            return;
        if (depth > 1)
        {
            Deinterleave(uint64_t(seq + 1) * m.frameBits);
            return;
        }
        if (deliverNs[seq] < 0)
            deliverNs[seq] = Simulator::Now().GetNanoSeconds();
        if (arq)
            d1->Send(Make(1, seq, 5), a0, 0x0800);
        return;
    }

    // Interleaved FEC: map the stream errors received so far back to codewords and decode
    // every frame whose codewords' interleaver groups have fully arrived.
    void Deinterleave(uint64_t receivedBits)
    {
        const uint32_t unit = m.symBits, n = m.cwSymbols;
        while (errIdx < streamErr.size() && streamErr[errIdx] < receivedBits)
        {
            uint64_t s = streamErr[errIdx++];
            uint64_t sym = s / unit, u = s % unit;
            uint64_t g = sym / (uint64_t(depth) * n), w = sym % (uint64_t(depth) * n);
            uint64_t j = w / depth, i = w % depth;
            cwErr[g * depth + i].push_back(uint32_t(j * unit + u));
        }
        const uint64_t groupBits = uint64_t(depth) * nb;
        uint64_t cwDone = receivedBits / groupBits * depth;
        while (nextFrame < t.frames && (nextFrame + 1) * cpf <= cwDone)
        {
            // the frame is decodable once the group holding its last codeword is in: that bit
            // arrived before the end of this packet by (bits after it) / link rate
            uint64_t lastGroupEnd = ((nextFrame + 1) * cpf + depth - 1) / depth * groupBits;
            int64_t readyNs = Simulator::Now().GetNanoSeconds() -
                              int64_t((receivedBits - lastGroupEnd) * tWire.GetNanoSeconds() / m.frameBits);
            std::vector<uint32_t> pos;
            for (uint64_t c = nextFrame * cpf; c < (nextFrame + 1) * cpf; c++)
            {
                auto it = cwErr.find(c);
                if (it == cwErr.end())
                    continue;
                for (uint32_t b : it->second)
                    pos.push_back(uint32_t((c - nextFrame * cpf) * nb + b));
                cwErr.erase(it);
            }
            std::sort(pos.begin(), pos.end());
            if (Decide(m, pos) == 0)
                deliverNs[nextFrame] = readyNs;
            nextFrame++;
        }
    }

    void RxAck(Ptr<NetDevice>, Ptr<const Packet> p, uint16_t, const Address&, const Address&,
               NetDevice::PacketType)
    {
        uint8_t type;
        uint32_t seq = Seq(p, type);
        if (type != 1 || state[seq] != 1)
            return;
        timers[seq].Cancel();
        state[seq] = 2;
        outstanding--;
        Kick();
        return;
    }
};

static std::string RunOne(const Task& t)
{
    auto w0 = std::chrono::steady_clock::now();
    Run r;
    r.t = t;
    r.m = GetMethod(t.method);
    r.arq = r.m.kind != "fec";
    r.window = t.method == "SW" ? 1 : (t.method == "HARQ" || t.method == "SR" ? t.window : 0);
    uint32_t wireBytes = (r.m.frameBits + 7) / 8;
    r.pktBytes = wireBytes - 2; // + 2-byte PPP header on the wire
    const double R = 10e6;
    r.tWire = Seconds(wireBytes * 8 / R);
    r.tAckWire = Seconds((5 + 2) * 8 / R);
    r.rtt = MilliSeconds(t.rttMs);
    r.unpaced = t.queue > 0;
    // unpaced sender: a frame can wait behind at most min(window, queue) others, so the timeout covers that
    {
        uint32_t w = t.method == "SW" ? 1 : (t.window ? t.window : t.queue);
        r.timeout = r.rtt + r.tAckWire + MicroSeconds(1) +
                    (r.unpaced ? r.tWire * double(std::min(w, t.queue)) : Time(0));
    }
    r.depth = r.m.kind == "fec" ? std::max<uint32_t>(1, t.depth) : 1;
    r.nb = r.m.cwSymbols * r.m.symBits;
    r.cpf = r.m.frameBits / r.nb;
    if (r.depth > 1)
    {
        // whole interleaver groups only; the transmitter starts one group late (it needs the group)
        uint32_t mult = r.depth / std::gcd(r.cpf, r.depth);
        r.t.frames = (t.frames + mult - 1) / mult * mult;
        r.txOffset = Seconds(double(r.depth) * r.nb / R);
    }

    // paired streams: same channel stream for every method at a (channel, BER, burst, seed) point
    uint64_t runId = (uint64_t(t.seed) * 1000003ull) ^ (uint64_t(std::llround(t.ber * 1e12)) * 31ull) ^
                     (uint64_t(t.burst) << 40) ^ (t.channel == "C2" ? (1ull << 52) : 0ull);
    RngSeedManager::SetSeed(12345);
    RngSeedManager::SetRun(runId % 4000000000ull + 1);

    NodeContainer nodes;
    nodes.Create(2);
    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue("10Mbps"));
    p2p.SetChannelAttribute("Delay", TimeValue(r.rtt / 2));
    p2p.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize",
                 StringValue(std::to_string(t.queue > 0 ? t.queue : 100000) + "p"));
    NetDeviceContainer devs = p2p.Install(nodes);
    r.d0 = devs.Get(0);
    r.d1 = devs.Get(1);
    r.a0 = r.d0->GetAddress();
    r.a1 = r.d1->GetAddress();

    Ptr<UniformRandomVariable> u = CreateObject<UniformRandomVariable>();
    u->SetStream(1);
    Ptr<FecChannelErrorModel> em = CreateObject<FecChannelErrorModel>();
    em->Setup(r.m, t.channel == "C2", t.ber, t.burst, u);
    if (r.depth > 1)
        em->record = &r.streamErr;
    DynamicCast<PointToPointNetDevice>(r.d1)->SetReceiveErrorModel(em);
    Ptr<FecChannelErrorModel> emAck;
    if (t.ackLoss)
    {
        Ptr<UniformRandomVariable> ua = CreateObject<UniformRandomVariable>();
        ua->SetStream(2);
        emAck = CreateObject<FecChannelErrorModel>();
        emAck->Setup(GetMethod("ACK"), t.channel == "C2", t.ber, t.burst, ua);
        DynamicCast<PointToPointNetDevice>(r.d0)->SetReceiveErrorModel(emAck);
    }
    nodes.Get(1)->RegisterProtocolHandler(MakeCallback(&Run::RxData, &r), 0x0800, r.d1);
    nodes.Get(0)->RegisterProtocolHandler(MakeCallback(&Run::RxAck, &r), 0x0800, r.d0);

    const uint32_t N = r.t.frames;
    r.attempts.assign(N, 0);
    r.state.assign(N, 0);
    r.firstSendNs.assign(N, -1);
    r.deliverNs.assign(N, -1);
    r.timers.resize(N);

    Simulator::Schedule(r.txOffset, &Run::TrySend, &r);
    r.sendScheduled = true;
    Simulator::Run();

    // ---- metrics
    uint64_t correct = 0;
    std::map<int64_t, uint64_t> hist; // delay (us) -> frames
    double sumDelay = 0;
    int64_t t2 = r.lastNewSent.GetNanoSeconds();
    int64_t t1 = std::max<int64_t>(int64_t(0.2 * t2), 0);
    if (r.arq)
        t1 = std::max<int64_t>(t1, std::min<int64_t>(int64_t(8.5 * r.rtt.GetNanoSeconds()), int64_t(0.5 * t2)));
    uint64_t winCorrect = 0;
    for (uint32_t s = 0; s < N; s++)
    {
        if (r.deliverNs[s] < 0)
            continue;
        correct++;
        int64_t d = r.deliverNs[s] - r.firstSendNs[s];
        sumDelay += d;
        hist[std::llround(d / 1000.0)]++;
        if (r.deliverNs[s] >= t1 && r.deliverNs[s] < t2)
            winCorrect++;
    }
    std::ostringstream h;
    bool first = true;
    for (auto& kv : hist)
    {
        h << (first ? "" : ";") << kv.first << ":" << kv.second;
        first = false;
    }
    double winS = (t2 - t1) * 1e-9;
    double measuredBurst = em->bursts ? double(em->badBits) / em->bursts : 0.0;
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
    std::ostringstream o;
    o << std::setprecision(10) << t.method << "," << t.channel << "," << t.ber << "," << t.burst << "," << t.rttMs
      << "," << r.window << "," << t.ackLoss << "," << t.seed << "," << N << "," << correct << ","
      << (N - correct) << "," << r.tx << "," << em->wrongAccepted << "," << winCorrect << "," << winS
      << "," << (correct ? sumDelay / correct * 1e-6 : 0) << "," << double(em->errors) / em->bits << ","
      << measuredBurst << "," << Simulator::Now().GetSeconds() << "," << wall << "," << t.queue << ","
      << r.depth << "," << r.queueDrops << "," << h.str();
    Simulator::Destroy();
    return o.str();
}

static const char* HEADER = "method,channel,ber,burst,rtt_ms,window,ack_loss,seed,frames,correct,lost,tx,"
                            "wrong_accepted,win_correct,win_s,delay_mean_ms,measured_ber,measured_burst,"
                            "sim_s,wall_s,queue,depth,queue_drops,delay_hist_us";

// ------------------------------------------------------------------ unit test (decoder vs Python)
static int UnitTest(const std::string& file)
{
    std::ifstream in(file);
    std::string line;
    std::getline(in, line); // header: method,expected,positions
    uint64_t n = 0, bad = 0;
    std::map<std::string, std::array<uint64_t, 4>> per;
    while (std::getline(in, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        std::stringstream ss(line);
        std::string m, e, ps;
        std::getline(ss, m, ',');
        std::getline(ss, e, ',');
        std::getline(ss, ps, ',');
        std::vector<uint32_t> pos;
        std::stringstream sp(ps);
        std::string x;
        while (std::getline(sp, x, ' '))
            if (!x.empty())
                pos.push_back(std::stoul(x));
        int got = Decide(GetMethod(m), pos);
        int exp = std::stoi(e);
        auto& c = per[m];
        c[0]++;
        c[1 + exp]++;
        if (got != exp)
        {
            bad++;
            if (bad <= 10)
                std::cout << "MISMATCH " << m << " expected " << exp << " got " << got << "\n";
        }
        n++;
    }
    for (auto& kv : per)
        std::cout << kv.first << ": " << kv.second[0] << " frames (" << kv.second[1] << " correct, "
                  << kv.second[2] << " failed, " << kv.second[3] << " accepted-wrong)\n";
    std::cout << "decoder unit test: " << (n - bad) << "/" << n << " frames identical to Python\n";
    return bad == 0 ? 0 : 1;
}

int main(int argc, char* argv[])
{
    std::string tasks, out, test;
    CommandLine cmd(__FILE__);
    cmd.AddValue("tasks", "CSV of runs: method,channel,ber,burst,rtt_ms,window,ack_loss,seed,frames[,queue,depth]",
                 tasks);
    cmd.AddValue("out", "output CSV (appended)", out);
    cmd.AddValue("test", "decoder test vectors from python (method,expected,positions)", test);
    cmd.Parse(argc, argv);
    if (!test.empty())
        return UnitTest(test);
    std::ifstream in(tasks);
    bool newFile = !std::ifstream(out).good();
    std::ofstream os(out, std::ios::app);
    if (newFile)
        os << HEADER << "\n";
    std::string line;
    while (std::getline(in, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty() || line[0] == '#' || line.rfind("method", 0) == 0)
            continue;
        std::stringstream ss(line);
        std::string f[11] = {"", "", "", "", "", "", "", "", "", "0", "1"};
        for (int i = 0; i < 11; i++)
        {
            std::string v;
            if (std::getline(ss, v, ',') && !v.empty())
                f[i] = v;
        }
        Task t;
        t.method = f[0];
        t.channel = f[1];
        t.ber = std::stod(f[2]);
        t.burst = std::stoul(f[3]);
        t.rttMs = std::stod(f[4]);
        t.window = std::stoul(f[5]);
        t.ackLoss = std::stoul(f[6]);
        t.seed = std::stoul(f[7]);
        t.frames = std::stoul(f[8]);
        t.queue = std::stoul(f[9]);
        t.depth = std::stoul(f[10]);
        os << RunOne(t) << "\n";
        os.flush();
    }
    return 0;
}
