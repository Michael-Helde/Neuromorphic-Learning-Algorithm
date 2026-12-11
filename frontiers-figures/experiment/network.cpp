// Event-driven implementation of the five-cycle March_Dimitrov EPL experiment.
// The caller supplies the archived NumPy connectivity draw in GC, MC, sister order.
#include <algorithm>
#include <array>
#include <vector>

namespace {
constexpr int period = 40, cycles = 5, steps = period * cycles, sisters = 4;
constexpr double drive[] = {0,1,1.06,1.12,1.18,1.25,1.34,1.43,1.54,1.67,1.82,2,2.3,2.5,2.86,3.34};
struct Edge { int gc, source; double weight; };
struct Granule {
    int ready = 0, inhibition = 0, release = 0, released_at = 0;
    double input = 0;
};
struct Mitral {
    double dendrite = 0;
    int dendrite_ready = 0, soma_ready = 0, dendrite_spike = 0, balance = 0;
    bool trigger = false;
};

class Network {
    int width, cohort, mature = 0, time = 0;
    std::vector<Mitral> mc;
    std::vector<Granule> gc;
    std::vector<Edge> edges;
    std::vector<std::vector<int>> incoming, outgoing;
    std::vector<int> last_delivery;
public:
    Network(int n, int patterns, const unsigned char *mask)
        : width(n), cohort(5*n), mc(n), gc(patterns*cohort),
          incoming(gc.size()), outgoing(n*sisters), last_delivery(n*sisters,-1) {
        for (int g = 0; g < int(gc.size()); ++g)
            for (int s = 0; s < n*sisters; ++s, ++mask)
                if (*mask) {
                    int id = int(edges.size());
                    incoming[g].push_back(id);
                    outgoing[s].push_back(id);
                    edges.push_back({g,s,0.2});
                }
    }
    void differentiate() {
        for (int g = mature; g < mature+cohort; ++g)
            for (int id : incoming[g])
                if (edges[id].weight <= 0.2) edges[id].weight = 0;
        mature += cohort;
        for (auto &group : outgoing)
            group.erase(std::remove_if(group.begin(), group.end(),
                [&](int id){ return edges[id].weight == 0; }),group.end());
    }
    void sniff(const int *pattern, bool learn, int *code) {
        const int active = std::min(int(gc.size()), mature+cohort);
        // Sniff reset clears pending deliveries and inhibition, but retains
        // refractoriness and the continuous simulation clock.
        std::array<std::vector<int>, steps+22> deliveries;
        std::vector<int> previous_gc, rebound(width);
        for (auto &m : mc) m.balance = 0;
        for (auto &g : gc) { g.release = 0; g.released_at = 0; }
        for (int tick = 0; tick < steps; ++tick) {
            ++time;
            const int phase = tick % period;
            std::fill(rebound.begin(), rebound.end(), 0);
            if (phase == 0)
                for (auto &m : mc) m.dendrite_spike = 0;
            if (phase == 20) {
                for (int g = 0; g < active; ++g) {
                    auto &cell = gc[g];
                    if (learn && cell.released_at) {
                        int dendrite = mc[(g%cohort)/5].dendrite_spike;
                        int delta = dendrite ? dendrite-cell.released_at : 40;
                        cell.inhibition = std::clamp(cell.inhibition+delta,0,40);
                    }
                    cell.released_at = 0;
                }
                for (auto &m : mc) { m.dendrite = 0; m.trigger = false; }
            }
            // Release old inhibition before adding spikes from the preceding step.
            for (int g = 0; g < active; ++g) {
                auto &cell = gc[g];
                if (cell.release == time) {
                    int col = (g%cohort)/5;
                    ++mc[col].balance;
                    rebound[col] += cell.inhibition > 2;
                    cell.released_at = time;
                    cell.release = 0;
                }
            }
            for (int g : previous_gc) {
                --mc[(g%cohort)/5].balance;
                gc[g].release = time + std::max(1,gc[g].inhibition);
            }
            previous_gc.clear();
            for (int col = 0; col < width; ++col) {
                auto &m = mc[col];
                if (time >= m.dendrite_ready && phase < 20) {
                    m.dendrite += drive[pattern[col]];
                    if (m.dendrite >= 20) {
                        m.dendrite = 0;
                        m.dendrite_ready = time+21;
                        m.dendrite_spike = time;
                        m.trigger = true;
                    }
                }
                int voltage = int(m.trigger) + (learn ? 0 : m.balance+rebound[col]);
                if (phase < 20 && time >= m.soma_ready && voltage > 0) {
                    m.soma_ready = time+21;
                    code[(tick/period)*width+col] = 20-phase;
                    for (int j = 0; j < sisters; ++j)
                        deliveries[tick+18+j].push_back(col*sisters+j);
                }
            }
            for (int source : deliveries[tick]) {
                last_delivery[source] = time;
                for (int id : outgoing[source]) {
                    auto &e = edges[id];
                    if (e.gc < active && (!learn || e.gc >= mature))
                        gc[e.gc].input += e.weight;
                }
            }
            for (int g = learn ? mature : 0; g < active; ++g) {
                auto &cell = gc[g];
                if (time >= cell.ready && cell.input >= 0.2*4+0.1) {
                    previous_gc.push_back(g);
                    cell.ready = time+21;
                    if (learn) for (int id : incoming[g]) {
                        auto &e = edges[id];
                        double delta = last_delivery[e.source] == time ? 0.001 : -0.001;
                        e.weight = std::clamp(e.weight+delta,0.,0.25);
                    }
                }
                cell.input = 0;
            }
        }
    }
};
}

extern "C" void simulate_epl(int width, int classes, int tests, int deferred,
    const unsigned char *mask, const int *train, const int *test, int *codes) {
    Network network(width,classes,mask);
    auto present = [&](const int *pattern, bool learn) {
        network.sniff(pattern,learn,codes);
        codes += cycles*width;
    };
    for (int c = 0; c < classes; ++c) {
        present(train+c*width,true);
        network.differentiate();
        if (!deferred) present(train+c*width,false);
    }
    if (deferred)
        for (int c = 0; c < classes; ++c) present(train+c*width,false);
    for (int i = 0; i < tests; ++i) present(test+i*width,false);
}
