// Independent check for Human query_dense_16_143 (the pattern is K16 with one vertex of label
// SINGLE and fifteen of label MULTI). Every non-induced embedding maps the pattern onto a 16-clique
// of the data graph with one SINGLE-labelled and fifteen MULTI-labelled vertices, and each such
// clique is the image of exactly 15! embeddings. This program counts those cliques with no code
// shared with IterOrbit: for every data vertex b of label SINGLE, it counts the K-cliques among
// b's MULTI-labelled neighbours (bitset recursion over a degeneracy order, each clique counted
// once). All sums are overflow-checked.
//
// Usage: clique_count <data.graph> <SINGLE label> <MULTI label> <K>
// Input: the t/v/e format ("t n m", "v id label degree", "e a b").
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using u64 = std::uint64_t;
using Bits = std::vector<u64>;

static int W;   // words per bitset

static u64 add_checked(u64 a, u64 b) {
    u64 r;
    if (__builtin_add_overflow(a, b, &r)) { std::fprintf(stderr, "OVERFLOW in clique count\n"); std::exit(3); }
    return r;
}

static int popcount(const u64* p) {
    int c = 0;
    for (int w = 0; w < W; ++w) c += __builtin_popcountll(p[w]);
    return c;
}

// Number of k-cliques inside candidate set P (as bitset), where fwd[i] are the neighbours of i
// that come after i in the order; each clique is counted once (from its first vertex).
static u64 count(const u64* P, int k, const std::vector<Bits>& fwd, std::vector<Bits>& scratch, int level) {
    if (k == 1) return static_cast<u64>(popcount(P));
    u64 total = 0;
    u64* Q = scratch[level].data();
    for (int w = 0; w < W; ++w) {
        u64 bits = P[w];
        while (bits) {
            const int i = w * 64 + __builtin_ctzll(bits);
            bits &= bits - 1;
            const u64* f = fwd[i].data();
            int c = 0;
            for (int x = 0; x < W; ++x) { Q[x] = P[x] & f[x]; c += __builtin_popcountll(Q[x]); }
            if (c < k - 1) continue;
            total = add_checked(total, count(Q, k - 1, fwd, scratch, level + 1));
        }
    }
    return total;
}

int main(int argc, char** argv) {
    if (argc != 5) { std::fprintf(stderr, "usage: %s data.graph SINGLE MULTI K\n", argv[0]); return 2; }
    const int SINGLE = std::atoi(argv[2]), MULTI = std::atoi(argv[3]), K = std::atoi(argv[4]);
    auto t0 = std::chrono::steady_clock::now();
    std::ifstream in(argv[1]);
    std::string line;
    int n = 0;
    std::vector<int> label;
    std::vector<std::vector<int>> adj;
    long long m_read = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        char t; ss >> t;
        if (t == 't') { long long m; ss >> n >> m; label.assign(n, -1); adj.assign(n, {}); }
        else if (t == 'v') { int id, l; ss >> id >> l; label[id] = l; }
        else if (t == 'e') { int a, b; ss >> a >> b; if (a != b) { adj[a].push_back(b); adj[b].push_back(a); ++m_read; } }
    }
    for (auto& a : adj) { std::sort(a.begin(), a.end()); a.erase(std::unique(a.begin(), a.end()), a.end()); }
    std::printf("data: %d vertices, %lld edge lines\n", n, m_read);

    u64 cliques = 0;
    long long singles = 0, max_s = 0;
    for (int b = 0; b < n; ++b) {
        if (label[b] != SINGLE) continue;
        ++singles;
        std::vector<int> S;
        for (int x : adj[b]) if (label[x] == MULTI) S.push_back(x);
        if (static_cast<int>(S.size()) < K) continue;
        const int s = static_cast<int>(S.size());
        max_s = std::max<long long>(max_s, s);
        // adjacency inside S
        std::vector<std::vector<int>> local(s);
        for (int i = 0; i < s; ++i)
            for (int j = i + 1; j < s; ++j)
                if (std::binary_search(adj[S[i]].begin(), adj[S[i]].end(), S[j])) { local[i].push_back(j); local[j].push_back(i); }
        // degeneracy order (repeatedly remove a minimum-degree vertex)
        std::vector<int> deg(s), pos(s, -1), order;
        for (int i = 0; i < s; ++i) deg[i] = static_cast<int>(local[i].size());
        std::vector<char> removed(s, 0);
        for (int r = 0; r < s; ++r) {
            int best = -1;
            for (int i = 0; i < s; ++i) if (!removed[i] && (best == -1 || deg[i] < deg[best])) best = i;
            removed[best] = 1; pos[best] = r; order.push_back(best);
            for (int j : local[best]) if (!removed[j]) --deg[j];
        }
        W = (s + 63) / 64;
        std::vector<Bits> fwd(s, Bits(W, 0));
        for (int i = 0; i < s; ++i)
            for (int j : local[i]) if (pos[j] > pos[i]) fwd[pos[i]][pos[j] >> 6] |= u64{1} << (pos[j] & 63);
        Bits all(W, 0);
        for (int i = 0; i < s; ++i) all[i >> 6] |= u64{1} << (i & 63);
        std::vector<Bits> scratch(K + 1, Bits(W, 0));
        cliques = add_checked(cliques, count(all.data(), K, fwd, scratch, 0));
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("vertices of label %d: %lld; largest neighbour set of label %d: %lld\n", SINGLE, singles, MULTI, max_s);
    std::printf("CLIQUES %llu\n", static_cast<unsigned long long>(cliques));
    std::printf("time_s %.3f\n", secs);
    return 0;
}
