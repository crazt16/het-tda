// fph.cpp -- persistent homology of flag filtrations, specialised for the graphs HET leaves.
//
// v55: the paths every input takes rather than one kind of input.  (1) Dimension 1's birth map was sized for half
// the edges since v53; an input with all its edges (H0/H1 without trimming: R^10 6000, 1.5e7 edges, 4e5 births) got
// a 268 MB table that was zeroed and then read at random: those inputs were 1.09-1.16x v49's time.  It starts at 8
// slots per vertex now (and grows).  (2) Dimension 0 checks the input's order and finds its value range in one pass on
// threads (two passes on one thread before).  H1 without trimming, engine alone: 0.78-0.85x v54, 0.90-0.95x v49.
//
// v54: forward_top's chains on dense inputs and in dimension 3 and up.  On random distances the steps spent half of
// forward_top walking the chains of active d-simplices per face (4-5 entries per face lookup, each a cache miss in
// the linked pool: 150 points, H3: 7.5 M entries for 1.7 M lookups) and a sixth looking faces up in the face map
// (d >= 3).  Now (1) where chains are long (dense rows, or d >= 3) each face keeps its entries as one contiguous run
// in a pool (offset, length, capacity; a dropped entry takes the run's last one, the pool packed again when it holds
// more than twice the entries), and the steps prefetch the runs of the births ahead; (2) for d >= 3 the face slots
// of every birth are found by the thread that enumerates (enum_group, with the face map; 64-bit keys when the d
// vertices fit), so the steps read them from the chunk.  The candidates are sorted as before: the same bars and
// decisions.  Engine alone (2 threads, alternating): random distances 150 H3 0.79, 125 H3 0.74, 300 H2 0.94; point
// clouds unchanged (dimension 2, sparse rows: the linked pool).  FPH_CCHAIN=0|1, FPH_CCHAIN_MIN: tests.
//
// v53: dimension 1 (forward_d1) on two threads.  As in v52's forward_top, a group's part that reads Low alone runs on
// a second thread over its own copy of Low (run_pipe1: the tree flags, the slots of the edge's own words, t1 = max
// L(e) and its word's slots, the tie groups' triangles sorted, and while that thread is 4096 edges or more ahead the
// words of L(e) with their slots and D = L(e) minus Low(t1)); this thread applies the same Low updates and runs the
// steps in the same order (the same decisions and counters as process_range).  The steps read and write ActB through
// carried slots (a birth keeps its edge's two slots; the scans pass the slots of L(e)'s words to take), so the
// packed rows are not searched again; the 2-step check reads only the rows of t and tz when the list is given; the
// steps prefetch the next edges' words, counters and birth-map slots.  Also: the row cursors of long rows gallop
// (steps 1, 2, 4, ... then bisection) instead of bisecting the rest of the row at every lookup, and the birth map is
// sized for half the edges at once.  Engine alone, 2 threads (12 rounds on a VM noisier than usual): Gaussian R^10
// 2x10^4 0.83, cube R^3 10^5 0.85, cube R^4 0.85, mixture 0.94, torus 1.05 (dimension 1 is 0.1 s there); dimension 1
// alone R^10 0.55-0.58, cube R^3 0.69-0.78, cube R^4 0.70-0.83; one thread 0.94-1.03.
//
// v52: forward_top's births on a second thread.  The births of a value group come from Low, the rows, the weights
// and the clearing set alone, never from the annotations, so a second thread enumerates the groups ahead (enum_group:
// the births sorted, the L'(e) of the edges with births, in chunks of whole groups, four chunks) while this thread
// runs the steps in the same order (consume_group): the same decisions and bars for any thread count.  When the
// producer is 3072 births or more ahead it also finds each birth's valid cofacet vertices V (step 2's scan and step
// 1's checks) and, in dimension 2, its faces' slots (consume_group_v merges V with the candidates).  The pipeline
// starts once births are frequent (2048 of them and one per 16 edges at least); before that the groups run here one
// at a time (torus 10^5: 762 births for 297k edges).  The scattered rows of the edge (sc_set) are per thread (Sc) and
// wt() is pure; valid_rest reads each pair once (vrest).  A group without births stores no L'(e) (v51 computed it for
// every group of ties).  Engine alone, 2 threads: Gaussian R^10 2x10^4 4.0 -> 2.5 s (0.62), cube R^4 0.74, cube R^3
// 0.76, O(3) 1024 H2 0.77, mixture 0.84; random distances 0.88-0.96 (the steps are the time); torus as v51 (no
// pipeline); one thread 0.88-1.01.  FPH_PIPE=0|1 (off / from the first group),
// FPH_PIPE_BIRTHS (births per chunk), FPH_VMODE=0|1 (V never / always): tests.
//
// v51: forward_top where the enumeration is the time (a Gaussian cloud in R^10: 2.87 M triangles at 2 us each; stage
// counters: enumerating the births 26%, their setup 13%, step 1's candidates 27%, step 1 16%, step 2 16%).  (1) The
// two rows of the edge e whose births are processed are scattered by neighbour (sc_set: values and, for d = 2, the
// undirected edge ids): wt() of a pair with an end of e is an array read, and a face's slot (an edge with an end of
// e) is read instead of searched in the packed row (eid_p; ids from one pass over the CSR rows).  (2) A group of one
// edge takes L'(e) from L(e) (the same set) instead of a second pass over the rows.  (3) A birth's record is made
// only when it is needed: at its first cofacet in step 1, or when step 2 finds none; with no cofacet in step 1 and
// one in step 2 it would be born and die at once with an empty rule, so it gets none (R^10: 0.86 M of 2.41 M births
// keep a record; the bars are the same).  Engine alone: R^10 2x10^4 6.3 -> 4.9 s
// (0.76-0.81), cube R^3 10^5 0.89-0.97; random distances unchanged.
//
// v50: dense annotations (Lz).  On random distances the forward annotation's substitutions ran long: 300 points, H2:
// 872.7 M list entries read by 757k combines (1150 each), 5.4 s.  When a combine reads more entries than half a
// bitset would have words, the annotations become bitsets over the alive classes: an epoch gives every alive class a
// slot in id order (the youngest class is the highest bit) and the next births the following slots (as many as there
// are alive classes, at least 2048); a substitution is one xor of W words, results of at most two classes stay lists
// (the fast path reads them), cleanliness is checked against the classes that died since the last check (a death
// log) when those are fewer than W / 4.  When the slots run out the bitsets are turned back into lists and the alive
// classes renumbered.  The annotations are the same sets as in list mode, so the bars are the same (test_dense.py;
// FPH_DENSE=0 never, 1 from the first birth, FPH_DENSE_MIN the births per epoch).  Engine alone: random distances 300
// H2 5.5 -> 1.5 s, 150 H3 2.76 -> 2.1-2.2 s, 175 H2 1.6x, 450 H1 1.9x; point clouds unchanged (the mode does not start,
// its arrays are not made).  Tried: keeping large bitsets across epochs (renumbered) was slower than the lists.
// forward_top's chains read a bit per birth (annotation empty for good) instead of len[].
//
// v33: packed rows (as het.cpp's rows in v32, with sorted word lists instead of chunk masks).  A window [wlo, whi)
// grows with the bandwidth of the graph: on a 3-d point cloud as n^(2/3) / 64 words per row whatever the labels
// (422 at 10^6 points after the relabelling, 3.4 GB per bitset matrix), while a row of HET's trimmed graph holds
// neighbours in about 5 words.  Packed, row x stores only those words: their numbers pwid[ppb[x] ..] in increasing
// order with a sentinel, and every payload (adjacency, the workers' graph rows, Low, forward_d1's Low/ActB, the
// edge ids) keeps one value per stored word.  Common neighbours are found by merging the shortest row's word list
// with cursors in the others, and every temporary (candidate sets, zero sets, L(e)) is a list of nonzero words, so
// the work per simplex follows the stored words instead of the windows.  The layout is chosen per input: packed from
// 20000 vertices on when the windows have 8 words or more on average and packing at least halves them, or whenever
// the window rows would pass a quarter of the memory; windows (or full rows) otherwise.  The simplices, their order
// and every decision are those of the window layout.  Memory besides the rows: the clearing sets are key sets
// (16-byte slots, the one for dimension 2 sized once), forward_top's active lists are chains in one pool, the
// value-group index is built only for cohomology, and the edge records are dropped after dimension 1.  Cube R^3,
// H0-H2 on HET's kept edges, engine alone: 300000 points 8.6 s / 1.92 GB -> 4.6 s / 0.50 GB; 10^6 points (killed
// before) 20 s / 1.63 GB.  Tests: FPH_ROWS=packed / windows forces a layout, with FPH_WINDOW_CHECK=1 the sentinel
// slots of the payloads hold ones; FPH_PK_LISTS=1 builds the index from sorted neighbour lists instead of presence
// bits, FPH_PK_BIN=0 searches every row by bisection; FPH_PROF prints the memory after every dimension.
//
// v30: windowed rows.  The n-row bitset matrices (adjacency A, the workers' graph rows, Low, the edge ids, and
// forward_d1's interleaved Low/ActB rows) keep for row x only the words [wlo[x], whi[x]) where x has neighbours,
// and every loop over rows is clamped to the windows of the rows it reads; every temporary carries the word range
// where it can be nonzero.  A large sparse input (n >= 4096, under 1/8 of the pairs) is first relabelled in reverse
// Cuthill-McKee order (as in het.cpp) so that the windows are short; H_0 / H_1 (fused path) keeps the depth-first
// order of the spanning tree unless its windows would pass 2^26 words, then reverse Cuthill-McKee as well.  Rows
// whose windows would cover 3/4 of them (and GW <= 4) keep the full layout with the constant-width loops of v29.
// The bars do not depend on the labels.  Torus 100000 points (H0-H2, trimmed edges): engine 6.3 s / 3.7 GB ->
// 0.5 s / 0.15 GB.  Tests: FPH_WINDOWS=1 windows at every size, FPH_WINDOW_CHECK=1 full rows with the words outside
// the windows set to ones (a read outside a window changes the result), FPH_RCM=1/0 forces the relabelling.
// Two algorithms per dimension d, same simplexwise order F, so their pairs (and the deaths handed to
// dimension d + 1 as its clearing set) coincide and they can be mixed freely:
//
// (1) cohomology (Ripser-style, for higher dimensions and geometric data)
//   * bitset neighbourhoods: the cofacets of a simplex are the common neighbours of its vertices
//   * simplices are packed vertex lists in 128 bits (no binomial-index overflow at high degrees)
//   * zero-persistence apparent pairs are recognised locally (no hash map, no stored column):
//     each dimension is one parallel streaming pass over its simplices, by latest edge
//   * the columns that are not apparent are reduced per value group of edges, by the worker that
//     streamed the group (a zero pivot is owned within its group); only the columns whose pivot
//     leaves the group's value -- bars of positive length -- are finished sequentially
//     (cohomology, clearing; see reduce_groups).
// (2) forward annotation (homology order, for low dimensions with much homology: random distances,
//     noisy data, dense H1).  The births of H_d (positive d-simplices) carry homology coordinates in the
//     basis of the alive classes; each (d+1)-simplex reduces the sum of its faces' coordinates and kills
//     the youngest class in it (elder rule).  Lazy: a dying class y stores only its substitution rule
//     y -> r \ {y}; coordinates are rewritten when read (path compression).  Only (d+1)-simplices with
//     an active face are visited (RedZeD-style active enumeration, Kapulkin-Kershaw 2026).
// (3) dimension 1 (forward_d1): link certificates.  The triangles {a, b, t} of an edge e = (a, b) reduce
//     vectors that are constant on the components of the graph that the earlier edges induce on
//     L(e) = Low(a) & Low(b); only the first triangle and the triangles not certified to lie in its
//     component (by one or two steps) are taken, which gives exactly the deaths (and the clearing set) of
//     order F.  A new class killed at once by its first triangle gets no record.  H_0 by union-find in the
//     same pass, and (H_1 only) the vertices relabelled along the minimum spanning forest, so that the
//     bitset rows that an edge reads are local.
//     v26, H_1 as the top dimension: the edges are scattered into value buckets (no full sort; from an
//     edge list or straight from a condensed distance matrix, fph_run_condensed).  A bucket is sorted
//     only if it must be run in order: a bucket whose every edge already has a common neighbour at the
//     bucket's start, while no class is alive (or no edge of it touches an active edge), changes nothing
//     and its edges are only added to the bitsets.  After the last H_1 death that is every bucket.  And
//     the first triangle of an edge may be any {a, b, t0} with inactive faces (the order of the triangles
//     of one value is free in the top dimension), which keeps e inactive.
// Policy (mode 0): forward annotation for H1 and for a top H2; cohomology otherwise, switching to forward
// annotation (and staying there for the low dimensions) when its reduction exceeds a fill-in budget.
// Edge values below 0 count as 0 (vertices have value 0 and a simplex the largest value of its faces).
//
// Filtration order F on d-simplices: value ascending, then key descending (key = vertices in
// decreasing order packed from the most significant bits = colex order; adding a larger vertex
// gives a larger key).  The pivot of a coboundary is its earliest entry in F; columns are reduced
// in reverse F order.  A pair (s, t), t = s u {y}, is a zero apparent pair if val(t) = val(s),
// t is the earliest cofacet of s and s is the latest facet of t; such pairs are persistence pairs
// (Bauer, Ripser 2021) and form a matching, so they can be skipped and resolved on demand.
// Within one value the top dimension may visit its (d+1)-simplices in any order (nothing is handed on).
//
// C ABI:
//   void* fph_run(n, M, u, v, w, maxdim, threads)      -> handle (NULL on unsupported input)
//   void* fph_run3(..., budget, mode)   mode 0 auto, 1 cohomology only, 2 forward annotation only
//   void* fph_run2(..., budget)          = fph_run3(..., budget, 0)
//   int fph_switched(handle): dimensions switched to forward annotation; unsigned fph_methods(handle)
//   long long fph_count(handle); void fph_fetch(handle, dims, births, deaths); void fph_free(handle)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <exception>
#include <queue>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#include "het_compat.h"
#include <immintrin.h>

using std::vector;
typedef uint64_t word;
typedef unsigned __int128 u128;
static const double INF = std::numeric_limits<double>::infinity();

namespace {

// v33 (FPH_PROF): resident and peak memory of the process
static void fph_mem_print(const char* where) {
  double now_mb = 0, peak_mb = 0;
  if (FILE* f = std::fopen("/proc/self/status", "r")) {
    char line[256];
    while (std::fgets(line, sizeof line, f)) {
      long kb = 0;
      if (std::sscanf(line, "VmRSS: %ld", &kb) == 1) now_mb = kb / 1024.0;
      if (std::sscanf(line, "VmHWM: %ld", &kb) == 1) peak_mb = kb / 1024.0;
    }
    std::fclose(f);
  }
  fprintf(stderr, "fph memory %-18s now %8.0f MB, peak %8.0f MB\n", where, now_mb, peak_mb);
}

// large arrays that are written once from scratch: ask for transparent huge pages before the first touch
// (far fewer page faults; a no-op where the kernel does not offer them)
static void advise_huge(void* p, size_t bytes) {
#ifdef MADV_HUGEPAGE
  const uintptr_t a = ((uintptr_t)p + ((uintptr_t)1 << 21) - 1) & ~(((uintptr_t)1 << 21) - 1);
  const uintptr_t e = ((uintptr_t)p + bytes) & ~(((uintptr_t)1 << 21) - 1);
  if (e > a && !std::getenv("FPH_NOHUGE")) madvise((void*)a, e - a, MADV_HUGEPAGE);
#else
  (void)p; (void)bytes;
#endif
}

struct HashMap {  // u128 key -> int value, open addressing; one slot = key, value, flag (one cache line access)
  struct alignas(32) Slot { u128 key; int val; int used; };
  vector<Slot> t;
  size_t cnt = 0, mask = 0;
  void init(size_t cap) {
    size_t c = 16;
    while (c < 2 * cap) c <<= 1;
    t.assign(c, Slot{0, 0, 0});
    cnt = 0; mask = c - 1;
  }
  static inline size_t hsh(u128 k) {
    uint64_t a = (uint64_t)k, b = (uint64_t)(k >> 64);
    uint64_t h = a * 0x9E3779B97F4A7C15ULL ^ (b + 0x632BE59BD9B4E019ULL + (a << 6) + (a >> 2));
    h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ULL; h ^= h >> 32;
    return (size_t)h;
  }
  void grow() {
    vector<Slot> o;
    o.swap(t);
    const size_t c = (mask + 1) * 2;
    t.assign(c, Slot{0, 0, 0});
    mask = c - 1;
    cnt = 0;
    for (const Slot& s : o) if (s.used) put(s.key, s.val);
  }
  void put(u128 k, int v) {
    if (2 * (cnt + 1) > mask + 1) grow();
    size_t i = hsh(k) & mask;
    while (t[i].used) { if (t[i].key == k) { t[i].val = v; return; } i = (i + 1) & mask; }
    t[i].used = 1; t[i].key = k; t[i].val = v; ++cnt;
  }
  inline int get(u128 k) const {  // -1 if absent
    if (!cnt) return -1;
    size_t i = hsh(k) & mask;
    while (t[i].used) { if (t[i].key == k) return t[i].val; i = (i + 1) & mask; }
    return -1;
  }
};

// v33: a set of nonzero u128 keys (open addressing, 16 bytes per slot, load <= 1/2): the clearing set of a dimension
// (every death of the one below; cube R^3, 10^6 points: 5.8 million H_1 deaths, 268 MB instead of 537 MB as a map,
// and half the copy while it grows)
struct KeySet {
  vector<u128> t;
  size_t cnt = 0, mask = 0;
  void init(size_t cap) {
    size_t c = 16;
    while (c < 2 * cap) c <<= 1;
    t.assign(c, 0);
    cnt = 0;
    mask = c - 1;
  }
  void grow() {
    vector<u128> o;
    o.swap(t);
    const size_t c = (mask + 1) * 2;
    t.assign(c, 0);
    mask = c - 1;
    for (const u128 k : o)
      if (k) {
        size_t i = HashMap::hsh(k) & mask;
        while (t[i]) i = (i + 1) & mask;
        t[i] = k;
      }
  }
  void put(u128 k) {
    if (t.empty()) init(16);
    if (2 * (cnt + 1) > mask + 1) grow();
    size_t i = HashMap::hsh(k) & mask;
    while (t[i]) {
      if (t[i] == k) return;
      i = (i + 1) & mask;
    }
    t[i] = k;
    ++cnt;
  }
  inline bool has(u128 k) const {
    if (!cnt) return false;
    size_t i = HashMap::hsh(k) & mask;
    while (t[i]) {
      if (t[i] == k) return true;
      i = (i + 1) & mask;
    }
    return false;
  }
};

// Pivots of one dimension, handed to the next as its clearing set and used to find the owners of
// pivots: a hash map (forward annotation, the plain cohomology path, pivots of positive persistence)
// and, from the cohomology by value groups, per value group of edges an open-addressing table of the
// zero pivots owned in that group (key 0 = empty slot: a simplex of >= 2 vertices has a nonzero key).
// info < 64: the owner is the pivot without its vertex number info (an unreduced column, or the facet
// of a zero apparent pair); info >= 64: the owner is a reduced column, the sum of the coboundaries of
// the simplices listed at vs[info - 64] (length first) of the pool, all of the group's value.
// The tables are probed through 32-bit fingerprints (0 = empty slot), the keys read only on a match.
struct ClearSet {
  KeySet hm;
  struct G { int w = -1; uint32_t cap = 0; size_t off = 0; };
  struct Pool { vector<uint32_t> fp; vector<u128> key; vector<uint32_t> info; vector<u128> vs; };
  vector<G> grp;
  vector<Pool> pool;
  void clear() { hm.init(16); grp.clear(); grp.shrink_to_fit(); pool.clear(); pool.shrink_to_fit(); }
  static inline uint32_t fprint(size_t h) { return (uint32_t)(h >> 32) | 1u; }
  inline long long slot(int g, u128 k) const {  // slot index in the pool, or -1
    const G& x = grp[g];
    if (!x.cap) return -1;
    const Pool& p = pool[x.w];
    const size_t mask = x.cap - 1;
    const uint32_t* fs = &p.fp[x.off];
    const size_t h = HashMap::hsh(k);
    const uint32_t f = fprint(h);
    size_t i = h & mask;
    while (true) {
      const uint32_t t = fs[i];
      if (t == f && p.key[x.off + i] == k) return (long long)(x.off + i);
      if (!t) return -1;
      i = (i + 1) & mask;
    }
  }
  inline long long find(int g, u128 k) const {  // info (owner), or -1; needs the info arrays
    const long long s = slot(g, k);
    return s < 0 ? -1 : (long long)pool[grp[g].w].info[(size_t)s];
  }
  inline bool has(u128 k, int g) const {  // g: value group of the simplex (-1: unknown, no tables)
    if (hm.has(k)) return true;
    return g >= 0 && g < (int)grp.size() && slot(g, k) >= 0;
  }
};

struct EdgeMap {  // edge key (a << 32 | b, a > b) -> int, open addressing in one array; key 0 = empty
  struct S { uint64_t k; int v; int pad; };
  vector<S> t;
  size_t cnt = 0, mask = 0;
  void init(size_t cap) {
    size_t c = 16;
    while (c < 2 * cap) c <<= 1;
    t.assign(c, S{0, 0, 0});
    cnt = 0;
    mask = c - 1;
  }
  static inline size_t hsh(uint64_t k) {
    k ^= k >> 31; k *= 0x9E3779B97F4A7C15ULL; k ^= k >> 29; k *= 0xBF58476D1CE4E5B9ULL; k ^= k >> 32;
    return (size_t)k;
  }
  void grow() {
    vector<S> o;
    o.swap(t);
    const size_t c = (mask + 1) * 2;
    t.assign(c, S{0, 0, 0});
    mask = c - 1;
    cnt = 0;
    for (const S& s : o) if (s.k) put(s.k, s.v);
  }
  void put(uint64_t k, int v) {
    if (2 * (cnt + 1) > mask + 1) grow();
    size_t i = hsh(k) & mask;
    while (t[i].k) { if (t[i].k == k) { t[i].v = v; return; } i = (i + 1) & mask; }
    t[i] = S{k, v, 0};
    ++cnt;
  }
  inline int get(uint64_t k) const {  // -1 if absent
    size_t i = hsh(k) & mask;
    while (t[i].k) { if (t[i].k == k) return t[i].v; i = (i + 1) & mask; }
    return -1;
  }
};
static inline uint64_t ekey(int x, int y) {  // undirected edge key
  return x > y ? ((uint64_t)x << 32) | (uint64_t)(unsigned)y : ((uint64_t)y << 32) | (uint64_t)(unsigned)x;
}

// vector storage without value-initialisation (large arrays that are written before they are read)
template <class T>
struct NoInitAlloc : std::allocator<T> {
  template <class U> struct rebind { using other = NoInitAlloc<U>; };
  NoInitAlloc() = default;
  template <class U> NoInitAlloc(const NoInitAlloc<U>&) noexcept {}
  template <class U> void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }
  template <class U, class... A> void construct(U* p, A&&... a) { ::new (static_cast<void*>(p)) U(std::forward<A>(a)...); }
};

struct Simp { double val; u128 key; };

// v33, packed rows: rows of more than this many words are searched by bisection (FPH_PK_BIN: tests)
static const int pk_bin = std::getenv("FPH_PK_BIN") ? std::atoi(std::getenv("FPH_PK_BIN")) : 32;
static inline bool earlier(const Simp& a, const Simp& b) {  // F order
  return a.val < b.val || (a.val == b.val && a.key > b.key);
}

struct Engine {
  int n = 0, GW = 0, bits = 0, S = 0, maxdim = 0, T = 1;
  vector<word> A;
  // v30: windowed rows.  Row x of every n-row bitset matrix (A, the workers' graph rows, Low, the edge ids,
  // forward_d1's Low/ActB rows) holds only the words [wlo[x], whi[x]) where x has neighbours, word q at
  // m[wb[x] + q]: memory sum_x (whi - wlo) instead of n * n / 64.  Every loop over rows is clamped to the
  // windows of the rows it reads (outside them a row is zero) and every temporary carries the range where it
  // can be nonzero, so the work per simplex no longer grows with n / 64.  FPH_WINDOW_CHECK=1 (tests): full
  // n * GW rows whose words outside the windows are all ones, so that a read outside a window changes the result.
  vector<int> wlo, whi;
  vector<long long> wb;
  size_t wwords = 0;
  const bool wcheck = std::getenv("FPH_WINDOW_CHECK") != nullptr;
  // full rows (the v29 layout: wb[x] = x GW, every window [0, GW)) when the windows would cover at least 3/4 of
  // them or GW <= 4: the loops keep their constant bounds (small complete complexes, dense graphs);
  // FPH_WINDOWS=1 (tests) keeps the windows anyway
  bool dense_rows = false;
  const char* rows_env = std::getenv("FPH_ROWS");  // v33: "packed" / "windows" forces a layout (tests)
  const bool force_packed = rows_env && !std::strcmp(rows_env, "packed");
  const bool force_windows = std::getenv("FPH_WINDOWS") != nullptr || (rows_env && !std::strcmp(rows_env, "windows"));
  // ---- v33: packed rows.  Row x stores only the words that hold its neighbours in the input graph: their indices
  // pwid[ppb[x]] < ... < pwid[ppb[x + 1] - 2], then a sentinel INT_MAX at slot ppb[x + 1] - 1.  A payload array (A, a
  // worker's graph rows, Low, forward_d1's Low/ActB with 2 words per slot, the edge ids) keeps word pwid[i] of its
  // row at slot i; every other word of the row is zero.  Temporaries (common neighbours, candidate sets) are lists
  // of nonzero (word, value) pairs in increasing word order.  An operation on rows then costs their stored words
  // instead of their windows: on a 3-d point cloud the windows grow as n^(2/3) / 64 words (436 per vertex at 10^6
  // points after the relabelling) while a row stores about 5, and the index does not depend on the labels.
  // FPH_WINDOW_CHECK: the sentinel slots of every payload hold all ones (a read past a row changes the result).
  bool pk = false;
  // rows are packed from pk_n vertices on when the windows have at least pk_avg words per row on average (FPH_PK_N,
  // FPH_PK_AVG: experiments)
  const double pk_avg = std::getenv("FPH_PK_AVG") ? std::atof(std::getenv("FPH_PK_AVG")) : 8.0;
  const int pk_n = std::getenv("FPH_PK_N") ? std::atoi(std::getenv("FPH_PK_N")) : 20000;
  vector<int> pwid;
  vector<long long> ppb;
  int pmax = 1;          // the most stored words of a row (the capacity of a list)
  size_t pslots = 0;     // slots of a payload array
  long long pk_stored = 0;
  inline long long plen(int x) const { return ppb[x + 1] - ppb[x] - 1; }
  // the first slot of row x whose word is >= k (the sentinel if none); long rows by binary search
  __attribute__((noinline)) long long pfirst_long(int x, int k) const {
    long long lo = ppb[x], hi = ppb[x + 1] - 1;
    while (lo < hi) {
      const long long mid = (lo + hi) >> 1;
      if (pwid[mid] < k) lo = mid + 1; else hi = mid;
    }
    return lo;
  }
  inline long long pfirst(int x, int k) const {
    long long i = ppb[x];
    if (ppb[x + 1] - i > pk_bin / 2 + 1) return pfirst_long(x, k);
#ifdef __AVX2__
    // 8 words at a time: the first lane whose word is >= k (the sentinel's lane at the latest; pwid has 8 more
    // sentinels at its end, so the loads stay inside)
    const __m256i kv = _mm256_set1_epi32(k);
    while (true) {
      const __m256i v = _mm256_loadu_si256((const __m256i*)&pwid[(size_t)i]);
      const unsigned m = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(kv, v)));
      if (m != 0xffu) return i + __builtin_ctz(~m);
      i += 8;
    }
#else
    while (pwid[i] < k) ++i;  // (the sentinel stops it)
    return i;
#endif
  }
  // slot of word k of row x, or -1 when the word is not stored (zero)
  inline long long ppos(int x, int k) const {
    const long long i = pfirst(x, k);
    return pwid[i] == k ? i : -1;
  }
  // slot of word k of row x when it is stored (k = y >> 6 for a neighbour y of x)
  inline long long spos(int x, int k) const { return pfirst(x, k); }
  // cursors for lookups of words in increasing (PCur) or decreasing order (PCurD) in one row: at(k) = the slot of
  // word k, or -1 (a merge of the two sorted lists; rows of more than 32 words by a galloping search from the cursor:
  // steps 1, 2, 4, ... then bisection, v53; v33-v52 bisected the whole rest of the row at every lookup)
  struct PCur {
    const int* w;
    long long b;
    int j, len;
    inline long long at(int k) {
      if (len > pk_bin) {
        if (w[j] < k) {  // the first index > j with w >= k (the sentinel w[len] stops it)
          int lo = j, hi = j + 1, step = 1;  // w[lo] < k
          while (hi < len && w[hi] < k) { lo = hi; step <<= 1; hi = lo + step; }
          if (hi > len) hi = len;
          ++lo;  // the answer is in [lo, hi]: w[hi] >= k (hi == len: the sentinel)
          while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (w[mid] < k) lo = mid + 1; else hi = mid;
          }
          j = lo;
        }
      } else
        while (w[j] < k) ++j;
      return w[j] == k ? b + j : -1;
    }
  };
  struct PCurD {
    const int* w;
    long long b;
    int j, len;
    inline long long at(int k) {
      if (len > pk_bin) {
        if (j >= 0 && w[j] > k) {  // the last index < j with w <= k, or -1
          int hi = j, lo = j - 1, step = 1;  // w[hi] > k
          while (lo >= 0 && w[lo] > k) { hi = lo; step <<= 1; lo = hi - step; }
          int L = lo < 0 ? -1 : lo, H = hi - 1;  // w[L] <= k when L >= 0; the answer is in [L, H]
          while (L < H) {
            const int mid = (L + H + 1) >> 1;
            if (w[mid] > k) H = mid - 1; else L = mid;
          }
          j = L;
        }
      } else
        while (j >= 0 && w[j] > k) --j;
      return (j >= 0 && w[j] == k) ? b + j : -1;
    }
  };
  inline PCur pcur(int x) const { return PCur{&pwid[(size_t)ppb[x]], ppb[x], 0, (int)plen(x)}; }
  inline PCurD pcurd(int x) const { return PCurD{&pwid[(size_t)ppb[x]], ppb[x], (int)plen(x) - 1, (int)plen(x)}; }
  // the stored words of row x inside [lo, hi): f(k, slot) in increasing (ASC) or decreasing order; stops when f
  // returns true and returns whether it did
  template <bool ASC, class F>
  inline bool pscan(int x, int lo, int hi, F&& f) const {
    if (lo >= hi) return false;
    if (ASC) {
      for (long long i = lo > 0 ? pfirst(x, lo) : ppb[x]; pwid[i] < hi; ++i)
        if (f(pwid[i], i)) return true;
    } else {
      const long long b = ppb[x];
      for (long long i = (hi < GW ? pfirst(x, hi) : ppb[x + 1] - 1) - 1; i >= b && pwid[i] >= lo; --i)
        if (f(pwid[i], i)) return true;
    }
    return false;
  }
  // the words of [lo, hi) stored in all the rows xs[0..k), with the AND of the k words of payload P (word of slot i
  // at P[st * i]): f(k, value) for the nonzero values, in increasing (ASC) or decreasing order (the shortest row
  // drives, cursors in the others); stops when f returns true and returns whether it did
  template <bool ASC, class F>
  inline bool pand(const word* P, int st, const int* xs, int k, int lo, int hi, F&& f) const {
    int dv = 0;
    for (int i = 1; i < k; ++i) if (plen(xs[i]) < plen(xs[dv])) dv = i;
    typename std::conditional<ASC, PCur, PCurD>::type cs[18];
    int m = 0;
    for (int j = 0; j < k; ++j) {
      if (j == dv) continue;
      if constexpr (ASC) cs[m++] = pcur(xs[j]);
      else cs[m++] = pcurd(xs[j]);
    }
    return pscan<ASC>(xs[dv], lo, hi, [&](int q, long long s) -> bool {
      word w = P[st * s];
      for (int j = 0; j < m; ++j) {
        const long long p = cs[j].at(q);
        if (p < 0) return false;
        w &= P[st * p];
        if (!w) return false;
      }
      return f(q, w);
    });
  }
  // the index from the edges that each(add) passes to add(x, y) (loops and repeated edges allowed), after the
  // windows wlo / whi (wtot words): one presence bit per word of every window, or the neighbours' words of every row
  // sorted, whichever takes less memory (bits: wtot / 8 bytes; lists: 8 bytes per edge)
  template <class Each>
  void build_packed(Each&& each, size_t wtot) {
    vector<int> um(n);
    long long tot = 0;
    pmax = 1;
    size_t ne = 0;
    each([&](int x, int y) { ne += x != y; });
    if ((double)wtot / 8.0 <= 8.0 * (double)ne && !std::getenv("FPH_PK_LISTS")) {  // (FPH_PK_LISTS: tests)
      vector<long long> boff(n + 1, 0);
      for (int x = 0; x < n; ++x) boff[x + 1] = boff[x] + (whi[x] - wlo[x]);
      vector<word> bit((size_t)((boff[n] + 63) >> 6) + 1, 0);
      each([&](int x, int y) {
        if (x == y) return;
        const long long i = boff[x] + (y >> 6) - wlo[x], j = boff[y] + (x >> 6) - wlo[y];
        bit[(size_t)(i >> 6)] |= word(1) << (i & 63);
        bit[(size_t)(j >> 6)] |= word(1) << (j & 63);
      });
      // the set bits of [boff[x], boff[x + 1]): f(word of row x)
      auto bits_of = [&](int x, auto&& f) {
        const long long b0 = boff[x], b1 = boff[x + 1];
        for (long long w = b0 >> 6; w <= (b1 - 1) >> 6 && b0 < b1; ++w) {
          word m = bit[(size_t)w];
          if ((w << 6) < b0) m &= ~word(0) << (b0 & 63);
          if (((w + 1) << 6) > b1) m &= ~(~word(0) << (b1 & 63));
          while (m) {
            const long long i = (w << 6) + __builtin_ctzll(m);
            m &= m - 1;
            f((int)(i - b0) + wlo[x]);
          }
        }
      };
      for (int x = 0; x < n; ++x) {
        int c = 0;
        bits_of(x, [&](int) { ++c; });
        um[x] = c;
        pmax = std::max(pmax, c);
        tot += c + 1;
      }
      pwid.resize((size_t)tot);
      ppb.assign(n + 1, 0);
      for (int x = 0; x < n; ++x) {
        long long s = ppb[x];
        bits_of(x, [&](int k) { pwid[(size_t)s++] = k; });
        pwid[(size_t)s] = std::numeric_limits<int>::max();
        ppb[x + 1] = s + 1;
      }
    } else {
      vector<long long> off(n + 1, 0);
      each([&](int x, int y) {
        if (x == y) return;
        ++off[x + 1];
        ++off[y + 1];
      });
      for (int x = 0; x < n; ++x) off[x + 1] += off[x];
      vector<int> wds((size_t)off[n]);
      {
        vector<long long> pos(off.begin(), off.end() - 1);
        each([&](int x, int y) {
          if (x == y) return;
          wds[(size_t)pos[x]++] = y >> 6;
          wds[(size_t)pos[y]++] = x >> 6;
        });
      }
      for (int x = 0; x < n; ++x) {
        int* b = wds.data() + off[x];
        int* e = wds.data() + off[x + 1];
        std::sort(b, e);
        um[x] = (int)(std::unique(b, e) - b);
        pmax = std::max(pmax, um[x]);
        tot += um[x] + 1;
      }
      pwid.resize((size_t)tot);
      ppb.assign(n + 1, 0);
      for (int x = 0; x < n; ++x) {
        const long long s = ppb[x];
        std::memcpy(&pwid[(size_t)s], wds.data() + off[x], (size_t)um[x] * sizeof(int));
        pwid[(size_t)(s + um[x])] = std::numeric_limits<int>::max();
        ppb[x + 1] = s + um[x] + 1;
      }
    }
    pk_stored = tot - n;
    pslots = (size_t)tot;
    pwid.resize((size_t)tot + 8, std::numeric_limits<int>::max());  // (for the 8-word loads of pfirst)
  }
  void drop_packed() {
    vector<int>().swap(pwid);
    vector<long long>().swap(ppb);
    pslots = 0;
    pk_stored = 0;
  }
  // windows of the edges that each(add) passes to add(x, y) (loops and repeated edges allowed; the labels the
  // rows will use); v33: then the layout (full rows, packed rows or windows)
  template <class Each>
  void set_windows(Each&& each) {
    wlo.assign(n, std::numeric_limits<int>::max());
    whi.assign(n, 0);
    each([&](int x, int y) {
      if (x == y) return;
      wlo[x] = std::min(wlo[x], y >> 6); whi[x] = std::max(whi[x], (y >> 6) + 1);
      wlo[y] = std::min(wlo[y], x >> 6); whi[y] = std::max(whi[y], (x >> 6) + 1);
    });
    wb.assign(n, 0);
    size_t tot = 0;
    for (int x = 0; x < n; ++x) {
      if (wlo[x] >= whi[x]) { wlo[x] = 0; whi[x] = 0; }
      tot += (size_t)(whi[x] - wlo[x]);
    }
    pk = false;
    drop_packed();
    dense_rows = !force_windows && !force_packed && (GW <= 4 || 4 * tot >= 3 * (size_t)n * GW);
    // v33: packed rows from pk_n vertices on when the windows have at least pk_avg words on average and the stored
    // words are at most half of them, or whenever the window rows (A, two more for Low/ActB, one per worker) would
    // pass 1/4 of the memory.  (Engine alone, H0-H2, 2 threads: packed 1.1-1.7 times faster than windows from 20000
    // points on, cube R^3 / R^4, torus, noisy torus; 0.6-0.9 times below 10000 points, where everything is in cache.)
    if (!dense_rows && !force_windows) {
      const double avg = n ? (double)tot / n : 0.0;
      const double ram = (double)sysconf(_SC_PHYS_PAGES) * (double)sysconf(_SC_PAGE_SIZE);
      const bool heavy = ram > 0 && 8.0 * (double)tot * (3 + T) > 0.25 * ram;
      if (force_packed || heavy || (n >= pk_n && avg >= pk_avg)) {
        build_packed(each, tot);
        pk = force_packed || heavy || 2 * (double)pk_stored <= (double)tot;
        if (!pk) drop_packed();
      }
    }
    if (pk) {
      if (prof) fprintf(stderr, "rows: packed, %lld stored words (%.2f per vertex; windows %.1f, full rows %d)\n", pk_stored,
                        n ? (double)pk_stored / n : 0.0, n ? (double)tot / n : 0.0, GW);
      return;
    }
    if (dense_rows) {
      for (int x = 0; x < n; ++x) { wlo[x] = 0; whi[x] = GW; wb[x] = (long long)x * GW; }
      wwords = (size_t)n * GW;
      return;
    }
    size_t off = (size_t)GW;  // leading pad: wb[x] = off - wlo[x] >= 0
    for (int x = 0; x < n; ++x) {
      if (wcheck) { wb[x] = (long long)x * GW; continue; }
      wb[x] = (long long)off - wlo[x];
      off += (size_t)(whi[x] - wlo[x]);
    }
    wwords = wcheck ? (size_t)n * GW : off;
  }
  // a zero matrix in the window layout, stride words per row word (2: forward_d1's interleaved Low/ActB);
  // FPH_WINDOW_CHECK: words outside the windows set to poison
  template <class V>
  void init_rows(V& m, int stride, typename V::value_type poison) const {
    if (pk) {  // v33: one value per slot (stride per slot); FPH_WINDOW_CHECK: the sentinel slots poisoned
      m.assign(pslots * (size_t)stride + (size_t)stride, typename V::value_type(0));
      if (!wcheck) return;
      for (int x = 0; x < n; ++x)
        for (int t = 0; t < stride; ++t) m[(size_t)(ppb[x + 1] - 1) * stride + t] = poison;
      return;
    }
    m.assign(wwords * (size_t)stride + (size_t)stride, typename V::value_type(0));
    if (!wcheck) return;
    for (int x = 0; x < n; ++x)
      for (int q = 0; q < GW; ++q)
        if (q < wlo[x] || q >= whi[x])
          for (int t = 0; t < stride; ++t) m[((size_t)x * GW + q) * stride + t] = poison;
  }
  inline void meet(int x, int& lo, int& hi) const {
    if (dense_rows) return;
    lo = std::max(lo, wlo[x]);
    hi = std::min(hi, whi[x]);
  }
  inline bool inwin(int x, int q) const { return q >= wlo[x] && q < whi[x]; }
  vector<int> rl_u, rl_v;  // relabelled input edges (run: locality order for large sparse graphs)
  bool dense = true;
  vector<double> Wd;
  vector<int> rp, rc;
  vector<double> rv;
  vector<int> odim;
  vector<double> obirth, odeath;
  bool prof = std::getenv("FPH_PROF") != nullptr;
  double budget = 30;    // > 0: give up the cohomology of a dimension whose reduction pushes more than
                         // budget * #simplices + 3e6 entries (< 0: |budget|, no allowance; tests)
  bool aborted = false;
  int mode = 0;            // 0 auto, 1 cohomology only, 2 forward annotation only
  int n_switched = 0;      // dimensions switched from cohomology to forward annotation (fill-in budget)
  unsigned method_used = 0;  // bit d: dimension d was computed by forward annotation

  // v51: the rows of the two ends of an edge scattered by neighbour: values (and, for forward_top in dimension 2, the
  // undirected edge ids), so that pairs with an end of the edge are array reads instead of searches.  v52: one per
  // thread (forward_top: the producer's and the steps'), read through sc_wt / sc_slot only, so wt() stays a pure
  // function.  Only neighbours' entries are ever read, so nothing is cleared.
  struct Sc {
    int x[2] = {-1, -1};
    vector<double> w[2];
    vector<int> s[2];
  };
  void sc_set(Sc& S, int a, int b, const int* und) const {
    if (dense) return;  // (wt() is an array read already; dimension 2's slots by eid)
    const int xs[2] = {a, b};
    for (int k = 0; k < 2; ++k) {
      const int x = xs[k];
      if ((int)S.w[k].size() < n) S.w[k].resize(n);
      double* w = S.w[k].data();
      for (int i = rp[x], e = rp[x + 1]; i < e; ++i) w[rc[i]] = rv[i];
      if (und) {
        if ((int)S.s[k].size() < n) S.s[k].resize(n);
        int* sl = S.s[k].data();
        for (int i = rp[x], e = rp[x + 1]; i < e; ++i) sl[rc[i]] = und[i];
      }
      S.x[k] = x;
    }
  }
  inline double sc_wt(const Sc& S, int x, int y) const {
    if (x == S.x[0]) return S.w[0][y];
    if (x == S.x[1]) return S.w[1][y];
    if (y == S.x[0]) return S.w[0][x];
    if (y == S.x[1]) return S.w[1][x];
    return wt(x, y);
  }
  static inline int sc_slot(const Sc& S, int x, int y) {  // the edge {x, y}, one of them an end of S's edge
    if (x == S.x[0]) return S.s[0][y];
    if (y == S.x[0]) return S.s[0][x];
    if (x == S.x[1]) return S.s[1][y];
    return S.s[1][x];
  }
  inline double wt(int x, int y) const {
    if (dense) return Wd[(size_t)x * n + y];
    const int* lo = &rc[rp[x]];
    const int* hi = &rc[rp[x + 1]];
    const int* it = std::lower_bound(lo, hi, y);
    return rv[rp[x] + (it - lo)];
  }
  inline long long rbase(int x) const { return dense_rows ? (long long)x * GW : wb[x]; }
  inline const word* row(int x) const { return &A[(size_t)rbase(x)]; }
  inline u128 pack(const int* vs, int k) const {
    u128 key = 0;
    for (int i = 0; i < k; ++i) key |= (u128)(unsigned)vs[i] << (bits * (S - 1 - i));
    return key;
  }
  // field operations on keys: insert vertex z as field p (p larger vertices before it), drop field i
  u128 HIm[18];  // HIm[p]: the bits of fields 0..p-1
  void init_fields() {
    for (int p = 0; p <= S; ++p) HIm[p] = p == 0 ? (u128)0 : ~((((u128)1) << (bits * (S - p))) - 1);
  }
  inline u128 ins_field(u128 key, int p, int z) const {
    return (key & HIm[p]) | ((u128)(unsigned)z << (bits * (S - 1 - p))) | ((key & ~HIm[p]) >> bits);
  }
  inline u128 drop_field(u128 key, int i) const { return (key & HIm[i]) | ((key & ~HIm[i + 1]) << bits); }
  inline void unpack(u128 key, int k, int* vs) const {
    const u128 m = (((u128)1) << bits) - 1;
    for (int i = 0; i < k; ++i) vs[i] = (int)((key >> (bits * (S - 1 - i))) & m);
  }

  // ------------------------------------------------------------ local view of one simplex
  struct Loc {
    int k = 0;               // number of vertices
    int vs[16];              // descending
    double val = 0;
    double P[16][16];        // pair values
    int ms = 0, cnt[16];     // number of pairs of value val; per vertex: such pairs containing it
  };
  void fill_pairs(Loc& L) const {  // P from scratch (vs, k, val set)
    for (int i = 0; i < L.k; ++i)
      for (int j = i + 1; j < L.k; ++j) L.P[i][j] = L.P[j][i] = wt(L.vs[i], L.vs[j]);
  }
  static void max_pairs(Loc& L) {
    L.ms = 0;
    for (int i = 0; i < L.k; ++i) L.cnt[i] = 0;
    for (int i = 0; i < L.k; ++i)
      for (int j = i + 1; j < L.k; ++j)
        if (L.P[i][j] == L.val) { ++L.ms; ++L.cnt[i]; ++L.cnt[j]; }
  }
  // facet L \ {vs[i]} has value val  <=>  some pair of value val avoids i
  static inline bool zero_facet(const Loc& L, int i) { return L.ms - L.cnt[i] > 0; }

  // If L is the cofacet of a zero apparent pair (rho, L), return the index of the vertex removed to
  // get rho, else -1.  rho = latest zero facet (remove the largest vertex x with a zero facet);
  // L is the earliest cofacet of rho iff no y > x in N(rho) gives a cofacet of value val.
  int apparent_facet_index(const Loc& L, word* tmp) const {
    if (L.k < 3) return -1;
    int i0 = -1;
    for (int i = 0; i < L.k; ++i) if (zero_facet(L, i)) { i0 = i; break; }
    if (i0 < 0) return -1;
    const int x = L.vs[i0];
    const int xw = x >> 6;
    if (pk) return apparent_p(L, i0);
    int lo = xw, hi = GW;  // v30: the common neighbours lie in the windows of all the rows
    for (int j = 0; j < L.k; ++j) if (j != i0) meet(L.vs[j], lo, hi);
    if (lo >= hi) return i0;
    bool first = true;
    for (int j = 0; j < L.k; ++j) {
      if (j == i0) continue;
      const word* r = row(L.vs[j]);
      if (first) { for (int q = lo; q < hi; ++q) tmp[q] = r[q]; first = false; }
      else for (int q = lo; q < hi; ++q) tmp[q] &= r[q];
    }
    if (lo == xw) tmp[xw] &= (x & 63) == 63 ? 0 : ~((word(2) << (x & 63)) - 1);  // only y > x
    for (int q = lo; q < hi; ++q) {
      word w = tmp[q];
      while (w) {
        int b = __builtin_ctzll(w);
        w &= w - 1;
        int y = q * 64 + b;
        bool small = true;
        for (int j = 0; j < L.k && small; ++j)
          if (j != i0 && wt(L.vs[j], y) > L.val) small = false;
        if (small) return -1;  // rho u {y} is an earlier cofacet of value val
      }
    }
    return i0;
  }
  // v33 (packed rows): the test above over the common stored words of the rows, from x's word up
  __attribute__((noinline)) int apparent_p(const Loc& L, int i0) const {
    const int x = L.vs[i0], xw = x >> 6;
    int xs[16], m = 0;
    for (int j = 0; j < L.k; ++j) if (j != i0) xs[m++] = L.vs[j];
    const bool earlier_y = pand<true>(A.data(), 1, xs, m, xw, GW, [&](int q, word w) -> bool {
      if (q == xw) w &= (x & 63) == 63 ? 0 : ~((word(2) << (x & 63)) - 1);  // only y > x
      while (w) {
        const int b = __builtin_ctzll(w);
        w &= w - 1;
        const int y = q * 64 + b;
        bool small = true;
        for (int j = 0; j < L.k && small; ++j)
          if (j != i0 && wt(L.vs[j], y) > L.val) small = false;
        if (small) return true;  // rho u {y} is an earlier cofacet of value val
      }
      return false;
    });
    return earlier_y ? -1 : i0;
  }
  // earliest cofacet of L among the common neighbours nb (zero outside words [lo, hi)): returns y (or -1),
  // best value
  int earliest_cofacet(const Loc& L, const word* nb, int lo, int hi, double& best) const {
    best = INF;
    int besty = -1;
    for (int q = hi - 1; q >= lo; --q) {
      word w = nb[q];
      while (w) {
        int b = 63 - __builtin_clzll(w);
        w &= ~(word(1) << b);
        int y = q * 64 + b;
        double J = L.val;
        for (int i = 0; i < L.k && J < best; ++i) J = std::max(J, wt(L.vs[i], y));
        if (J < best) {
          best = J;
          besty = y;
          if (best == L.val) return besty;  // cannot be beaten by a smaller y
        }
      }
    }
    return besty;
  }
  // v33 (packed rows): one word of the descending scan above; true when the result is final
  inline bool ec_word(const Loc& L, int q, word w, double& best, int& besty) const {
    while (w) {
      const int b = 63 - __builtin_clzll(w);
      w &= ~(word(1) << b);
      const int y = q * 64 + b;
      double J = L.val;
      for (int i = 0; i < L.k && J < best; ++i) J = std::max(J, wt(L.vs[i], y));
      if (J < best) {
        best = J;
        besty = y;
        if (best == L.val) return true;
      }
    }
    return false;
  }
  // the same over a list of words (lq, lv: m entries, increasing) or over the common neighbours of L's vertices
  int earliest_cofacet_list(const Loc& L, const int* lq, const word* lv, int m, double& best) const {
    best = INF;
    int besty = -1;
    for (int i = m - 1; i >= 0; --i) if (ec_word(L, lq[i], lv[i], best, besty)) break;
    return besty;
  }
  int earliest_cofacet_rows(const Loc& L, double& best) const {
    best = INF;
    int besty = -1;
    pand<false>(A.data(), 1, L.vs, L.k, 0, GW, [&](int q, word w) { return ec_word(L, q, w, best, besty); });
    return besty;
  }
  // (L, L u {y}) with val(L u {y}) = val: is L the latest facet of L u {y}?  (every x > y of L
  // must give a facet of smaller value)
  bool latest_facet(const Loc& L, int y) const {
    for (int i = 0; i < L.k && L.vs[i] > y; ++i) {
      if (zero_facet(L, i)) return false;
      for (int j = 0; j < L.k; ++j)
        if (j != i && wt(L.vs[j], y) >= L.val) return false;
    }
    return true;
  }
  inline u128 insert_key(const Loc& L, int y) const {
    int ws[17], m = 0;
    bool placed = false;
    for (int i = 0; i < L.k; ++i) {
      if (!placed && y > L.vs[i]) { ws[m++] = y; placed = true; }
      ws[m++] = L.vs[i];
    }
    if (!placed) ws[m++] = y;
    return pack(ws, L.k + 1);
  }
  void load(Loc& L, const Simp& s, int k) const {
    L.k = k;
    L.val = s.val;
    unpack(s.key, k, L.vs);
    fill_pairs(L);
    max_pairs(L);
  }
  void all_cofacets(const Loc& L, vector<Simp>& out, word* tmp) const {
    out.clear();
    if (pk) { all_cofacets_p(L, out); return; }
    int lo = 0, hi = GW;
    for (int i = 0; i < L.k; ++i) meet(L.vs[i], lo, hi);
    if (lo >= hi) return;
    const word* r0 = row(L.vs[0]);
    for (int q = lo; q < hi; ++q) tmp[q] = r0[q];
    for (int i = 1; i < L.k; ++i) { const word* r = row(L.vs[i]); for (int q = lo; q < hi; ++q) tmp[q] &= r[q]; }
    for (int q = lo; q < hi; ++q) {
      word w = tmp[q];
      while (w) {
        int b = __builtin_ctzll(w);
        w &= w - 1;
        int y = q * 64 + b;
        double J = L.val;
        for (int i = 0; i < L.k; ++i) J = std::max(J, wt(L.vs[i], y));
        out.push_back({J, insert_key(L, y)});
      }
    }
  }

  __attribute__((noinline)) void all_cofacets_p(const Loc& L, vector<Simp>& out) const {  // v33 (packed rows)
    pand<true>(A.data(), 1, L.vs, L.k, 0, GW, [&](int q, word w) -> bool {
      while (w) {
        const int b = __builtin_ctzll(w);
        w &= w - 1;
        const int y = q * 64 + b;
        double J = L.val;
        for (int i = 0; i < L.k; ++i) J = std::max(J, wt(L.vs[i], y));
        out.push_back({J, insert_key(L, y)});
      }
      return false;
    });
  }

  // ------------------------------------------------------------ dimension 0 (union-find)
  vector<Simp> E;  // edges in F order (filled by dim0; only for maxdim >= 2)
  // edges in F order as sorted records: f = order-preserving bits of the value, k = a << 32 | b (a > b)
  struct ER { uint64_t f; uint64_t k; };
  std::vector<ER, NoInitAlloc<ER>> Rs;
  bool fused = false;  // H_0 (union-find) is done inside forward_d1 (maxdim 1, forward annotation)
  static inline uint64_t fkey(double v) {  // monotone map double -> uint64 (-0 and +0 coincide)
    v += 0.0;
    uint64_t u;
    std::memcpy(&u, &v, 8);
    return (u >> 63) ? ~u : (u | (uint64_t(1) << 63));
  }
  static inline double fval(uint64_t f) {
    const uint64_t u = (f >> 63) ? (f & ~(uint64_t(1) << 63)) : ~f;
    double v;
    std::memcpy(&v, &u, 8);
    return v;
  }
  vector<char> E_mst;  // E[k] is a tree edge of the union-find (a death of H_0)
  bool nowt = false;
  const int *in_u = nullptr, *in_v = nullptr;
  const double* in_w = nullptr;
  int in_M = 0;
  // v30: the fused H_0 / H_1 path keeps the depth-first order of the spanning tree (fastest) unless its row
  // windows would pass 2^26 words (1 GB of Low/ActB rows): then a sparse graph is relabelled in reverse
  // Cuthill-McKee order of all its edges, whose windows are a few times narrower (torus, 300000 points: 3.4 GB
  // -> 1.2 GB, same time).  FPH_RCM=1 / 0 forces it on / off
  bool rcm_fused(const vector<int>& tree_perm) const {
    const char* fr = std::getenv("FPH_RCM");
    if (fr) return std::atoi(fr) != 0 && n >= 2;
    if (n < 4096 || (double)Rs.size() >= 0.0625 * (double)n * (n - 1)) return false;
    vector<int> lo(n, std::numeric_limits<int>::max()), hi(n, 0);
    for (const ER& r : Rs) {
      const int x = tree_perm[r.k >> 32], y = tree_perm[r.k & 0xffffffffu];
      if (x == y) continue;
      lo[x] = std::min(lo[x], y >> 6); hi[x] = std::max(hi[x], (y >> 6) + 1);
      lo[y] = std::min(lo[y], x >> 6); hi[y] = std::max(hi[y], (x >> 6) + 1);
    }
    size_t w = 0;
    for (int x = 0; x < n; ++x) if (hi[x] > lo[x]) w += (size_t)(hi[x] - lo[x]);
    return w > ((size_t)1 << 26);
  }
  vector<int> rcm_records() const {  // the records' keys in input labels
    const size_t N = Rs.size();
    vector<int> u(N), v(N);
    for (size_t i = 0; i < N; ++i) { u[i] = (int)(Rs[i].k >> 32); v[i] = (int)(Rs[i].k & 0xffffffffu); }
    return rcm_order(n, (int)N, u.data(), v.data());
  }
  void relabel_by_tree() {
    auto& R = Rs;
    const size_t N = R.size();
    vector<int> uf(n);
    for (int i = 0; i < n; ++i) uf[i] = i;
    auto find = [&](int x) { while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; };
    vector<int> tu, tv;
    tu.reserve(n);
    tv.reserve(n);
    for (size_t i = 0; i < N && (int)tu.size() < n - 1; ++i) {
      const int x = (int)(R[i].k >> 32), y = (int)(R[i].k & 0xffffffffu);
      const int a = find(x), b = find(y);
      if (a == b) continue;
      uf[a] = b;
      tu.push_back(x);
      tv.push_back(y);
    }
    vector<int> off(n + 1, 0), adj(2 * tu.size());
    for (size_t e = 0; e < tu.size(); ++e) { ++off[tu[e] + 1]; ++off[tv[e] + 1]; }
    for (int i = 0; i < n; ++i) off[i + 1] += off[i];
    {
      vector<int> pos(off.begin(), off.end() - 1);
      for (size_t e = 0; e < tu.size(); ++e) { adj[pos[tu[e]]++] = tv[e]; adj[pos[tv[e]]++] = tu[e]; }
    }
    vector<int> perm(n, -1), stk;
    int nxt = 0;
    for (int s = 0; s < n; ++s) {
      if (perm[s] >= 0) continue;
      stk.assign(1, s);
      while (!stk.empty()) {  // preorder
        const int x = stk.back();
        stk.pop_back();
        if (perm[x] >= 0) continue;
        perm[x] = nxt++;
        for (int t = off[x + 1] - 1; t >= off[x]; --t) if (perm[adj[t]] < 0) stk.push_back(adj[t]);
      }
    }
    if (rcm_fused(perm)) perm = rcm_records();
    const int TS = N >= (1u << 20) ? std::max(1, std::min(T, 4)) : 1;
    auto work = [&](int t) {
      const size_t lo = N * t / TS, hi = N * (t + 1) / TS;
      for (size_t i = lo; i < hi; ++i) {
        const int a = perm[R[i].k >> 32], b = perm[R[i].k & 0xffffffffu];
        R[i].k = a > b ? ((uint64_t)a << 32) | (uint64_t)b : ((uint64_t)b << 32) | (uint64_t)a;
      }
    };
    {
      vector<std::thread> ws;
      for (int t = 1; t < TS; ++t) ws.emplace_back(work, t);
      work(0);
      for (auto& x : ws) x.join();
    }
    for (size_t i = 0; i < N;) {  // ties: key descending with the new labels
      size_t j = i + 1;
      while (j < N && R[j].f == R[i].f) ++j;
      if (j - i > 1) std::sort(R.begin() + i, R.begin() + j, [](const ER& x, const ER& y) { return x.k > y.k; });
      i = j;
    }
  }
  bool use_buckets() const {
    // For H0 alone, Kruskal can stop at connectivity just as for condensed
    // input. Avoid sorting the tail and allocating the per-edge clearing flags.
    return (fused || (nowt && maxdim == 0 && in_M >= 4096)) && !std::getenv("FPH_NOBUCKET");
  }
  void dim0(KeySet& mst) {
    const double t0 = now();
    auto& R = Rs;
    auto fk = fkey;
    auto fv = fval;
    if (use_buckets() && in_M > 0) {
      // v26: H_1 by forward annotation reads the edges by value buckets (no full sort).  A list in strictly
      // increasing order (u < v) is scattered directly; any other list is first collected (repeated edges
      // keep their last value, loops are dropped) below and then scattered.
      // v55: the order check and the value range in one pass over the list, on threads (v26-v54: two passes, one thread)
      const int TS = in_M >= (1 << 20) ? std::max(1, std::min(T, 4)) : 1;
      bool simple = true;
      double lo = INF, hi = -INF;
      {
        vector<char> ps(TS, 1);
        vector<double> plo(TS, INF), phi(TS, -INF);
        auto chk = [&](int t) {
          const size_t a = (size_t)in_M * t / TS, b = (size_t)in_M * (t + 1) / TS;
          double l = INF, h = -INF;
          for (size_t e = a; e < b; ++e) {
            const int x = in_u[e], y = in_v[e];
            if (x >= y || (e > 0 && (x < in_u[e - 1] || (x == in_u[e - 1] && y <= in_v[e - 1])))) { ps[t] = 0; return; }
            l = std::min(l, in_w[e]);
            h = std::max(h, in_w[e]);
          }
          plo[t] = l;
          phi[t] = h;
        };
        vector<std::thread> ws;
        for (int t = 1; t < TS; ++t) ws.emplace_back(chk, t);
        chk(0);
        for (auto& x : ws) x.join();
        for (int t = 0; t < TS; ++t) { simple = simple && ps[t]; lo = std::min(lo, plo[t]); hi = std::max(hi, phi[t]); }
      }
      if (simple) {
        const int M = in_M;
        const int *U = in_u, *V = in_v;
        const double* W = in_w;
        bucketize(TS, fk(lo), fk(hi), [&](int t, auto&& emit) {
          const size_t a = (size_t)M * t / TS, b = (size_t)M * (t + 1) / TS;
          for (size_t e = a; e < b; ++e) emit(fk(W[e]), ((uint64_t)(unsigned)V[e] << 32) | (uint64_t)(unsigned)U[e]);
        });
        tb_scatter = now() - t0;
        bucket_tree(maxdim == 0);
        if (prof) fprintf(stderr, "dim 0: %zu edges in %zu buckets | scatter %.3fs tree %.3fs (%zu buckets sorted)\n",
                          Rs.size(), bk.size() - 1, tb_scatter, tb_tree, nb_tree);
        return;
      }
    }
    // an input list in strictly increasing order (u < v, as from the upper triangle of a distance matrix)
    // has no repeated edges and no loops: filled directly (in parallel)
    bool simple = nowt && in_M > 0;
    if (simple) {
      R.resize(in_M);
      const int TS = in_M >= (1 << 20) ? std::max(1, std::min(T, 4)) : 1;
      vector<char> ok(TS, 1);
      auto fill = [&](int t) {
        const size_t lo = (size_t)in_M * t / TS, hi = (size_t)in_M * (t + 1) / TS;
        bool good = true;
        for (size_t e = lo; e < hi; ++e) {
          const int x = in_u[e], y = in_v[e];
          if (x >= y || (e > 0 && (x < in_u[e - 1] || (x == in_u[e - 1] && y <= in_v[e - 1])))) good = false;
          R[e] = {fk(in_w[e]), ((uint64_t)(unsigned)y << 32) | (uint64_t)(unsigned)x};
        }
        ok[t] = good;
      };
      vector<std::thread> ws;
      for (int t = 1; t < TS; ++t) ws.emplace_back(fill, t);
      fill(0);
      for (auto& x : ws) x.join();
      for (int t = 0; t < TS; ++t) simple = simple && ok[t];
      if (!simple) R.clear();
    }
    if (simple) {
    } else if (nowt) {  // from the input list; a repeated edge keeps its last value (as the n x n matrix would)
      // (v30: by sorting the keys instead of an n x n bitset of the edges seen)
      vector<std::pair<uint64_t, int>> ks;
      ks.reserve(in_M);
      for (int e = 0; e < in_M; ++e) {
        int x = in_u[e], y = in_v[e];
        if (x == y) continue;
        if (x < y) std::swap(x, y);
        ks.push_back({((uint64_t)x << 32) | (uint64_t)y, e});
      }
      std::sort(ks.begin(), ks.end());
      R.reserve(ks.size());
      for (size_t i = 0; i < ks.size(); ++i)
        if (i + 1 == ks.size() || ks[i + 1].first != ks[i].first) R.push_back({fk(in_w[ks[i].second]), ks[i].first});
    } else if (pk) {  // v33: the stored words of the rows
      size_t cnt = 0;
      for (int x = 0; x < n; ++x)
        pscan<true>(x, 0, (x >> 6) + 1, [&](int q, long long i) -> bool {
          word w = A[(size_t)i];
          if (q == (x >> 6)) w &= (word(1) << (x & 63)) - 1;
          cnt += __builtin_popcountll(w);
          return false;
        });
      R.reserve(cnt);
      for (int x = 0; x < n; ++x)
        pscan<true>(x, 0, (x >> 6) + 1, [&](int q, long long i) -> bool {
          word w = A[(size_t)i];
          if (q == (x >> 6)) w &= (word(1) << (x & 63)) - 1;
          while (w) {
            const int b = __builtin_ctzll(w);
            w &= w - 1;
            const int y = q * 64 + b;
            R.push_back({fk(wt(x, y)), ((uint64_t)x << 32) | (uint64_t)y});
          }
          return false;
        });
    } else {
      size_t cnt = 0;
      for (int x = 0; x < n; ++x) {
        const word* r = row(x);
        for (int q = wlo[x]; q <= (x >> 6) && q < whi[x]; ++q) {
          word w = r[q];
          if (q == (x >> 6)) w &= (word(1) << (x & 63)) - 1;
          cnt += __builtin_popcountll(w);
        }
      }
      R.reserve(cnt);
      for (int x = 0; x < n; ++x) {
        const word* r = row(x);
        for (int q = wlo[x]; q <= (x >> 6) && q < whi[x]; ++q) {
          word w = r[q];
          if (q == (x >> 6)) w &= (word(1) << (x & 63)) - 1;
          while (w) {
            int b = __builtin_ctzll(w);
            w &= w - 1;
            int y = q * 64 + b;
            R.push_back({fk(wt(x, y)), ((uint64_t)x << 32) | (uint64_t)y});
          }
        }
      }
    }
    const double t1 = now();
    if (use_buckets()) {
      buckets_from_records();
      tb_scatter = now() - t0;
      bucket_tree(maxdim == 0);
      if (prof) fprintf(stderr, "dim 0: %zu edges in %zu buckets | collect+scatter %.3fs tree %.3fs (%zu buckets sorted)\n",
                        Rs.size(), bk.size() - 1, tb_scatter, tb_tree, nb_tree);
      return;
    }
    // order F: value ascending, then key descending.  g = the top 33 significant bits of f - min f; one
    // scatter pass by the top 11 bits of g, then each bucket in cache: LSD radix on the rest of g (11-bit
    // digits), and runs of equal g sorted exactly.  Up to 4 threads
    const size_t N = R.size();
    auto cmpF = [](const ER& a, const ER& b) { return a.f < b.f || (a.f == b.f && a.k > b.k); };
    if (N < 4096) {
      std::sort(R.begin(), R.end(), cmpF);
    } else {
      uint64_t mn = ~uint64_t(0), mx = 0;
      for (size_t i = 0; i < N; ++i) { mn = std::min(mn, R[i].f); mx = std::max(mx, R[i].f); }
      const uint64_t dr = mx - mn;
      const int bl = dr ? 64 - __builtin_clzll(dr) : 0;
      const int gb = std::min(bl, 33), sh0 = bl - gb;
      auto gk = [&](const ER& x) -> uint64_t { return (x.f - mn) >> sh0; };
      const int DB = 11, NB = 1 << DB;
      const int rb = std::max(0, gb - DB);  // bits of g below the top digit
      const int TS = N >= (1u << 20) ? std::max(1, std::min(T, 4)) : 1;
      auto par = [&](auto&& fn) {
        vector<std::thread> ws;
        for (int t = 1; t < TS; ++t) ws.emplace_back(fn, t);
        fn(0);
        for (auto& x : ws) x.join();
      };
      vector<size_t> cut(TS + 1);
      for (int t = 0; t <= TS; ++t) cut[t] = N * t / TS;
      vector<size_t> th((size_t)TS * NB, 0);
      par([&](int t) {
        size_t* H = &th[(size_t)t * NB];
        for (size_t i = cut[t]; i < cut[t + 1]; ++i) ++H[gk(R[i]) >> rb];
      });
      vector<size_t> bstart(NB + 1, 0);
      {
        size_t s = 0;
        for (int c = 0; c < NB; ++c) {
          bstart[c] = s;
          for (int t = 0; t < TS; ++t) { const size_t x = th[(size_t)t * NB + c]; th[(size_t)t * NB + c] = s; s += x; }
        }
        bstart[NB] = s;
      }
      std::unique_ptr<ER[]> tmp(new ER[N]);
      ER* D = tmp.get();
      par([&](int t) {
        size_t* H = &th[(size_t)t * NB];
        for (size_t i = cut[t]; i < cut[t + 1]; ++i) D[H[gk(R[i]) >> rb]++] = R[i];
      });
      vector<int> bcut(TS + 1, NB);
      bcut[0] = 0;
      for (int t = 1, c = 0; t < TS; ++t) {
        const size_t goal = N * t / TS;
        while (c < NB && bstart[c + 1] <= goal) ++c;
        bcut[t] = c;
      }
      par([&](int t) {
        vector<ER> scr;
        size_t hist[NB];
        for (int c = bcut[t]; c < bcut[t + 1]; ++c) {
          const size_t lo = bstart[c], m = bstart[c + 1] - lo;
          if (m == 0) continue;
          ER* out = R.data() + lo;
          if (m < 64 || rb == 0) {
            std::memcpy(out, D + lo, m * sizeof(ER));
            if (rb > 0) { std::sort(out, out + m, cmpF); continue; }
          } else {
            if (scr.size() < m) scr.resize(m);
            ER* a = D + lo;
            ER* b = scr.data();
            for (int sh = 0; sh < rb; sh += DB) {
              const int nb = 1 << std::min(DB, rb - sh);
              const uint64_t msk = (uint64_t)nb - 1;
              std::memset(hist, 0, (size_t)nb * sizeof(size_t));
              for (size_t i = 0; i < m; ++i) ++hist[(gk(a[i]) >> sh) & msk];
              size_t s = 0;
              for (int x = 0; x < nb; ++x) { const size_t y = hist[x]; hist[x] = s; s += y; }
              for (size_t i = 0; i < m; ++i) b[hist[(gk(a[i]) >> sh) & msk]++] = a[i];
              std::swap(a, b);
            }
            std::memcpy(out, a, m * sizeof(ER));
          }
          for (size_t i = 0; i < m;) {  // runs of equal g
            const uint64_t g = gk(out[i]);
            size_t j = i + 1;
            while (j < m && gk(out[j]) == g) ++j;
            if (j - i > 1) std::sort(out + i, out + j, cmpF);
            i = j;
          }
        }
      });
    }
    const double t2 = now();
    if (fused) {
      // H_1 only: relabel the vertices in depth-first order of the minimum spanning forest, so that
      // near vertices get near labels and the rows of the bitsets that one edge reads are short and local
      // (the bars do not depend on the labels; ties are then ordered by the new labels)
      if (n > 64) relabel_by_tree();
      if (prof) fprintf(stderr, "dim 0: %zu edges | collect %.3fs sort %.3fs relabel %.3fs (union-find with dimension 1)\n", N, t1 - t0, t2 - t1, now() - t2);
      return;
    }
    const bool need_E = maxdim >= 2;
    if (need_E) E.resize(N);
    E_mst.assign(N, 0);
    vector<int> uf(n);
    for (int i = 0; i < n; ++i) uf[i] = i;
    auto find = [&](int x) { while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; };
    int comps = n;
    mst.init(n + 1);
    for (size_t i = 0; i < N; ++i) {
      const int x = (int)(R[i].k >> 32), y = (int)(R[i].k & 0xffffffffu);
      const double val = fv(R[i].f);
      int vs[2] = {x, y};
      if (need_E) E[i] = {val, pack(vs, 2)};
      int a = find(x), b = find(y);
      if (a != b) {
        uf[a] = b;
        --comps;
        if (val > 0) { odim.push_back(0); obirth.push_back(0.0); odeath.push_back(val); }
        mst.put(pack(vs, 2));
        E_mst[i] = 1;
      }
    }
    for (int i = 0; i < comps; ++i) { odim.push_back(0); obirth.push_back(0.0); odeath.push_back(INF); }
    if (prof) fprintf(stderr, "dim 0: %zu edges | collect %.3fs sort %.3fs union-find %.3fs\n", N, t1 - t0, t2 - t1, now() - t2);
  }

  // ------------------------------------------------------------ value buckets (H_0 / H_1 by forward annotation)
  // v26: the edges are scattered into value buckets instead of being sorted: bucket j = Rs[bk[j], bk[j + 1]),
  // every value of bucket j below every value of bucket j + 1 (equal values share a bucket).  A bucket is
  // sorted in order F only when the forward pass needs it in order; inside an unsorted bucket the records
  // keep the input order (row-major for a distance matrix).  See forward_d1 for the buckets that are
  // never sorted.
  vector<size_t> bk;
  vector<uint8_t> bk_sorted;     // 1: sorted in order F, with the final labels
  vector<int> lperm;             // final label of each input label, for the unsorted buckets (empty: same)
  bool bucketed = false;
  const double* in_D = nullptr;  // condensed distance matrix (scipy pdist order): entries <= in_thr are edges
  double in_thr = INF;
  double tb_scatter = 0, tb_tree = 0;
  size_t nb_tree = 0;            // buckets sorted before the forward pass (minimum spanning forest)
  vector<ER> bscr;
  static inline bool cmpF(const ER& a, const ER& b) { return a.f < b.f || (a.f == b.f && a.k > b.k); }
  // order F on p[0, m): LSD radix (11-bit digits) on the top 33 bits of f - min f, then the runs of equal
  // digits exactly (lower bits of f, ties by key descending)
  void sort_range(ER* p, size_t m) {
    if (m < 2) return;
    if (m < 256) { std::sort(p, p + m, cmpF); return; }
    uint64_t mn = ~uint64_t(0), mx = 0;
    for (size_t i = 0; i < m; ++i) { mn = std::min(mn, p[i].f); mx = std::max(mx, p[i].f); }
    const uint64_t dr = mx - mn;
    if (!dr) { std::sort(p, p + m, [](const ER& x, const ER& y) { return x.k > y.k; }); return; }
    const int bl = 64 - __builtin_clzll(dr);
    const int gb = std::min(bl, 33), sh0 = bl - gb;
    auto gk = [&](const ER& x) -> uint64_t { return (x.f - mn) >> sh0; };
    if (bscr.size() < m) bscr.resize(m);
    ER* a = p;
    ER* b = bscr.data();
    size_t hist[2048];
    for (int sh = 0; sh < gb; sh += 11) {
      const int nb = 1 << std::min(11, gb - sh);
      const uint64_t msk = (uint64_t)nb - 1;
      std::memset(hist, 0, (size_t)nb * sizeof(size_t));
      for (size_t i = 0; i < m; ++i) ++hist[(gk(a[i]) >> sh) & msk];
      size_t s = 0;
      for (int x = 0; x < nb; ++x) { const size_t y = hist[x]; hist[x] = s; s += y; }
      for (size_t i = 0; i < m; ++i) b[hist[(gk(a[i]) >> sh) & msk]++] = a[i];
      std::swap(a, b);
    }
    if (a != p) std::memcpy(p, a, m * sizeof(ER));
    for (size_t i = 0; i < m;) {
      const uint64_t g = gk(p[i]);
      size_t j = i + 1;
      while (j < m && gk(p[j]) == g) ++j;
      if (j - i > 1) std::sort(p + i, p + j, cmpF);
      i = j;
    }
  }
  void sort_bucket(size_t j) {
    ER* p = Rs.data() + bk[j];
    const size_t m = bk[j + 1] - bk[j];
    if (!lperm.empty())
      for (size_t i = 0; i < m; ++i) {
        const int a = lperm[p[i].k >> 32], b = lperm[p[i].k & 0xffffffffu];
        p[i].k = a > b ? ((uint64_t)a << 32) | (uint64_t)b : ((uint64_t)b << 32) | (uint64_t)a;
      }
    sort_range(p, m);
    bk_sorted[j] = 1;
  }
  size_t bucket_input_size = 0;
  // Scatter the edges into buckets.  for_range(t, emit) calls emit(f, k) for the edges of part t (of TS),
  // in input order; [f0, f1]: the expected range of f (values outside go to the first / last bucket).
  // Fine bins: up to 16 high bits of f - f0; consecutive bins are merged into buckets of >= target edges.
  template <class ForRange>
  void bucketize(int TS, uint64_t f0, uint64_t f1, ForRange&& for_range) {
    // Keep the histogram small for short lists, especially repeated local
    // calls. Only the bucket boundaries change, never the order of values.
    const size_t entries = in_D ? (size_t)n * (n - 1) / 2 : (size_t)in_M;
    const int bits_bin = entries < 4096 ? 8 : entries < 65536 ? 12 : 16;
    const int NBIN = 1 << bits_bin;
    const uint64_t span = f1 > f0 ? f1 - f0 : 0;
    const int sb = span ? 64 - __builtin_clzll(span) : 0;
    const int shb = std::max(0, sb - bits_bin);
    auto binof = [f0, shb, NBIN](uint64_t f) -> uint32_t {
      if (f <= f0) return 0;
      const uint64_t x = (f - f0) >> shb;
      return x >= (uint64_t)NBIN ? (uint32_t)(NBIN - 1) : (uint32_t)x;
    };
    auto par = [&](auto&& fn) {
      vector<std::thread> ws;
      for (int t = 1; t < TS; ++t) ws.emplace_back(fn, t);
      fn(0);
      for (auto& x : ws) x.join();
    };
    vector<uint32_t> hist((size_t)TS * NBIN, 0);
    par([&](int t) {
      uint32_t* H = &hist[(size_t)t * NBIN];
      for_range(t, [&](uint64_t f, uint64_t) { ++H[binof(f)]; });
    });
    size_t total = 0;
    vector<size_t> tot(NBIN, 0);
    for (int x = 0; x < NBIN; ++x) {
      for (int t = 0; t < TS; ++t) tot[x] += hist[(size_t)t * NBIN + x];
      total += tot[x];
    }
    size_t target = std::max<size_t>(256, total / 2048);
    if (const char* s = std::getenv("FPH_BUCKET")) target = std::max<size_t>(1, (size_t)std::atoll(s));
    vector<uint32_t> tab(NBIN);
    bk.assign(1, 0);
    {
      size_t cur = 0;
      for (int x = 0; x < NBIN; ++x) {
        tab[x] = (uint32_t)(bk.size() - 1);
        cur += tot[x];
        if (cur >= target || x == NBIN - 1) { bk.push_back(bk.back() + cur); cur = 0; }
      }
    }
    const size_t NB = bk.size() - 1;
    // write positions per part: bucket start + the counts of the earlier parts
    vector<size_t> pos((size_t)TS * NB, 0);
    for (int t = 0; t < TS; ++t)
      for (int x = 0; x < NBIN; ++x) pos[(size_t)t * NB + tab[x]] += hist[(size_t)t * NBIN + x];
    for (size_t b = 0; b < NB; ++b) {
      size_t s = bk[b];
      for (int t = 0; t < TS; ++t) { const size_t c = pos[(size_t)t * NB + b]; pos[(size_t)t * NB + b] = s; s += c; }
    }
    bucket_input_size = total;
    // Filter-Kruskal (Osipov, Sanders & Singler): heavy edges internal to a
    // light component can be ignored. Try one cheap split before scattering
    // H0 records. If a few components remain, contract them in the tail.
    // Bucket boundaries never split a tie. The prefix size affects cost only.
    if (maxdim == 0 && total > 65536 && total > (size_t)n * 32 && !std::getenv("FPH_NOFILTER")) {
      const size_t cut = std::lower_bound(bk.begin(), bk.end(), (size_t)n * 12) - bk.begin();
      if (cut < NB && bk[cut] <= total / 3) {
        Rs.resize(bk[cut]);
        ER* dst = Rs.data();
        par([&](int t) {
          vector<size_t> p(pos.begin() + t * NB, pos.begin() + t * NB + cut);
          for_range(t, [&](uint64_t f, uint64_t k) {
            const size_t b = tab[binof(f)];
            if (b < cut) dst[p[b]++] = ER{f, k};
          });
        });
        vector<int> parent(n, -1);
        auto root = [&](int a) {
          while (parent[a] >= 0) {
            if (parent[parent[a]] >= 0) parent[a] = parent[parent[a]];
            a = parent[a];
          }
          return a;
        };
        int comps = n;
        for (const ER& e : Rs) {
          int a = root((int)(e.k >> 32)), b = root((int)(uint32_t)e.k);
          if (a == b) continue;
          if (parent[a] > parent[b]) std::swap(a, b);
          parent[a] += parent[b];
          parent[b] = a;
          if (--comps == 1) break;
        }
        if (comps <= 64) {
          bk.resize(cut + 1);
          if (comps > 1) {
            // At all later grades two light components are adjacent iff
            // their lightest crossing edge has appeared. A missing pair
            // stays missing. Keep an original edge for each such minimum.
            vector<int> id(n);
            int next = 0;
            for (int i = 0; i < n; ++i) if (parent[i] < 0) id[i] = next++;
            for (int i = 0; i < n; ++i) id[i] = id[root(i)];
            const int slots = comps * comps;
            vector<ER> mins(TS * slots, ER{~uint64_t(0), 0});
            par([&](int t) {
              ER* best = &mins[t * slots];
              for_range(t, [&](uint64_t f, uint64_t k) {
                int a = id[k >> 32], b = id[(uint32_t)k];
                if (a == b) return;
                if (a > b) std::swap(a, b);
                ER& x = best[a * comps + b];
                if (f < x.f) x = ER{f, k};
              });
            });
            for (int i = 0; i < slots; ++i) {
              ER x = mins[i];
              for (int t = 1; t < TS; ++t)
                if (mins[t * slots + i].f < x.f) x = mins[t * slots + i];
              if (x.f != ~uint64_t(0)) Rs.push_back(x);
            }
            if (bk.back() < Rs.size()) bk.push_back(Rs.size());
          }
          bk_sorted.assign(bk.size() - 1, 0);
          bucketed = true;
          return;
        }
      }
    }
    Rs.resize(total);
    advise_huge(Rs.data(), total * sizeof(ER));
    ER* R = Rs.data();
    par([&](int t) {
      size_t* P = &pos[(size_t)t * NB];
      for_range(t, [&](uint64_t f, uint64_t k) { R[P[tab[binof(f)]]++] = ER{f, k}; });
    });
    bk_sorted.assign(NB, 0);
    bucketed = true;
  }
  // buckets from the condensed distance matrix in_D (entries <= in_thr; negative values count as 0)
  void buckets_from_condensed() {
    const double* D = in_D;
    const double thr = in_thr;
    const size_t N = (size_t)n * (n - 1) / 2;
    // expected value range from a sample
    double lo = INF, hi = -INF;
    const size_t step = std::max<size_t>(1, N / 65536);
    for (size_t i = 0; i < N; i += step) {
      const double d = D[i];
      if (!(d <= thr)) continue;
      const double x = d < 0 ? 0.0 : d;
      lo = std::min(lo, x);
      hi = std::max(hi, x);
    }
    if (std::isfinite(thr)) hi = std::max(hi, thr < 0 ? 0.0 : thr);
    if (!(lo <= hi)) { lo = 0.0; hi = 0.0; }
    const int TS = N >= (1u << 20) ? std::max(1, std::min(T, 4)) : 1;
    // parts: row ranges with about N / TS entries each (row i has n - 1 - i entries)
    vector<int> rcut(TS + 1, n);
    rcut[0] = 0;
    {
      size_t acc = 0;
      int t = 1;
      for (int i = 0; i < n && t < TS; ++i) {
        acc += (size_t)(n - 1 - i);
        if (acc >= N * t / TS) rcut[t++] = i + 1;
      }
    }
    auto off = [this](int i) -> size_t { return (size_t)i * (2 * (size_t)n - (size_t)i - 1) / 2; };
    bucketize(TS, fkey(lo), fkey(hi), [&](int t, auto&& emit) {
      for (int i = rcut[t]; i < rcut[t + 1]; ++i) {
        const double* row = D + off(i) - (size_t)(i + 1);  // row[j] = D(i, j), j > i
        for (int j = i + 1; j < n; ++j) {
          const double d = row[j];
          if (d <= thr) emit(fkey(d < 0 ? 0.0 : d), ((uint64_t)(unsigned)j << 32) | (uint64_t)(unsigned)i);
        }
      }
    });
  }
  // buckets from the edge records Rs (any order; f, k set)
  void buckets_from_records() {
    vector<ER, NoInitAlloc<ER>> src;
    src.swap(Rs);
    const size_t N = src.size();
    uint64_t lo = ~uint64_t(0), hi = 0;
    for (size_t i = 0; i < N; ++i) { lo = std::min(lo, src[i].f); hi = std::max(hi, src[i].f); }
    if (!N) lo = hi = 0;
    const int TS = N >= (1u << 20) ? std::max(1, std::min(T, 4)) : 1;
    bucketize(TS, lo, hi, [&](int t, auto&& emit) {
      const size_t a = N * t / TS, b = N * (t + 1) / TS;
      for (size_t i = a; i < b; ++i) emit(src[i].f, src[i].k);
    });
  }
  // the minimum spanning forest: buckets sorted in order until the graph is connected (Kruskal), then (H_1,
  // n > 64) the vertices relabelled in depth-first order of the forest (near vertices get near labels, so
  // the bitset rows that an edge reads are local).  maxdim 0: the H_0 bars, and nothing else is needed.
  void bucket_tree(bool h0_bars) {
    const double t0 = now();
    vector<int> uf(n);
    for (int i = 0; i < n; ++i) uf[i] = i;
    auto find = [&](int x) { while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; };
    vector<int> tu, tv;
    int comps = n;
    const size_t NB = bk.size() - 1;
    size_t j = 0;
    for (; j < NB && comps > 1; ++j) {
      sort_bucket(j);
      for (size_t i = bk[j]; i < bk[j + 1]; ++i) {
        const int x = (int)(Rs[i].k >> 32), y = (int)(Rs[i].k & 0xffffffffu);
        const int a = find(x), b = find(y);
        if (a == b) continue;
        uf[a] = b;
        --comps;
        if (h0_bars) {
          const double val = fval(Rs[i].f);
          if (val > 0) { odim.push_back(0); obirth.push_back(0.0); odeath.push_back(val); }
          if (comps == 1) break;
        } else {
          tu.push_back(x);
          tv.push_back(y);
        }
      }
    }
    nb_tree = j;
    if (h0_bars) {
      for (int i = 0; i < comps; ++i) { odim.push_back(0); obirth.push_back(0.0); odeath.push_back(INF); }
    } else if (n > 64 && !std::getenv("FPH_NORELABEL")) {
      vector<int> off(n + 1, 0), adj(2 * tu.size());
      for (size_t e = 0; e < tu.size(); ++e) { ++off[tu[e] + 1]; ++off[tv[e] + 1]; }
      for (int i = 0; i < n; ++i) off[i + 1] += off[i];
      {
        vector<int> p(off.begin(), off.end() - 1);
        for (size_t e = 0; e < tu.size(); ++e) { adj[p[tu[e]]++] = tv[e]; adj[p[tv[e]]++] = tu[e]; }
      }
      vector<int> perm(n, -1), stk;
      int nxt = 0;
      for (int s = 0; s < n; ++s) {
        if (perm[s] >= 0) continue;
        stk.assign(1, s);
        while (!stk.empty()) {  // preorder
          const int x = stk.back();
          stk.pop_back();
          if (perm[x] >= 0) continue;
          perm[x] = nxt++;
          for (int t = off[x + 1] - 1; t >= off[x]; --t) if (perm[adj[t]] < 0) stk.push_back(adj[t]);
        }
      }
      if (rcm_fused(perm)) perm = rcm_records();  // (all records are still in input labels here)
      // the sorted buckets: new keys, and the ties ordered by the new keys; the others when they are consumed
      for (size_t b = 0; b < j; ++b) {
        ER* p = Rs.data() + bk[b];
        const size_t m = bk[b + 1] - bk[b];
        for (size_t i = 0; i < m; ++i) {
          const int x = perm[p[i].k >> 32], y = perm[p[i].k & 0xffffffffu];
          p[i].k = x > y ? ((uint64_t)x << 32) | (uint64_t)y : ((uint64_t)y << 32) | (uint64_t)x;
        }
        for (size_t i = 0; i < m;) {
          size_t e = i + 1;
          while (e < m && p[e].f == p[i].f) ++e;
          if (e - i > 1) std::sort(p + i, p + e, [](const ER& x, const ER& y) { return x.k > y.k; });
          i = e;
        }
      }
      lperm.swap(perm);
    }
    tb_tree = now() - t0;
  }

  // ------------------------------------------------------------ dimension d >= 1
  // app: index of the vertex of piv whose removal gives its apparent facet, or -1; yi: index of the
  // vertex of piv that is not in s
  struct Col { Simp s; Simp piv; int app; int yi; };
  struct Worker {
    vector<word> cand, nf, tmp;
    int clo[20], chi[20], nlo[20], nhi[20];  // v30: level k of cand / nf is zero outside words [lo, hi)
    // v33 (packed rows): level k of cand / nf as lists, cm[k] / nm[k] entries at k * cap
    vector<int> cq, nq;
    vector<word> cv, nv;
    int cm[20], nm[20], cap = 0;
    Loc L, Lt;
    vector<Col> cols;
    vector<double> ess;  // births of essential classes
    long long n_simp = 0, n_cleared = 0, n_app = 0;
    int g = -1;          // value group of the simplices being streamed (-1: unknown)
  };
  int cur_d = 0;
  const ClearSet* cleared = nullptr;  // non-apparent pivots of dimension d-1 (or the MST for d = 1)
  // value groups of the edges (maximal runs of one value in E): group g = E[gst[g], gst[g + 1])
  vector<size_t> gst;
  vector<double> gvl;
  void build_groups() {
    gst.clear();
    gvl.clear();
    for (size_t i = 0; i < E.size();) {
      size_t j = i + 1;
      while (j < E.size() && E[j].val == E[i].val) ++j;
      gst.push_back(i);
      gvl.push_back(E[i].val);
      i = j;
    }
    gst.push_back(E.size());
  }
  int group_of(double v) const {  // the group of value v, or -1
    auto it = std::lower_bound(gvl.begin(), gvl.end(), v);
    return (it != gvl.end() && *it == v) ? (int)(it - gvl.begin()) : -1;
  }
  inline bool is_cleared(u128 key, int g, double v) const {
    if (g < 0 && !cleared->grp.empty()) g = group_of(v);
    return cleared->has(key, g);
  }

  void leaf(Worker& W) {
    // An apparent pair (s, t) is a persistence pair with s positive, so s cannot be the death
    // simplex of a lower pair: test it first and skip the clearing tests for those columns.
    Loc& L = W.L;
    ++W.n_simp;
    max_pairs(L);
    double best;
    int y;
    if (pk) {
      const size_t o = (size_t)(L.k - 1) * W.cap;
      y = earliest_cofacet_list(L, &W.nq[o], &W.nv[o], W.nm[L.k - 1], best);
    } else {
      const word* nb = &W.nf[(size_t)(L.k - 1) * GW];
      y = earliest_cofacet(L, nb, W.nlo[L.k - 1], W.nhi[L.k - 1], best);
    }
    if (y >= 0 && best == L.val && latest_facet(L, y)) { ++W.n_app; return; }
    if (cur_d >= 2 && apparent_facet_index(L, W.tmp.data()) >= 0) { ++W.n_cleared; return; }
    u128 key = pack(L.vs, L.k);
    if (is_cleared(key, W.g, L.val)) { ++W.n_cleared; return; }
    if (y < 0) { W.ess.push_back(L.val); return; }
    // is the pivot t = s u {y} itself the cofacet of an apparent pair?  (pure function of t:
    // computed here in parallel instead of in the sequential reduction)
    Loc& Lt = W.Lt;
    Lt.k = L.k + 1;
    Lt.val = best;
    int m = 0;
    bool placed = false;
    int pos = 0;
    for (int i = 0; i < L.k; ++i) {
      if (!placed && y > L.vs[i]) { pos = m; Lt.vs[m++] = y; placed = true; }
      Lt.vs[m++] = L.vs[i];
    }
    if (!placed) { pos = m; Lt.vs[m++] = y; }
    for (int i = 0, a = 0; i < Lt.k; ++i) {  // pair values: copy from L, new row for y
      if (i == pos) continue;
      for (int j = i + 1, b = a + 1; j < Lt.k; ++j) {
        if (j == pos) continue;
        Lt.P[i][j] = Lt.P[j][i] = L.P[a][b];
        ++b;
      }
      Lt.P[i][pos] = Lt.P[pos][i] = wt(Lt.vs[i], y);
      ++a;
    }
    max_pairs(Lt);
    int app = apparent_facet_index(Lt, W.tmp.data());
    W.cols.push_back({{L.val, key}, {best, pack(Lt.vs, Lt.k)}, app, pos});
  }
  void rec(Worker& W, int k) {  // clique L.vs[0..k-1]; candidates (smaller vertices) at level k-1
    Loc& L = W.L;
    if (k == cur_d + 1) {
      L.k = k;
      leaf(W);
      return;
    }
    const word* cand = &W.cand[(size_t)(k - 1) * GW];
    const word* nf = &W.nf[(size_t)(k - 1) * GW];
    word* nc = &W.cand[(size_t)k * GW];
    word* nn = &W.nf[(size_t)k * GW];
    const double val0 = L.val;
    const int clo = W.clo[k - 1], chi = W.chi[k - 1], nlo = W.nlo[k - 1], nhi = W.nhi[k - 1];
    for (int q = chi - 1; q >= clo; --q) {
      word w = cand[q];
      while (w) {
        int b = 63 - __builtin_clzll(w);
        w &= ~(word(1) << b);
        int y = q * 64 + b;
        double nv = val0;
        for (int i = 0; i < k; ++i) { double x = wt(L.vs[i], y); L.P[i][k] = L.P[k][i] = x; nv = std::max(nv, x); }
        const word* ry = row(y);
        bool any = (k + 1 == cur_d + 1);
        const int lo2 = std::max(clo, wlo[y]), hi2 = std::min(q + 1, whi[y]);
        for (int t = lo2; t < hi2; ++t) {
          word lm = (t < q) ? ~word(0) : ((word(1) << b) - 1);
          nc[t] = cand[t] & ry[t] & lm;
          any |= nc[t] != 0;
        }
        if (!any) continue;
        W.clo[k] = lo2;
        W.chi[k] = std::max(lo2, hi2);
        const int lo3 = std::max(nlo, wlo[y]), hi3 = std::min(nhi, whi[y]);
        for (int t = lo3; t < hi3; ++t) nn[t] = nf[t] & ry[t];
        W.nlo[k] = lo3;
        W.nhi[k] = std::max(lo3, hi3);
        L.vs[k] = y;
        L.val = nv;
        rec(W, k + 1);
        L.val = val0;
      }
    }
  }
  void top_vertex(Worker& W, int x) {
    Loc& L = W.L;
    L.vs[0] = x;
    L.val = 0.0;
    const word* r = row(x);
    word* c0 = &W.cand[0];
    word* n0 = &W.nf[0];
    bool any = false;
    const int lo = wlo[x], hi = whi[x], chi = std::min(hi, (x >> 6) + 1);  // candidates: the neighbours below x
    for (int q = lo; q < chi; ++q) {
      word lm = (q < (x >> 6)) ? ~word(0) : ((word(1) << (x & 63)) - 1);
      c0[q] = r[q] & lm;
      any |= c0[q] != 0;
    }
    for (int q = lo; q < hi; ++q) n0[q] = r[q];
    W.clo[0] = lo; W.chi[0] = std::max(lo, chi);
    W.nlo[0] = lo; W.nhi[0] = hi;
    if (any) rec(W, 1);
  }
  // v33: rec and top_vertex for packed rows (levels as lists; the same simplices in the same order)
  void alloc_lists(Worker& W, int levels) const {
    W.cap = pmax + 1;
    W.cq.assign((size_t)levels * W.cap, 0);
    W.nq.assign((size_t)levels * W.cap, 0);
    W.cv.assign((size_t)levels * W.cap, 0);
    W.nv.assign((size_t)levels * W.cap, 0);
  }
  void rec_p(Worker& W, int k) {
    Loc& L = W.L;
    if (k == cur_d + 1) {
      L.k = k;
      leaf(W);
      return;
    }
    const size_t o = (size_t)(k - 1) * W.cap, o2 = (size_t)k * W.cap;
    const int* cq = &W.cq[o];
    const word* cv = &W.cv[o];
    const int* fq = &W.nq[o];
    const word* fv = &W.nv[o];
    int* ncq = &W.cq[o2];
    word* ncv = &W.cv[o2];
    int* nnq = &W.nq[o2];
    word* nnv = &W.nv[o2];
    const int cm = W.cm[k - 1], fm = W.nm[k - 1];
    const word* Ad = A.data();
    const double val0 = L.val;
    for (int i = cm - 1; i >= 0; --i) {
      const int q = cq[i];
      word w = cv[i];
      while (w) {
        const int b = 63 - __builtin_clzll(w);
        w &= ~(word(1) << b);
        const int y = q * 64 + b;
        double nv = val0;
        for (int j = 0; j < k; ++j) { double x = wt(L.vs[j], y); L.P[j][k] = L.P[k][j] = x; nv = std::max(nv, x); }
        bool any = (k + 1 == cur_d + 1);
        int m2 = 0;
        PCur cy = pcur(y);
        for (int j = 0; j <= i; ++j) {  // candidates below y: cand & row(y)
          const long long p = cy.at(cq[j]);
          if (p < 0) continue;
          const word lm = (j < i) ? ~word(0) : ((word(1) << b) - 1);
          const word c = cv[j] & Ad[p] & lm;
          if (c) { ncq[m2] = cq[j]; ncv[m2] = c; ++m2; }
        }
        any |= m2 > 0;
        if (!any) continue;
        W.cm[k] = m2;
        int m3 = 0;
        PCur fy = pcur(y);
        for (int j = 0; j < fm; ++j) {
          const long long p = fy.at(fq[j]);
          if (p < 0) continue;
          const word c = fv[j] & Ad[p];
          if (c) { nnq[m3] = fq[j]; nnv[m3] = c; ++m3; }
        }
        W.nm[k] = m3;
        L.vs[k] = y;
        L.val = nv;
        rec_p(W, k + 1);
        L.val = val0;
      }
    }
  }
  void top_vertex_p(Worker& W, int x) {
    Loc& L = W.L;
    L.vs[0] = x;
    L.val = 0.0;
    const int xw = x >> 6;
    int mc = 0, mf = 0;
    for (long long i = ppb[x], e = ppb[x + 1] - 1; i < e; ++i) {
      const int q = pwid[i];
      const word r = A[(size_t)i];
      W.nq[mf] = q;
      W.nv[mf] = r;
      ++mf;
      if (q > xw) continue;
      const word c = r & ((q < xw) ? ~word(0) : ((word(1) << (x & 63)) - 1));  // candidates: the neighbours below x
      if (c) { W.cq[mc] = q; W.cv[mc] = c; ++mc; }
    }
    W.cm[0] = mc;
    W.nm[0] = mf;
    if (mc) rec_p(W, 1);
  }

  // ------------------------------------------------------------ streaming by latest edge
  // Every d-simplex (d >= 2) is e u S for its latest edge e = (a, b) in order F and a clique S of d - 1
  // vertices of L(e) (common neighbours of a and b by edges before e), all edges of S before e.  The
  // edges are swept in order F with the graph of the earlier edges in bitset rows (each worker keeps
  // its own copy and catches up), and S is built in increasing vertex order: Z(S) = L(e) & rows of S.
  // When e is the only edge of its value (no ties), the simplices of value v(e) around e are exactly
  // these, and a cofacet e u S u {y} has value v(e) iff y is in Z(S).  Then, with x = max S:
  //   * the earliest cofacet of e u S is e u S u {max Z(S)} (largest key among the zero cofacets), and
  //     e u S is its latest facet iff max Z(S) > x: a zero apparent pair, as a column (S has children);
  //   * the latest zero facet of e u S is e u (S - x), whose earliest cofacet is e u S iff
  //     x = max Z(S - x): a zero apparent pair, as a cofacet (S is the last child of its parent);
  // so the two apparent tests are bit tests, with no edge values.  Ties use the general local tests.
  struct EWorker {
    vector<word> C, U;  // children and their union of lower neighbours (leaf level)
    vector<word> G;     // rows of the graph of the edges before the current one
    size_t pos = 0;     // edges [0, pos) are in G
    vector<word> Z;     // (d) levels of zero sets
    int zlo[20], zhi[20];  // v30: level k of Z is zero outside words [zlo[k], zhi[k])
    int S[18];          // current clique S, increasing: S[0..ns)
    int ns = 0;
    Worker W;           // general tests (ties, pivots of value above v)
    // v33 (packed rows): level k of Z as a list (zm[k] entries at k * cap); es_parent's D and R (one list)
    vector<int> zq, dq;
    vector<word> zv, dv, rv;
    int zm[20], cap = 0;
  };
  void alloc_elists(EWorker& X, int d) const {
    X.cap = pmax + 1;
    X.zq.assign((size_t)(d + 2) * X.cap, 0);
    X.zv.assign((size_t)(d + 2) * X.cap, 0);
    X.dq.assign(X.cap, 0);
    X.dv.assign(X.cap, 0);
    X.rv.assign(X.cap, 0);
    alloc_lists(X.W, d + 2);
  }
  // (v30: Zs is zero outside words [zsl, zsh), Zp outside [zpl, zph))
  template <int GWT>
  void es_leaf(EWorker& X, int d, int a, int b, double v, const word* Zs, int zsl_, int zsh_, const word* Zp, int zpl_,
               int zph_, bool tie) {
    const int zsl = GWT > 0 ? 0 : zsl_, zsh = GWT > 0 ? GWT : zsh_, zpl = GWT > 0 ? 0 : zpl_, zph = GWT > 0 ? GWT : zph_;
    Worker& W = X.W;
    const int x = X.S[X.ns - 1];
    int vs[17], m = 0;
    {  // vertices of e u S in decreasing order
      int i = X.ns - 1;
      bool pa = false, pb = false;
      while (i >= 0 || !pa || !pb) {
        int c = i >= 0 ? X.S[i] : -1;
        if (!pa && a > c) { vs[m++] = a; pa = true; continue; }
        if (!pb && pa && b > c) { vs[m++] = b; pb = true; continue; }
        vs[m++] = c;
        --i;
      }
    }
    if (tie) {  // general local tests on the full graph (the caller made no test)
      Loc& L = W.L;
      L.k = m;
      L.val = v;
      for (int i = 0; i < m; ++i) L.vs[i] = vs[i];
      fill_pairs(L);
      word* nb = &W.nf[(size_t)(m - 1) * GW];
      int lo = 0, hi = GWT > 0 ? GWT : GW;
      if (GWT == 0) for (int i = 0; i < m; ++i) meet(vs[i], lo, hi);
      const word* r0 = row(vs[0]);
      for (int q = lo; q < hi; ++q) nb[q] = r0[q];
      for (int i = 1; i < m; ++i) { const word* r = row(vs[i]); for (int q = lo; q < hi; ++q) nb[q] &= r[q]; }
      W.nlo[m - 1] = lo;
      W.nhi[m - 1] = std::max(lo, hi);
      leaf(W);
      return;
    }
    // (no tie: the caller found that e u S has no child and is not the last child of its parent)
    const u128 key = pack(vs, m);
    if (is_cleared(key, W.g, v)) { ++W.n_cleared; return; }
    int y = -1;
    for (int q = std::min(x >> 6, zsh - 1); q >= zsl && y < 0; --q)
      if (Zs[q]) y = q * 64 + 63 - __builtin_clzll(Zs[q]);
    if (y >= 0) {  // pivot of value v: e u S u {y}, y < x
      int py = 0, px = 0;  // positions of y and x in the pivot (y < x)
      while (py < m && vs[py] > y) ++py;
      while (vs[px] != x) ++px;
      // is the pivot the cofacet of a zero apparent pair?  its latest zero facet removes x; that facet
      // e u (S - x) u {y} has zero set Z(S - x) & row(y), and the pivot is its earliest cofacet iff x
      // is the largest element of that set
      int app = -1;
      {
        const word* ry = GWT > 0 ? &X.G[(size_t)y * GWT] : &X.G[(size_t)rbase(y)];
        bool any = false;
        const int xw = x >> 6;
        int lo = zpl, hi = zph;
        if (GWT == 0) meet(y, lo, hi);
        if (xw >= lo && xw < hi) any = (Zp[xw] & ry[xw] & ((x & 63) == 63 ? 0 : ~((word(2) << (x & 63)) - 1))) != 0;
        for (int q = std::max(xw + 1, lo); q < hi && !any; ++q) any = (Zp[q] & ry[q]) != 0;
        if (!any) app = px;
      }
      W.cols.push_back({{v, key}, {v, ins_field(key, py, y)}, app, py});
      return;
    }
    // no cofacet of value v: the earliest one has a larger value (general, on the full graph)
    Loc& L = W.L;
    L.k = m;
    L.val = v;
    for (int i = 0; i < m; ++i) L.vs[i] = vs[i];
    fill_pairs(L);
    max_pairs(L);
    word* nb = &W.nf[(size_t)(m - 1) * GW];
    int lo = 0, hi = GWT > 0 ? GWT : GW;
    if (GWT == 0) for (int i = 0; i < m; ++i) meet(vs[i], lo, hi);
    const word* r0 = row(vs[0]);
    for (int q = lo; q < hi; ++q) nb[q] = r0[q];
    for (int i = 1; i < m; ++i) { const word* r = row(vs[i]); for (int q = lo; q < hi; ++q) nb[q] &= r[q]; }
    double best;
    const int yy = earliest_cofacet(L, nb, lo, hi, best);
    if (yy < 0) { W.ess.push_back(v); return; }
    Loc& Lt = W.Lt;
    Lt.k = m + 1;
    Lt.val = best;
    int pyy = -1;
    {
      int mt = 0;
      bool placed = false;
      for (int i = 0; i < m; ++i) {
        if (!placed && yy > vs[i]) { pyy = mt; Lt.vs[mt++] = yy; placed = true; }
        Lt.vs[mt++] = vs[i];
      }
      if (!placed) { pyy = mt; Lt.vs[mt++] = yy; }
    }
    fill_pairs(Lt);
    max_pairs(Lt);
    const int app = apparent_facet_index(Lt, W.tmp.data());
    W.cols.push_back({{v, key}, {best, pack(Lt.vs, Lt.k)}, app, pyy});
  }
  // S (X.S[0..ns), Z(S) = Zs) is a parent of d-simplices (no ties): its children D = Z(S) above lo.  A
  // child y is apparent as a column iff Z(S + y) has an element above y, i.e. iff y is a lower neighbour
  // of some z in D; the largest child (never apparent) is paired with its parent.  The lower neighbours
  // of the elements of D are struck from the undecided set R from the top down, until no element of R
  // lies below the next z (dense neighbourhoods: one or two rows); what is left of R are the columns.
  // (v30: Zs is zero outside words [zsl, zsh); D and R live on [max(lo / 64, zsl), zsh).  GWT > 0: full rows of
  // GWT words (dense_rows), constant bounds)
  template <int GWT>
  __attribute__((noinline)) void es_parent(EWorker& X, int d, int a, int b, double v, const word* Zs, int zsl_, int zsh_,
                                           int lo, word* Zn) {
    const int zsl = GWT > 0 ? 0 : zsl_, zsh = GWT > 0 ? GWT : zsh_;
    const int lw = lo >> 6;
    const int dl = std::max(lw, zsl), dh = zsh;
    word* D = X.C.data();
    word* R = X.U.data();
    int cnt = 0, ymax = -1;
    for (int q = dl; q < dh; ++q) {
      word w = Zs[q];
      if (q == lw) w &= ~((word(1) << (lo & 63)) - 1);
      D[q] = w;
      R[q] = w;
      if (w) { cnt += __builtin_popcountll(w); ymax = q * 64 + 63 - __builtin_clzll(w); }
    }
    if (!cnt) return;
    Worker& W = X.W;
    W.n_simp += cnt;
    ++W.n_cleared;  // the last child
    if (cnt == 1) return;
    const word* G = X.G.data();
    auto grow = [&](int z) -> const word* { return GWT > 0 ? G + (size_t)z * GWT : G + rbase(z); };
    R[ymax >> 6] &= ~(word(1) << (ymax & 63));
    int z = ymax;
    while (true) {
      const int zw = z >> 6;
      const word* rz = grow(z);
      const int wl = GWT > 0 ? 0 : wlo[z], wh = GWT > 0 ? GWT : whi[z];
      for (int t = std::max(dl, wl), te = std::min(zw, wh); t < te; ++t) R[t] &= ~rz[t];
      const word below = (word(1) << (z & 63)) - 1;
      if (zw >= wl && zw < wh) R[zw] &= ~(rz[zw] & below);
      int z2 = -1;  // the next element of D below z
      {
        word w = D[zw] & below;
        if (w) z2 = zw * 64 + 63 - __builtin_clzll(w);
        else
          for (int t = zw - 1; t >= dl; --t)
            if (D[t]) { z2 = t * 64 + 63 - __builtin_clzll(D[t]); break; }
      }
      if (z2 < 0) break;
      const int z2w = z2 >> 6;
      bool any = (R[z2w] & ((word(1) << (z2 & 63)) - 1)) != 0;  // undecided elements below z2
      for (int t = dl; t < z2w && !any; ++t) any = R[t] != 0;
      if (!any) break;
      z = z2;
    }
    int na = 0;
    for (int q = dl; q < dh; ++q) na += __builtin_popcountll(R[q]);
    W.n_app += cnt - 1 - na;
    if (!na) return;
    for (int q = dl; q < dh; ++q) {
      word w = R[q];
      while (w) {
        const int bt = __builtin_ctzll(w);
        w &= w - 1;
        const int y = q * 64 + bt;
        const word* ry = grow(y);
        int zl = zsl, zh = zsh;
        if (GWT == 0) {
          meet(y, zl, zh);
          zh = std::max(zl, zh);
        }
        for (int t = zl; t < zh; ++t) Zn[t] = Zs[t] & ry[t];
        X.S[X.ns++] = y;
        es_leaf<GWT>(X, d, a, b, v, Zn, zl, zh, Zs, zsl, zsh, false);
        --X.ns;
      }
    }
  }
  template <int GWT>
  void es_rec_t(EWorker& X, int d, int a, int b, double v, int k, bool tie) {
    // S has k vertices (k < d - 1); Z level k holds Z(S).  Children S + y, y in Z(S), y > max S
    const word* Zs = &X.Z[(size_t)k * GW];
    word* Zn = &X.Z[(size_t)(k + 1) * GW];
    const int zsl = GWT > 0 ? 0 : X.zlo[k], zsh = GWT > 0 ? GWT : X.zhi[k];
    const int lo = X.ns ? X.S[X.ns - 1] + 1 : 0;
    const int lw = lo >> 6;
    const bool leaves = (k + 1 == d - 1);
    if (leaves && !tie) { es_parent<GWT>(X, d, a, b, v, Zs, zsl, zsh, lo, Zn); return; }
    const bool lpar = (k + 2 == d - 1) && !tie;  // the children are the parents of the d-simplices
    word* Zn2 = lpar ? &X.Z[(size_t)(k + 2) * GW] : nullptr;
    const word* G = X.G.data();
    for (int q = std::max(lw, zsl); q < zsh; ++q) {
      word w = Zs[q];
      if (q == lw) w &= ~((word(1) << (lo & 63)) - 1);
      while (w) {
        const int bt = __builtin_ctzll(w);
        w &= w - 1;
        const int y = q * 64 + bt;
        const word* ry = GWT > 0 ? G + (size_t)y * GWT : G + rbase(y);
        int zl = zsl, zh = zsh;
        if (GWT == 0) {
          meet(y, zl, zh);
          zh = std::max(zl, zh);
        }
        for (int t = zl; t < zh; ++t) Zn[t] = Zs[t] & ry[t];
        if (GWT == 0) {
          X.zlo[k + 1] = zl;
          X.zhi[k + 1] = zh;
        }
        const bool qin = GWT > 0 || (q >= zl && q < zh);
        if (lpar) {  // S + y is a parent of d-simplices: D = Z(S + y) above y
          int cnt = qin ? __builtin_popcountll(Zn[q] & ~((word(2) << bt) - 1)) : 0;
          for (int t = std::max(q + 1, zl); t < zh; ++t) cnt += __builtin_popcountll(Zn[t]);
          if (cnt <= 1) {  // none, or only the last child (paired with its parent)
            X.W.n_simp += cnt;
            X.W.n_cleared += cnt;
            continue;
          }
        } else if (!leaves) {  // skip a child without children (nothing in Z(S + y) above y)
          bool any = qin && (Zn[q] & ~((word(2) << bt) - 1)) != 0;
          for (int t = std::max(q + 1, zl); t < zh && !any; ++t) any = Zn[t] != 0;
          if (!any) continue;
        }
        X.S[X.ns++] = y;
        if (leaves) es_leaf<GWT>(X, d, a, b, v, Zn, zl, zh, Zs, zsl, zsh, tie);  // ties: general tests in es_leaf
        else if (lpar) es_parent<GWT>(X, d, a, b, v, Zn, zl, zh, y + 1, Zn2);
        else es_rec_t<GWT>(X, d, a, b, v, k + 1, tie);
        --X.ns;
      }
    }
  }
  void es_rec(EWorker& X, int d, int a, int b, double v, int k, bool tie) {
    if (pk) { es_rec_p(X, d, a, b, v, k, tie); return; }
    switch (dense_rows ? GW : 0) {
      case 1: es_rec_t<1>(X, d, a, b, v, k, tie); break;
      case 2: es_rec_t<2>(X, d, a, b, v, k, tie); break;
      case 3: es_rec_t<3>(X, d, a, b, v, k, tie); break;
      case 4: es_rec_t<4>(X, d, a, b, v, k, tie); break;
      default: es_rec_t<0>(X, d, a, b, v, k, tie); break;
    }
  }
  // ---- v33: the streaming recursion for packed rows.  Level k of Z is a list of nonzero words (X.zq / X.zv at
  // k * cap, X.zm[k] entries); the graph rows X.G share the packed index.  Same tests, same order as es_rec_t.
  // Zn = Zs & row(y) of the graph so far, into level s1
  inline int es_and_p(EWorker& X, int s, int s1, int y) const {
    const int cap = X.cap;
    const int* zsq = &X.zq[(size_t)s * cap];
    const word* zsv = &X.zv[(size_t)s * cap];
    int* znq = &X.zq[(size_t)s1 * cap];
    word* znv = &X.zv[(size_t)s1 * cap];
    const word* G = X.G.data();
    int m2 = 0;
    PCur cy = pcur(y);
    for (int j = 0, zsm = X.zm[s]; j < zsm; ++j) {
      const long long p = cy.at(zsq[j]);
      if (p < 0) continue;
      const word c = zsv[j] & G[p];
      if (c) { znq[m2] = zsq[j]; znv[m2] = c; ++m2; }
    }
    X.zm[s1] = m2;
    return m2;
  }
  // e u S is a d-simplex (S = X.S[0..ns), Z(S) at level s, Z(S - x) at level sp); see es_leaf
  void es_leaf_p(EWorker& X, int d, int a, int b, double v, int s, int sp, bool tie) {
    (void)d;
    Worker& W = X.W;
    const int x = X.S[X.ns - 1];
    int vs[17], m = 0;
    {  // vertices of e u S in decreasing order
      int i = X.ns - 1;
      bool pa = false, pb = false;
      while (i >= 0 || !pa || !pb) {
        int c = i >= 0 ? X.S[i] : -1;
        if (!pa && a > c) { vs[m++] = a; pa = true; continue; }
        if (!pb && pa && b > c) { vs[m++] = b; pb = true; continue; }
        vs[m++] = c;
        --i;
      }
    }
    if (tie) {  // general local tests on the full graph
      Loc& L = W.L;
      L.k = m;
      L.val = v;
      for (int i = 0; i < m; ++i) L.vs[i] = vs[i];
      fill_pairs(L);
      const size_t o = (size_t)(m - 1) * W.cap;
      int* nq = &W.nq[o];
      word* nv = &W.nv[o];
      int c = 0;
      pand<true>(A.data(), 1, vs, m, 0, GW, [&](int q, word w) -> bool { nq[c] = q; nv[c] = w; ++c; return false; });
      W.nm[m - 1] = c;
      leaf(W);
      return;
    }
    const u128 key = pack(vs, m);
    if (is_cleared(key, W.g, v)) { ++W.n_cleared; return; }
    const int cap = X.cap, xw = x >> 6;
    int y = -1;
    {
      const int* zsq = &X.zq[(size_t)s * cap];
      const word* zsv = &X.zv[(size_t)s * cap];
      for (int i = X.zm[s] - 1; i >= 0; --i)
        if (zsq[i] <= xw) { y = zsq[i] * 64 + 63 - __builtin_clzll(zsv[i]); break; }
    }
    if (y >= 0) {  // pivot of value v: e u S u {y}, y < x
      int py = 0, px = 0;
      while (py < m && vs[py] > y) ++py;
      while (vs[px] != x) ++px;
      int app = -1;
      {  // is x the largest element of Z(S - x) & row(y)?
        const int* zpq = &X.zq[(size_t)sp * cap];
        const word* zpv = &X.zv[(size_t)sp * cap];
        const word* G = X.G.data();
        bool any = false;
        PCurD cy = pcurd(y);
        for (int i = X.zm[sp] - 1; i >= 0 && !any; --i) {
          const int q = zpq[i];
          if (q < xw) break;
          const long long p = cy.at(q);
          if (p < 0) continue;
          word w = zpv[i] & G[p];
          if (q == xw) w &= (x & 63) == 63 ? 0 : ~((word(2) << (x & 63)) - 1);
          any = w != 0;
        }
        if (!any) app = px;
      }
      W.cols.push_back({{v, key}, {v, ins_field(key, py, y)}, app, py});
      return;
    }
    // no cofacet of value v: the earliest one has a larger value (general, on the full graph)
    Loc& L = W.L;
    L.k = m;
    L.val = v;
    for (int i = 0; i < m; ++i) L.vs[i] = vs[i];
    fill_pairs(L);
    max_pairs(L);
    double best;
    const int yy = earliest_cofacet_rows(L, best);
    if (yy < 0) { W.ess.push_back(v); return; }
    Loc& Lt = W.Lt;
    Lt.k = m + 1;
    Lt.val = best;
    int pyy = -1;
    {
      int mt = 0;
      bool placed = false;
      for (int i = 0; i < m; ++i) {
        if (!placed && yy > vs[i]) { pyy = mt; Lt.vs[mt++] = yy; placed = true; }
        Lt.vs[mt++] = vs[i];
      }
      if (!placed) { pyy = mt; Lt.vs[mt++] = yy; }
    }
    fill_pairs(Lt);
    max_pairs(Lt);
    const int app = apparent_facet_index(Lt, W.tmp.data());
    W.cols.push_back({{v, key}, {best, pack(Lt.vs, Lt.k)}, app, pyy});
  }
  // S is a parent of d-simplices: its children D = Z(S) (level s) above lo; see es_parent
  void es_parent_p(EWorker& X, int d, int a, int b, double v, int s, int lo) {
    const int cap = X.cap;
    const int* zsq = &X.zq[(size_t)s * cap];
    const word* zsv = &X.zv[(size_t)s * cap];
    const int zsm = X.zm[s];
    const int lw = lo >> 6;
    int* dq = X.dq.data();
    word* dv = X.dv.data();
    word* R = X.rv.data();
    int nd = 0, cnt = 0, ymax = -1;
    for (int i = 0; i < zsm; ++i) {
      const int q = zsq[i];
      if (q < lw) continue;
      word w = zsv[i];
      if (q == lw) w &= ~((word(1) << (lo & 63)) - 1);
      if (!w) continue;
      dq[nd] = q;
      dv[nd] = w;
      R[nd] = w;
      ++nd;
      cnt += __builtin_popcountll(w);
      ymax = q * 64 + 63 - __builtin_clzll(w);
    }
    if (!cnt) return;
    Worker& W = X.W;
    W.n_simp += cnt;
    ++W.n_cleared;  // the last child
    if (cnt == 1) return;
    const word* G = X.G.data();
    R[nd - 1] &= ~(word(1) << (ymax & 63));
    int z = ymax, iz = nd - 1;
    while (true) {
      const int zw = z >> 6;
      PCur cz = pcur(z);
      for (int j = 0; j < iz; ++j) {  // the lower neighbours of z struck from R
        if (!R[j]) continue;
        const long long p = cz.at(dq[j]);
        if (p >= 0) R[j] &= ~G[p];
      }
      const word below = (word(1) << (z & 63)) - 1;
      {
        const long long p = cz.at(zw);
        if (p >= 0) R[iz] &= ~(G[p] & below);
      }
      int z2 = -1, iz2 = -1;  // the next element of D below z
      if (dv[iz] & below) { iz2 = iz; z2 = zw * 64 + 63 - __builtin_clzll(dv[iz] & below); }
      else if (iz > 0) { iz2 = iz - 1; z2 = dq[iz2] * 64 + 63 - __builtin_clzll(dv[iz2]); }
      if (z2 < 0) break;
      bool any = (R[iz2] & ((word(1) << (z2 & 63)) - 1)) != 0;  // undecided elements below z2
      for (int j = 0; j < iz2 && !any; ++j) any = R[j] != 0;
      if (!any) break;
      z = z2;
      iz = iz2;
    }
    int na = 0;
    for (int j = 0; j < nd; ++j) na += __builtin_popcountll(R[j]);
    W.n_app += cnt - 1 - na;
    if (!na) return;
    for (int j = 0; j < nd; ++j) {
      word w = R[j];
      while (w) {
        const int bt = __builtin_ctzll(w);
        w &= w - 1;
        const int y = dq[j] * 64 + bt;
        es_and_p(X, s, s + 1, y);
        X.S[X.ns++] = y;
        es_leaf_p(X, d, a, b, v, s + 1, s, false);
        --X.ns;
      }
    }
  }
  // the graph rows of X catch up to edge i (edges ea / eb in order F), then the simplices whose latest edge it is
  __attribute__((noinline)) void es_edge_p(EWorker& X, const int* ea, const int* eb, size_t i, int d, double v, bool tie) {
    while (X.pos < i) {
      const int p = ea[X.pos], q = eb[X.pos];
      X.G[(size_t)spos(p, q >> 6)] |= word(1) << (q & 63);
      X.G[(size_t)spos(q, p >> 6)] |= word(1) << (p & 63);
      ++X.pos;
    }
    const int ab[2] = {ea[i], eb[i]};
    int m0 = 0;
    pand<true>(X.G.data(), 1, ab, 2, 0, GW, [&](int q, word w) -> bool { X.zq[m0] = q; X.zv[m0] = w; ++m0; return false; });
    if (!m0) return;  // no simplex of dimension >= 2 has e as its latest edge
    X.zm[0] = m0;
    X.ns = 0;
    es_rec_p(X, d, ab[0], ab[1], v, 0, tie);
  }
  void es_rec_p(EWorker& X, int d, int a, int b, double v, int k, bool tie) {
    // S has k vertices (k < d - 1); level k holds Z(S).  Children S + y, y in Z(S), y > max S
    const int cap = X.cap;
    const int* zsq = &X.zq[(size_t)k * cap];
    const word* zsv = &X.zv[(size_t)k * cap];
    const int zsm = X.zm[k];
    const int lo = X.ns ? X.S[X.ns - 1] + 1 : 0;
    const int lw = lo >> 6;
    const bool leaves = (k + 1 == d - 1);
    if (leaves && !tie) { es_parent_p(X, d, a, b, v, k, lo); return; }
    const bool lpar = (k + 2 == d - 1) && !tie;  // the children are the parents of the d-simplices
    const int* znq = &X.zq[(size_t)(k + 1) * cap];
    const word* znv = &X.zv[(size_t)(k + 1) * cap];
    for (int i = 0; i < zsm; ++i) {
      const int q = zsq[i];
      if (q < lw) continue;
      word w = zsv[i];
      if (q == lw) w &= ~((word(1) << (lo & 63)) - 1);
      while (w) {
        const int bt = __builtin_ctzll(w);
        w &= w - 1;
        const int y = q * 64 + bt;
        const int m2 = es_and_p(X, k, k + 1, y);
        const word above = ~((word(2) << bt) - 1);  // (bits of word q above y)
        if (lpar) {  // S + y is a parent of d-simplices: D = Z(S + y) above y
          int cnt = 0;
          for (int j = m2 - 1; j >= 0 && znq[j] >= q; --j) cnt += __builtin_popcountll(znq[j] == q ? (znv[j] & above) : znv[j]);
          if (cnt <= 1) {  // none, or only the last child (paired with its parent)
            X.W.n_simp += cnt;
            X.W.n_cleared += cnt;
            continue;
          }
        } else if (!leaves) {  // skip a child without children (nothing in Z(S + y) above y)
          bool any = false;
          for (int j = m2 - 1; j >= 0 && znq[j] >= q && !any; --j) any = (znq[j] == q ? (znv[j] & above) : znv[j]) != 0;
          if (!any) continue;
        }
        X.S[X.ns++] = y;
        if (leaves) es_leaf_p(X, d, a, b, v, k + 1, k, tie);  // ties: general tests in es_leaf_p
        else if (lpar) es_parent_p(X, d, a, b, v, k + 1, y + 1);
        else es_rec_p(X, d, a, b, v, k + 1, tie);
        --X.ns;
      }
    }
  }
  void stream_edges(int d, vector<Worker>& ws) {
    const size_t NE = E.size();
    vector<char> tie(NE, 0);  // the edge shares its value with another edge
    for (size_t i = 0; i < NE;) {
      size_t j = i + 1;
      while (j < NE && E[j].val == E[i].val) ++j;
      if (j - i > 1) for (size_t k = i; k < j; ++k) tie[k] = 1;
      i = j;
    }
    vector<int> ea(NE), eb(NE);
    for (size_t i = 0; i < NE; ++i) { int vs[2]; unpack(E[i].key, 2, vs); ea[i] = vs[0]; eb[i] = vs[1]; }
    std::atomic<size_t> next{0};
    const size_t CH = 64;
    auto work = [&](int t) {
      EWorker X;
      init_rows(X.G, 1, ~word(0));
      if (pk) alloc_elists(X, d);
      else {
        X.Z.assign((size_t)(d + 1) * GW, 0);
        X.C.assign(GW, 0);
        X.U.assign(GW, 0);
        X.W.cand.assign((size_t)(d + 2) * GW, 0);
        X.W.nf.assign((size_t)(d + 2) * GW, 0);
      }
      X.W.tmp.assign(GW, 0);
      while (true) {
        const size_t c0 = next.fetch_add(CH);
        if (c0 >= NE) break;
        const size_t c1 = std::min(NE, c0 + CH);
        for (size_t i = c0; i < c1; ++i) {
          if (pk) { es_edge_p(X, ea.data(), eb.data(), i, d, E[i].val, tie[i]); continue; }  // v33
          while (X.pos < i) {
            const int p = ea[X.pos], q = eb[X.pos];
            X.G[(size_t)(rbase(p) + (q >> 6))] |= word(1) << (q & 63);
            X.G[(size_t)(rbase(q) + (p >> 6))] |= word(1) << (p & 63);
            ++X.pos;
          }
          const int a = ea[i], b = eb[i];
          const word* ra = &X.G[(size_t)rbase(a)];
          const word* rb = &X.G[(size_t)rbase(b)];
          word* Z0 = &X.Z[0];
          bool any = false;
          int zl = 0, zh = GW;
          meet(a, zl, zh);
          meet(b, zl, zh);
          for (int q = zl; q < zh; ++q) { Z0[q] = ra[q] & rb[q]; any |= Z0[q] != 0; }
          if (!any) continue;  // no simplex of dimension >= 2 has e as its latest edge
          X.zlo[0] = zl;
          X.zhi[0] = zh;
          X.ns = 0;
          es_rec(X, d, a, b, E[i].val, 0, tie[i]);
        }
      }
      Worker& W = ws[t];
      W.cols.swap(X.W.cols);
      W.ess.swap(X.W.ess);
      W.n_simp = X.W.n_simp;
      W.n_cleared = X.W.n_cleared;
      W.n_app = X.W.n_app;
    };
    vector<std::thread> th;
    for (int t = 1; t < T; ++t) th.emplace_back(work, t);
    work(0);
    for (auto& x : th) x.join();
  }

  struct HeapCmp {
    bool operator()(const Simp& a, const Simp& b) const { return earlier(b, a); }
  };
  static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

  void reduce_dim(int d, const ClearSet& clr, ClearSet& next) {
    double t0 = now();
    if (gst.empty() && !E.empty()) build_groups();  // v33: built when a cohomology pass needs them
    cur_d = d;
    cleared = &clr;
    // ---- phase 1 (parallel): stream all d-simplices, keep only the columns that are not apparent
    vector<Worker> ws(T);
    for (auto& W : ws) {
      if (pk) alloc_lists(W, d + 2);
      else {
        W.cand.assign((size_t)(d + 2) * GW, 0);
        W.nf.assign((size_t)(d + 2) * GW, 0);
      }
      W.tmp.assign(GW, 0);
    }
    if (d >= 2 && !E.empty() && !std::getenv("FPH_OLDSTREAM")) stream_edges(d, ws);  // (FPH_FLATRED: development)
    else {
      std::atomic<int> next_x{n - 1};
      auto work = [&](int t) {
        Worker& W = ws[t];
        while (true) {
          int x = next_x.fetch_sub(1);
          if (x < 0) break;
          if (pk) top_vertex_p(W, x);
          else top_vertex(W, x);
        }
      };
      vector<std::thread> th;
      for (int t = 1; t < T; ++t) th.emplace_back(work, t);
      work(0);
      for (auto& x : th) x.join();
    }
    vector<Col> cols;
    long long n_simp = 0, n_clr = 0, n_app = 0;
    for (auto& W : ws) {
      cols.insert(cols.end(), W.cols.begin(), W.cols.end());
      for (double b : W.ess) { odim.push_back(d); obirth.push_back(b); odeath.push_back(INF); }
      n_simp += W.n_simp; n_clr += W.n_cleared; n_app += W.n_app;
    }
    ws.clear();
    std::sort(cols.begin(), cols.end(), [](const Col& a, const Col& b) { return earlier(b.s, a.s); });
    double t1 = now();
    // ---- phase 2 (sequential): reduction of the remaining columns.  A column whose reduction needed
    // additions keeps its reduced coboundary R (sorted, earliest first); other owners are rebuilt
    // on demand from their simplex (their R is the plain coboundary).
    const bool top = (d == maxdim);
    HashMap pivmap;
    pivmap.init(cols.size() + 1);
    struct Owner { Simp s; int rcol; };
    vector<Owner> owners;
    vector<vector<Simp>> rstore;
    vector<Simp> cf;
    vector<word> tmp(GW);
    Loc Lt, Ls;
    std::priority_queue<Simp, vector<Simp>, HeapCmp> heap;
    long long n_direct = 0, n_red = 0, adds = 0, pushes = 0;
    auto owner_of = [&](const Simp& t, Simp& os, int& rcol) -> bool {
      int o = pivmap.get(t.key);
      if (o >= 0) { os = owners[o].s; rcol = owners[o].rcol; return true; }
      load(Lt, t, d + 2);
      int i0 = apparent_facet_index(Lt, tmp.data());
      if (i0 < 0) return false;
      int vs[17], m = 0;
      for (int i = 0; i < Lt.k; ++i) if (i != i0) vs[m++] = Lt.vs[i];
      os = {t.val, pack(vs, d + 1)};
      rcol = -1;
      return true;
    };
    auto add_cob = [&](const Simp& s) {
      load(Ls, s, d + 1);
      all_cofacets(Ls, cf, tmp.data());
      pushes += (long long)cf.size();
      for (auto& c : cf) heap.push(c);
    };
    auto first_owner = [&](const Col& c, Simp& os, int& rcol) -> bool {
      int o = pivmap.get(c.piv.key);
      if (o >= 0) { os = owners[o].s; rcol = owners[o].rcol; return true; }
      if (c.app < 0) return false;
      int vs[17], ws2[17], m = 0;
      unpack(c.piv.key, d + 2, vs);
      for (int i = 0; i < d + 2; ++i) if (i != c.app) ws2[m++] = vs[i];
      os = {c.piv.val, pack(ws2, d + 1)};
      rcol = -1;
      return true;
    };
    for (const Col& c : cols) {
      Simp os;
      int rcol;
      if (!first_owner(c, os, rcol)) {  // unreduced pivot is free
        ++n_direct;
        pivmap.put(c.piv.key, (int)owners.size());
        owners.push_back({c.s, -1});
        if (!top) next.hm.put(c.piv.key);
        if (c.piv.val > c.s.val) { odim.push_back(d); obirth.push_back(c.s.val); odeath.push_back(c.piv.val); }
        continue;
      }
      ++n_red;
      while (!heap.empty()) heap.pop();
      add_cob(c.s);
      bool found;
      Simp pv{};
      while (true) {
        found = false;
        while (!heap.empty()) {
          Simp t = heap.top();
          heap.pop();
          if (!heap.empty() && heap.top().key == t.key) { heap.pop(); continue; }
          pv = t;
          found = true;
          heap.push(t);
          break;
        }
        if (!found) break;
        if (!owner_of(pv, os, rcol)) break;
        ++adds;
        if (rcol < 0) add_cob(os);
        else { pushes += (long long)rstore[rcol].size(); for (const Simp& x : rstore[rcol]) heap.push(x); }
        if (mode == 0 && (double)pushes > (d == 2 ? 1.0 / 3.0 : 1.0) * (std::fabs(budget) * (double)n_simp + (budget > 0 ? 3e6 : 0.0))) {
          aborted = true;
          if (prof) fprintf(stderr, "dim %d: fill-in budget exceeded after %lld of %zu columns (%lld pushes) | stream %.3fs reduce %.3fs -> forward\n",
                            d, n_red + n_direct, cols.size(), pushes, t1 - t0, now() - t1);
          return;
        }
      }
      if (!found) { odim.push_back(d); obirth.push_back(c.s.val); odeath.push_back(INF); continue; }
      // reduced coboundary: drain the heap with cancellation (earliest first)
      vector<Simp> R;
      while (!heap.empty()) {
        Simp t = heap.top();
        heap.pop();
        if (!heap.empty() && heap.top().key == t.key) { heap.pop(); continue; }
        R.push_back(t);
      }
      int rc_ = (int)rstore.size();
      rstore.push_back(std::move(R));
      pivmap.put(pv.key, (int)owners.size());
      owners.push_back({c.s, rc_});
      if (!top) next.hm.put(pv.key);
      if (pv.val > c.s.val) { odim.push_back(d); obirth.push_back(c.s.val); odeath.push_back(pv.val); }
    }
    if (prof) {
      double t2 = now();
      fprintf(stderr, "dim %d: simplices %lld cleared %lld apparent %lld stored %zu (free pivot %lld, reduced %lld, adds %lld) | stream %.3fs reduce %.3fs\n",
              d, n_simp, n_clr, n_app, cols.size(), n_direct, n_red, adds, t1 - t0, t2 - t1);
    }
  }

  // ------------------------------------------------------------ cohomology by value groups (d >= 2)
  // The columns (d-simplices neither apparent nor cleared) are reduced in decreasing F order: the value
  // groups of edges from the last, and within a group (one value v) by increasing key.  The pivot t of a
  // column of value v has val(t) >= v; when val(t) = v (a zero pivot) its owner (the column whose reduced
  // pivot it is, or the facet of a zero apparent pair) has value v as well, i.e. lies in the same group.
  // So as long as the pivot of a column keeps the value v, its reduction only needs the owners of its
  // own group: each group is reduced by the worker that streams it, right after the stream and in
  // parallel with the other groups.  A column whose pivot gets a larger value is deferred: its final
  // pivot, if any, has a larger value too -- a bar of positive length, or else an essential class -- so
  // the deferred columns are few.  They are finished sequentially (groups from the last) with the tables
  // of the owned zero pivots of all groups and a map of the pivots of positive persistence owned so far.
  // A reduced column keeps the list of the simplices whose coboundaries it sums, not the coboundary.
  struct GC { u128 s, p; int8_t app, yi; bool above; };  // a column of a group: simplex, pivot
  struct RState {
    vector<GC> gc;
    vector<u128> ks;
    vector<Simp> heap, cf;
    vector<u128> V, col, zc, mt;
    vector<word> tmp;
    Loc L, Lt;
    long long pushes = 0, pub = 0, n_cols = 0, n_red = 0, n_adds = 0, n_def = 0;
  };
  struct Def { int g; uint32_t off, len; };
  void push_cob(RState& R, u128 key, double val, int k, u128 skip) const {  // all cofacets but skip
    Loc& L = R.L;
    L.k = k;
    L.val = val;
    unpack(key, k, L.vs);
    all_cofacets(L, R.cf, R.tmp.data());
    R.pushes += (long long)R.cf.size();
    HeapCmp cmp;
    for (const Simp& c : R.cf) {
      if (c.key == skip) continue;
      R.heap.push_back(c);
      std::push_heap(R.heap.begin(), R.heap.end(), cmp);
    }
  }
  // pop the earliest entry that survives cancellation (equal entries cancel in pairs); false if none
  static bool pop_pivot(vector<Simp>& h, Simp& pv) {
    HeapCmp cmp;
    while (!h.empty()) {
      std::pop_heap(h.begin(), h.end(), cmp);
      pv = h.back();
      h.pop_back();
      if (!h.empty() && h.front().key == pv.key) {
        std::pop_heap(h.begin(), h.end(), cmp);
        h.pop_back();
        continue;
      }
      return true;
    }
    return false;
  }
  inline u128 drop_vertex(u128 key, int, int i) const { return drop_field(key, i); }
  static void cancel_pairs(vector<u128>& V) {  // sort, drop equal pairs
    std::sort(V.begin(), V.end());
    size_t w = 0;
    for (size_t i = 0; i < V.size();) {
      if (i + 1 < V.size() && V[i] == V[i + 1]) { i += 2; continue; }
      V[w++] = V[i++];
    }
    V.resize(w);
  }
  // Within a group only the entries of value v matter: when they cancel out, the pivot has a larger
  // value (or the column is zero) and the column is deferred, to be rebuilt in full from its list.  The
  // value-v part of the coboundary of a simplex s of value v is, for a group of one edge e = (a, b),
  // {s u {z} : z in Z} with Z the common neighbours of the vertices of s by the edges before e (no edge
  // value is read); with ties, the cofacets of value v by the edge values.  Keys increase with z, and
  // among entries of one value F is decreasing key order, so these parts are merged as sorted lists.
  struct ZCtx { bool tie; const word* G; int a, b; double v; };
  void zcob(const ZCtx& zc, RState& R, u128 key, int k, vector<u128>& out) const {  // decreasing keys
    out.clear();
    if (zc.tie) {
      Loc& L = R.L;
      L.k = k;
      L.val = zc.v;
      unpack(key, k, L.vs);
      all_cofacets(L, R.cf, R.tmp.data());
      for (size_t i = R.cf.size(); i-- > 0;) if (R.cf[i].val == zc.v) out.push_back(R.cf[i].key);
      return;
    }
    if (pk) { zcob_p(zc, key, k, out); return; }
    int vs[18];
    vs[0] = 0;
    unpack(key, k, vs);
    word* Z = R.tmp.data();
    int lo = 0, hi = GW;
    for (int i = 0; i < k; ++i) meet(vs[i], lo, hi);
    const word* r0 = zc.G + rbase(vs[0]);
    for (int q = lo; q < hi; ++q) Z[q] = r0[q];
    for (int i = 1; i < k; ++i) { const word* r = zc.G + rbase(vs[i]); for (int q = lo; q < hi; ++q) Z[q] &= r[q]; }
    int p = 0;  // vertices of s above z (z decreasing)
    for (int q = hi - 1; q >= lo; --q) {
      word w = Z[q];
      while (w) {
        const int bt = 63 - __builtin_clzll(w);
        w &= ~(word(1) << bt);
        const int z = q * 64 + bt;
        while (p < k && vs[p] > z) ++p;
        out.push_back(ins_field(key, p, z));
      }
    }
  }
  // v33 (packed rows): zcob without ties, over the common stored words of the graph rows, from the top
  __attribute__((noinline)) void zcob_p(const ZCtx& zc, u128 key, int k, vector<u128>& out) const {
    int vs[18];
    vs[0] = 0;
    unpack(key, k, vs);
    int p = 0;
    pand<false>(zc.G, 1, vs, k, 0, GW, [&](int q, word w) -> bool {
      while (w) {
        const int bt = 63 - __builtin_clzll(w);
        w &= ~(word(1) << bt);
        const int z = q * 64 + bt;
        while (p < k && vs[p] > z) ++p;
        out.push_back(ins_field(key, p, z));
      }
      return false;
    });
  }
  static void xor_merge(vector<u128>& col, const vector<u128>& c, vector<u128>& tmp) {  // decreasing lists
    tmp.clear();
    size_t i = 0, j = 0;
    while (i < col.size() && j < c.size()) {
      if (col[i] > c[j]) tmp.push_back(col[i++]);
      else if (c[j] > col[i]) tmp.push_back(c[j++]);
      else { ++i; ++j; }
    }
    while (i < col.size()) tmp.push_back(col[i++]);
    while (j < c.size()) tmp.push_back(c[j++]);
    col.swap(tmp);
  }
  // t (k vertices, value v) is the cofacet of a zero apparent pair: the index of the vertex removed to get
  // its partner, else -1.  One edge: the latest facet of value v removes x = the largest vertex not in e,
  // and t is its earliest cofacet iff no common neighbour of t \ {x} (by earlier edges) exceeds x.
  int zapparent(const ZCtx& zc, RState& R, u128 t, int k) const {
    if (zc.tie) {
      load(R.Lt, Simp{zc.v, t}, k);
      return apparent_facet_index(R.Lt, R.tmp.data());
    }
    int vs[18];
    unpack(t, k, vs);
    int ix = 0;
    while (vs[ix] == zc.a || vs[ix] == zc.b) ++ix;
    const int x = vs[ix], xw = x >> 6;
    if (pk) return zapparent_p(zc, vs, k, ix);
    word* Z = R.tmp.data();
    int lo = xw, hi = GW;
    for (int i = 0; i < k; ++i) if (i != ix) meet(vs[i], lo, hi);
    if (lo >= hi) return ix;
    bool first = true;
    for (int i = 0; i < k; ++i) {
      if (i == ix) continue;
      const word* r = zc.G + rbase(vs[i]);
      if (first) { for (int q = lo; q < hi; ++q) Z[q] = r[q]; first = false; }
      else for (int q = lo; q < hi; ++q) Z[q] &= r[q];
    }
    if (lo == xw && (Z[xw] & ((x & 63) == 63 ? 0 : ~((word(2) << (x & 63)) - 1))) != 0) return -1;
    for (int q = std::max(lo, xw + 1); q < hi; ++q) if (Z[q]) return -1;
    return ix;
  }
  // v33 (packed rows): a common neighbour of t \ {x} above x (x = vs[ix])?  -1 if so, else ix
  __attribute__((noinline)) int zapparent_p(const ZCtx& zc, const int* vs, int k, int ix) const {
    const int x = vs[ix], xw = x >> 6;
    int xs[18] = {0}, m = 0;
    for (int i = 0; i < k; ++i) if (i != ix) xs[m++] = vs[i];
    const bool above = pand<true>(zc.G, 1, xs, m, xw, GW, [&](int q, word w) -> bool {
      if (q == xw) w &= (x & 63) == 63 ? 0 : ~((word(2) << (x & 63)) - 1);
      return w != 0;
    });
    return above ? -1 : ix;
  }
  // reduction of the columns of group g (value v) held in W.cols; its table of owned zero pivots goes to
  // the pool P (slots [off, off + cap)).  Returns false if stop() asked to stop.
  template <class Stop>
  bool group_reduce(Worker& W, RState& R, const ZCtx& zc, int t, ClearSet::Pool& P, ClearSet::G& gt, vector<Def>& defs,
                    vector<u128>& dstore, int d, int g, Stop&& stop) const {
    const size_t m = W.cols.size();
    if (!m) return true;
    vector<GC>& cols = R.gc;  // compact records in increasing key order
    cols.resize(m);
    const int freeb = 128 - bits * (d + 1);  // low bits free in a key moved to the top of 128 bits
    if (m > 1 && freeb >= 32) {  // sort the keys with the record index in the free bits
      vector<u128>& ks = R.ks;
      ks.resize(m);
      const int sh = 128 - bits * S;
      for (size_t j = 0; j < m; ++j) ks[j] = (W.cols[j].s.key << sh) | (u128)j;
      std::sort(ks.begin(), ks.end());
      for (size_t j = 0; j < m; ++j) {
        const Col& c = W.cols[(size_t)(uint32_t)ks[j]];
        cols[j] = GC{c.s.key, c.piv.key, (int8_t)c.app, (int8_t)c.yi, c.piv.val > zc.v};
      }
    } else {
      for (size_t j = 0; j < m; ++j) {
        const Col& c = W.cols[j];
        cols[j] = GC{c.s.key, c.piv.key, (int8_t)c.app, (int8_t)c.yi, c.piv.val > zc.v};
      }
      if (m > 1) std::sort(cols.begin(), cols.end(), [](const GC& x, const GC& y) { return x.s < y.s; });
    }
    size_t cap = 8;
    while (4 * cap < 5 * m) cap <<= 1;  // load <= 4/5
    const size_t off = P.key.size();
    P.fp.resize(off + cap, 0);
    P.key.resize(off + cap);
    P.info.resize(off + cap);
    gt.w = t;
    gt.cap = (uint32_t)cap;
    gt.off = off;
    uint32_t* tf = &P.fp[off];
    u128* tk = &P.key[off];
    uint32_t* ti = &P.info[off];
    const size_t mask = cap - 1;
    auto tget = [&](u128 k) -> long long {
      const size_t h = HashMap::hsh(k);
      const uint32_t f = ClearSet::fprint(h);
      size_t i = h & mask;
      while (true) {
        const uint32_t x = tf[i];
        if (x == f && tk[i] == k) return ti[i];
        if (!x) return -1;
        i = (i + 1) & mask;
      }
    };
    auto tput = [&](u128 k, uint32_t inf) {
      const size_t h = HashMap::hsh(k);
      size_t i = h & mask;
      while (tf[i]) i = (i + 1) & mask;
      tf[i] = ClearSet::fprint(h);
      tk[i] = k;
      ti[i] = inf;
    };
    vector<u128>& col = R.col;
    auto addz = [&](u128 o) {  // add the value-v part of the coboundary of o
      R.V.push_back(o);
      zcob(zc, R, o, d + 1, R.zc);
      R.pushes += (long long)R.zc.size();
      xor_merge(col, R.zc, R.mt);
    };
    auto add = [&](long long inf, u128 tkey) {  // add the reduced column of the owner of tkey
      ++R.n_adds;
      if (inf < 64) addz(drop_vertex(tkey, d + 2, (int)inf));
      else {
        const size_t q = (size_t)inf - 64;
        const size_t len = (size_t)P.vs[q];
        for (size_t i = 1; i <= len; ++i) addz(P.vs[q + i]);
      }
    };
    auto defer = [&]() {
      cancel_pairs(R.V);
      defs.push_back({g, (uint32_t)dstore.size(), (uint32_t)R.V.size()});
      dstore.insert(dstore.end(), R.V.begin(), R.V.end());
      ++R.n_def;
    };
    for (size_t j = 0; j < m; ++j) {
      const GC& c = cols[j];
      ++R.n_cols;
      if (c.above) {  // no cofacet of value v: needs the owners of the other groups
        R.V.assign(1, c.s);
        defer();
        continue;
      }
      const long long o = tget(c.p);
      if (o < 0 && c.app < 0) { tput(c.p, (uint32_t)c.yi); continue; }  // free zero pivot
      ++R.n_red;
      R.V.clear();
      col.clear();
      addz(c.s);
      add(o >= 0 ? o : (long long)c.app, c.p);
      while (true) {
        if (col.empty()) { defer(); break; }  // the pivot has a larger value, or the column is zero
        const u128 pv = col[0];
        long long o2 = tget(pv);
        if (o2 < 0) o2 = zapparent(zc, R, pv, d + 2);
        if (o2 < 0) {  // free: the column owns pv
          cancel_pairs(R.V);
          const size_t q = P.vs.size();
          P.vs.push_back((u128)R.V.size());
          P.vs.insert(P.vs.end(), R.V.begin(), R.V.end());
          tput(pv, (uint32_t)(64 + q));
          break;
        }
        add(o2, pv);
      }
      if (R.pushes - R.pub > (1 << 20) && stop()) return false;
    }
    return true;
  }

  void reduce_groups(int d, const ClearSet& clr, ClearSet& nxt) {
    if (gst.empty() && !E.empty()) build_groups();  // v33: built when a cohomology pass needs them
    const double t0 = now();
    cur_d = d;
    cleared = &clr;
    const bool top = (d == maxdim);
    const size_t NE = E.size();
    const int NG = (int)gvl.size();
    vector<int> ea(NE), eb(NE);
    for (size_t i = 0; i < NE; ++i) { int vs[2]; unpack(E[i].key, 2, vs); ea[i] = vs[0]; eb[i] = vs[1]; }
    vector<int> chunk;  // runs of whole groups with about 64 edges
    for (int g = 0; g < NG;) {
      chunk.push_back(g);
      int h = g + 1;
      while (h < NG && gst[h + 1] - gst[g] <= 64) ++h;
      g = h;
    }
    chunk.push_back(NG);
    ClearSet Tab;
    Tab.grp.assign(NG, ClearSet::G());
    Tab.pool.resize(T);
    vector<vector<Def>> defs(T);
    vector<vector<u128>> dstore(T);
    vector<Worker> res(T);
    std::atomic<size_t> next_chunk{0};
    std::atomic<long long> a_push{0}, a_simp{0};
    std::atomic<bool> stop{false};
    const double lim_f = (d == 2 ? 1.0 / 3.0 : 1.0);
    const double allow = budget > 0 ? 3e6 : 0.0;
    const double bud = std::fabs(budget);
    std::atomic<long long> st_red{0}, st_adds{0}, st_cols{0}, st_def{0};
    vector<double> tt_stream(T, 0.0), tt_local(T, 0.0);  // (profile)
    auto work = [&](int t) {
      EWorker X;
      init_rows(X.G, 1, ~word(0));
      if (pk) alloc_elists(X, d);
      else {
        X.Z.assign((size_t)(d + 1) * GW, 0);
        X.C.assign(GW, 0);
        X.U.assign(GW, 0);
        X.W.cand.assign((size_t)(d + 2) * GW, 0);
        X.W.nf.assign((size_t)(d + 2) * GW, 0);
      }
      X.W.tmp.assign(GW, 0);
      RState R;
      R.tmp.assign(GW, 0);
      long long pub_simp = 0;
      auto check = [&]() -> bool {  // publish the counts; true: over the fill-in budget (stop)
        if (stop.load(std::memory_order_relaxed)) return true;
        if (mode != 0) return false;
        const long long tp = a_push.fetch_add(R.pushes - R.pub) + (R.pushes - R.pub);
        const long long ts = a_simp.fetch_add(X.W.n_simp - pub_simp) + (X.W.n_simp - pub_simp);
        R.pub = R.pushes;
        pub_simp = X.W.n_simp;
        if ((double)tp > lim_f * (bud * (double)ts + allow)) { stop.store(true); return true; }
        return false;
      };
      while (!stop.load(std::memory_order_relaxed)) {
        const size_t ci = next_chunk.fetch_add(1);
        if (ci + 1 >= chunk.size()) break;
        for (int g = chunk[ci]; g < chunk[ci + 1]; ++g) {
          X.W.g = g;
          X.W.cols.clear();
          const double q0 = prof ? now() : 0.0;
          const bool tie = gst[g + 1] - gst[g] > 1;
          for (size_t i = gst[g]; i < gst[g + 1]; ++i) {
            if (pk) { es_edge_p(X, ea.data(), eb.data(), i, d, E[i].val, tie); continue; }  // v33
            while (X.pos < i) {
              const int p = ea[X.pos], q = eb[X.pos];
              X.G[(size_t)(rbase(p) + (q >> 6))] |= word(1) << (q & 63);
              X.G[(size_t)(rbase(q) + (p >> 6))] |= word(1) << (p & 63);
              ++X.pos;
            }
            const int a = ea[i], b = eb[i];
            const word* ra = &X.G[(size_t)rbase(a)];
            const word* rb = &X.G[(size_t)rbase(b)];
            word* Z0 = &X.Z[0];
            bool any = false;
            int zl = 0, zh = GW;
            meet(a, zl, zh);
            meet(b, zl, zh);
            for (int q = zl; q < zh; ++q) { Z0[q] = ra[q] & rb[q]; any |= Z0[q] != 0; }
            if (!any) continue;
            X.zlo[0] = zl;
            X.zhi[0] = zh;
            X.ns = 0;
            es_rec(X, d, a, b, E[i].val, 0, tie);
          }
          const double q1 = prof ? now() : 0.0;
          const ZCtx zc{tie, X.G.data(), ea[gst[g]], eb[gst[g]], gvl[g]};
          if (!group_reduce(X.W, R, zc, t, Tab.pool[t], Tab.grp[g], defs[t], dstore[t], d, g, check)) break;
          if (prof) { const double q2 = now(); tt_stream[t] += q1 - q0; tt_local[t] += q2 - q1; }
          if (check()) break;
        }
      }
      Worker& W = res[t];
      W.ess.swap(X.W.ess);
      W.n_simp = X.W.n_simp;
      W.n_cleared = X.W.n_cleared;
      W.n_app = X.W.n_app;
      st_red += R.n_red;
      st_adds += R.n_adds;
      st_cols += R.n_cols;
      st_def += R.n_def;
      X.W.cols.clear();
      X.W.cols.shrink_to_fit();
    };
    vector<std::thread> th;
    for (int t = 1; t < T; ++t) th.emplace_back(work, t);
    work(0);
    for (auto& x : th) x.join();
    if (stop.load()) {
      aborted = true;
      if (prof) fprintf(stderr, "dim %d: fill-in budget exceeded (%lld pushes, %lld simplices) | %.3fs -> forward\n",
                        d, a_push.load(), a_simp.load(), now() - t0);
      return;
    }
    long long n_simp = 0, n_clr = 0, n_app = 0;
    for (auto& W : res) {
      for (double b : W.ess) { odim.push_back(d); obirth.push_back(b); odeath.push_back(INF); }
      n_simp += W.n_simp; n_clr += W.n_cleared; n_app += W.n_app;
    }
    const double t1 = now();
    // ---- phase 2 (sequential): the deferred columns, groups from the last
    struct DRef { int g; int t; uint32_t off, len; };
    vector<DRef> dl;
    for (int t = 0; t < T; ++t) for (const Def& f : defs[t]) dl.push_back({f.g, t, f.off, f.len});
    std::stable_sort(dl.begin(), dl.end(), [](const DRef& a, const DRef& b) { return a.g > b.g; });
    // (the reduced coboundaries of these columns are kept: their reductions can be long)
    HashMap nz;
    nz.init(dl.size() + 1);
    vector<vector<Simp>> nzR;
    RState R;
    R.tmp.assign(GW, 0);
    long long adds2 = 0;
    HeapCmp cmp;
    const double lim2 = lim_f * (bud * (double)n_simp + allow) - (double)a_push.load();
    for (const DRef& r : dl) {
      const double v = gvl[r.g];
      R.heap.clear();
      for (uint32_t i = 0; i < r.len; ++i) push_cob(R, dstore[r.t][r.off + i], v, d + 1, 0);
      while (true) {
        if (mode == 0 && (double)R.pushes > lim2) {  // over the fill-in budget: forward annotation instead
          aborted = true;
          if (prof) fprintf(stderr, "dim %d: fill-in budget exceeded in the deferred columns (%lld pushes) | %.3fs -> forward\n",
                            d, R.pushes, now() - t0);
          return;
        }
        Simp pv;
        if (!pop_pivot(R.heap, pv)) { odim.push_back(d); obirth.push_back(v); odeath.push_back(INF); break; }
        ++adds2;
        const int o = nz.get(pv.key);
        if (o >= 0) {
          const vector<Simp>& Ro = nzR[o];
          R.pushes += (long long)Ro.size();
          for (size_t i = 1; i < Ro.size(); ++i) { R.heap.push_back(Ro[i]); std::push_heap(R.heap.begin(), R.heap.end(), cmp); }
          continue;
        }
        const int gg = group_of(pv.val);
        long long inf = gg >= 0 ? Tab.find(gg, pv.key) : -1;
        if (inf < 0) {
          load(R.Lt, pv, d + 2);
          inf = apparent_facet_index(R.Lt, R.tmp.data());
        }
        if (inf >= 0) {
          if (inf < 64) push_cob(R, drop_vertex(pv.key, d + 2, (int)inf), pv.val, d + 1, pv.key);
          else {
            const vector<u128>& vs = Tab.pool[Tab.grp[gg].w].vs;
            const size_t q = (size_t)inf - 64, len = (size_t)vs[q];
            for (size_t i = 1; i <= len; ++i) push_cob(R, vs[q + i], pv.val, d + 1, pv.key);
          }
          continue;
        }
        --adds2;
        nz.put(pv.key, (int)nzR.size());  // free: a bar of positive length
        nzR.emplace_back();
        vector<Simp>& Rc = nzR.back();
        Rc.push_back(pv);
        Simp x;
        while (pop_pivot(R.heap, x)) Rc.push_back(x);
        if (!top) nxt.hm.put(pv.key);
        odim.push_back(d); obirth.push_back(v); odeath.push_back(pv.val);
        break;
      }
    }
    if (!top) {  // the owned zero pivots are the clearing set of dimension d + 1 (keys only)
      for (auto& p : Tab.pool) { p.info.clear(); p.info.shrink_to_fit(); p.vs.clear(); p.vs.shrink_to_fit(); }
      nxt.grp.swap(Tab.grp);
      nxt.pool.swap(Tab.pool);
    }
    if (prof) {
      size_t slots = 0;
      for (auto& p : (top ? Tab.pool : nxt.pool)) slots += p.key.size();
      double ts = 0, tl = 0;
      for (int t = 0; t < T; ++t) { ts += tt_stream[t]; tl += tt_local[t]; }
      fprintf(stderr, "dim %d: simplices %lld cleared %lld apparent %lld columns %lld (reduced %lld, adds %lld, deferred %zu, adds %lld) slots %zu | stream+local %.3fs (thread sums %.3f + %.3f) deferred %.3fs\n",
              d, n_simp, n_clr, n_app, st_cols.load(), st_red.load(), st_adds.load(), dl.size(), adds2, slots, t1 - t0, ts, tl, now() - t1);
    }
  }


  // ------------------------------------------------------------ forward annotation (homology order)
  // Dimension d by the annotation (forward cocycle) algorithm instead of cohomology.  Births are the
  // positive d-simplices (not deaths of H_{d-1}); birth b carries a cocycle phi_b, initially the
  // indicator of b.  ann[z] for a birth simplex z = { b alive : z in supp(phi_b) } (sorted ids; ids
  // increase in F order).  The (d+1)-simplices tau are visited in F order merged with the d-simplices by
  // (value, dimension): r = sum of ann over the faces of tau; r = 0: tau is positive; otherwise the
  // youngest y in r dies at tau (elder rule) and phi_b += phi_y for the other b in r, which keeps them
  // cocycles.  Only births ever carry annotations ("compression"), supp lists are lazy.
  // Same order F as the cohomology path, so the pairs (and the deaths handed to dimension d+1 as the
  // clearing set) are identical.
  // Lazy variant (no inverse index): ann[z] are homology coordinates of the birth simplex z in the basis
  // of alive classes; for an alive class c, ann[c] = {c}.  When y dies, ann[y] := r \ {y} is both the
  // coordinates of the simplex y and the substitution rule y -> r \ {y}; other annotations containing y
  // are rewritten only when they are read (expand, with path compression).
  struct Lz {
    HashMap amap;
    bool use_map = true;
    vector<Simp> bs;
    vector<int> off, len, cap;
    vector<int> pool;
    vector<char> alive;
    vector<int> r, t1, t2, stk;
    long long n_tau = 0, n_act = 0, n_death = 0, n_upd = 0, n_comp = 0;
    // optional summaries of the annotations of edges (dimension 1): per directed edge slot, -1 empty,
    // c >= 0 the single class (valid while c is alive), -2 several classes
    vector<int>* summ = nullptr;
    vector<int> slot1, slot2;
    // v50: dense mode.  When the substitutions run long (random distances: a combine read 1150 list entries on
    // average), annotations are kept as bitsets over the alive classes instead: an epoch gives every alive class a
    // slot (in id order, so the youngest class is the highest bit) and the next births the following slots; a
    // substitution is then one xor of W words.  Results of at most two classes stay lists (the fast path reads them).
    // When the slots run out a new epoch starts: the bitsets are turned back into lists (their classes' ids) and the
    // alive classes renumbered.  The annotations are the same sets as in list mode, so every result is the same.
    bool dense = false;
    bool track_zero = false;   // v50: zbit[z] set when ann[z] becomes empty (it stays empty: see forward_top's chains)
    vector<word> zbit;
    inline void mark_zero(int z) { if (track_zero) zbit[(size_t)z >> 6] |= word(1) << (z & 63); }
    inline bool is_zero(int z) const { return (zbit[(size_t)z >> 6] >> (z & 63)) & 1; }
    inline void zero_out(int z) { len[z] = 0; mark_zero(z); }
    int dense_cfg = -1;  // FPH_DENSE: 0 never, 1 from the start; else when the lists are long (see maybe_dense)
    int n_alive = 0, W = 0, nslot = 0, cap_slots = 0, ep = 0;
    vector<char> kind;       // 1: a bitset of the current epoch at bpool[boff[z]] (W words)
    vector<int> bep, slot, slot_id, bit_ids;
    vector<size_t> boff;
    vector<word> bpool, deadm, acc;
    long long chk_upd = 0, chk_comp = 0, n_epoch = 0;
    vector<int> dlog;            // the slots that died in this epoch, in order
    mutable vector<int> cver;    // bitset z was clean when dlog had cver[z] entries (this epoch)
    inline void kill(int y) {
      alive[y] = 0;
      --n_alive;
      if (dense) { deadm[slot[y] >> 6] |= word(1) << (slot[y] & 63); dlog.push_back(slot[y]); }
    }
    void go_dense() {  // (the per-annotation arrays of the dense mode exist only from here on)
      const size_t m = alive.size();
      kind.assign(m, 0); bep.assign(m, -1); boff.assign(m, 0); slot.assign(m, -1); cver.assign(m, 0);
      dense = true;
      start_epoch();
    }
    void start_epoch() {
      // the bitsets back to lists (ids in slot order = increasing)
      for (int z : bit_ids) {
        if (!kind[z]) continue;
        kind[z] = 0;
        if (len[z] == 0) continue;
        t2.clear();
        const word* b = &bpool[boff[z]];
        for (int t = 0; t < W; ++t) {
          word w = b[t];
          while (w) { t2.push_back(slot_id[t * 64 + __builtin_ctzll(w)]); w &= w - 1; }
        }
        set_ann(z, t2);
      }
      bit_ids.clear();
      bpool.clear();
      ++ep;
      ++n_epoch;
      vector<int> al;
      if (ep == 1) { for (int i = 0; i < (int)alive.size(); ++i) if (alive[i]) al.push_back(i); }
      else for (int i = 0; i < nslot; ++i) if (alive[slot_id[i]]) al.push_back(slot_id[i]);
      const int A = (int)al.size();
      // room for as many births as there are alive classes, at least 2048 (FPH_DENSE_MIN, tests: small epochs)
      static const int grow_min = std::getenv("FPH_DENSE_MIN") ? std::max(1, std::atoi(std::getenv("FPH_DENSE_MIN"))) : 2048;
      cap_slots = ((A + std::max(A, grow_min)) + 63) / 64 * 64;
      W = cap_slots / 64;
      slot_id.assign(cap_slots, -1);
      nslot = 0;
      for (int id : al) { slot[id] = nslot; slot_id[nslot++] = id; }
      deadm.assign(W, 0);
      acc.assign(W, 0);
      dlog.clear();
    }
    // list mode -> dense mode when a combine reads more list entries than half a bitset has words
    inline void maybe_dense() {
      if (dense || dense_cfg == 0 || n_comp - chk_comp < 2048) return;
      const double avg = (double)(n_upd - chk_upd) / (double)(n_comp - chk_comp);
      chk_upd = n_upd;
      chk_comp = n_comp;
      const double West = (n_alive + std::max(n_alive, 2048)) / 64.0;
      if (avg > 64 && avg > 0.5 * West) go_dense();
    }
    inline void xor_ann(int c) {  // acc ^= ann[c], c clean (alive classes only)
      if (len[c] == 0) return;
      if (kind[c]) {
        const word* b = &bpool[boff[c]];
        for (int t = 0; t < W; ++t) acc[t] ^= b[t];
        n_upd += W;
      } else {
        const int* q = &pool[off[c]];
        for (int j = 0, k = len[c]; j < k; ++j) acc[slot[q[j]] >> 6] ^= word(1) << (slot[q[j]] & 63);
        n_upd += len[c];
      }
    }
    void write_acc(int z) {  // ann[z] := acc
      int cnt = 0;
      for (int t = 0; t < W; ++t) cnt += __builtin_popcountll(acc[t]);
      if (cnt <= 2) {
        t2.clear();
        for (int t = 0; t < W && (int)t2.size() < cnt; ++t) {
          word w = acc[t];
          while (w) { t2.push_back(slot_id[t * 64 + __builtin_ctzll(w)]); w &= w - 1; }
        }
        set_ann(z, t2);
        return;
      }
      if (bep[z] != ep) {
        bep[z] = ep;
        boff[z] = bpool.size();
        bpool.resize(bpool.size() + (size_t)W);
        bit_ids.push_back(z);
      }
      kind[z] = 1;
      cver[z] = (int)dlog.size();
      std::memcpy(&bpool[boff[z]], acc.data(), sizeof(word) * (size_t)W);
      len[z] = cnt;
      set_summ(z);
    }
    void combine_d(int z) {
      std::fill(acc.begin(), acc.end(), 0);
      if (len[z] > 0) {
        if (kind[z]) {
          const size_t bo = boff[z];
          for (int t = 0; t < W; ++t) acc[t] = bpool[bo + t] & ~deadm[t];
          for (int t = 0; t < W; ++t) {
            word w = bpool[bo + t] & deadm[t];
            while (w) { xor_ann(slot_id[t * 64 + __builtin_ctzll(w)]); w &= w - 1; }
          }
        } else {
          for (int i = 0, m = len[z]; i < m; ++i) {
            const int c = pool[off[z] + i];
            if (alive[c]) acc[slot[c] >> 6] ^= word(1) << (slot[c] & 63);
            else xor_ann(c);
          }
        }
      }
      write_acc(z);
      ++n_comp;
    }
    void expand_d(int z0) {
      if (clean(z0)) return;
      if (vst.size() < alive.size()) vst.resize(alive.size(), 0);
      ++vstamp;
      stk.clear();
      stk.push_back(z0);
      while (!stk.empty()) {
        const int z = stk.back();
        if (vst[z] == vstamp) { stk.pop_back(); continue; }
        bool pushed = false;
        auto dep = [&](int c) {
          if (vst[c] == vstamp) return;
          if (clean(c)) { vst[c] = vstamp; return; }
          stk.push_back(c);
          pushed = true;
        };
        if (len[z] > 0 && kind[z]) {
          const size_t bo = boff[z];
          for (int t = 0; t < W; ++t) {
            word w = bpool[bo + t] & deadm[t];
            while (w) { dep(slot_id[t * 64 + __builtin_ctzll(w)]); w &= w - 1; }
          }
        } else {
          for (int i = 0; i < len[z]; ++i) {
            const int c = pool[off[z] + i];
            if (!alive[c]) dep(c);
          }
        }
        if (pushed) continue;
        combine_d(z);
        vst[z] = vstamp;
        stk.pop_back();
      }
    }
    int process_d(const int* fid, int nf) {
      std::fill(acc.begin(), acc.end(), 0);
      for (int i = 0; i < nf; ++i) {
        expand_d(fid[i]);  // (combine_d uses acc: collect after all are clean)
      }
      std::fill(acc.begin(), acc.end(), 0);
      for (int i = 0; i < nf; ++i) xor_ann(fid[i]);
      int t = W - 1;
      while (t >= 0 && !acc[t]) --t;
      if (t < 0) return -1;
      const int sl = t * 64 + 63 - __builtin_clzll(acc[t]);
      const int y = slot_id[sl];
      acc[t] &= ~(word(1) << (sl & 63));
      write_acc(y);  // ann[y] was {y}
      kill(y);
      return y;
    }
    inline void set_summ(int z) {
      if (!summ) return;
      const int s = len[z] == 0 ? -1 : (len[z] == 1 ? pool[off[z]] : -2);
      (*summ)[slot1[z]] = s;
      (*summ)[slot2[z]] = s;
    }
    void set_ann(int z, const vector<int>& v) {
      if ((int)v.size() > cap[z]) {
        int c = std::max<int>(4, 2 * (int)v.size());
        off[z] = (int)pool.size();
        cap[z] = c;
        pool.resize(pool.size() + c);
      }
      len[z] = (int)v.size();
      if (v.empty()) mark_zero(z);
      if (dense) kind[z] = 0;
      if (!v.empty()) std::memcpy(&pool[off[z]], v.data(), v.size() * sizeof(int));
      set_summ(z);
    }
    int add_birth(const Simp& s) {
      int id = (int)bs.size();
      bs.push_back(s);
      if (use_map) amap.put(s.key, id);
      off.push_back((int)pool.size()); len.push_back(1); cap.push_back(1);
      pool.push_back(id);
      alive.push_back(1);
      if (track_zero && ((size_t)id >> 6) >= zbit.size()) zbit.resize(std::max<size_t>(64, 2 * zbit.size()), 0);
      if (dense) { kind.push_back(0); bep.push_back(-1); boff.push_back(0); slot.push_back(-1); cver.push_back(0); }
      ++n_alive;
      if (id == 0 && dense_cfg < 0) {
        const char* e = std::getenv("FPH_DENSE");
        if (e && (e[0] == '0' || e[0] == '1')) dense_cfg = e[0] - '0';
        else dense_cfg = 2;
      }
      if (!dense && dense_cfg == 1) go_dense();
      else if (dense) {
        if (nslot == cap_slots) start_epoch();  // (id is not among the old epoch's slots)
        slot[id] = nslot;
        slot_id[nslot++] = id;
      }
      return id;
    }
    inline bool clean(int c) const {
      if (len[c] == 0) return true;
      if (dense && kind[c]) {
        const word* b = &bpool[boff[c]];
        const word* dm = deadm.data();
        // (v50: only the classes that died since c was last found clean, when they are fewer than the words)
        const int nd = (int)dlog.size(), c0 = cver[c];
        if (nd - c0 <= W / 4) {
          for (int i = c0; i < nd; ++i) if ((b[dlog[i] >> 6] >> (dlog[i] & 63)) & 1) return false;
          cver[c] = nd;
          return true;
        }
        int t = 0;
        for (; t + 8 <= W; t += 8) {  // (8 words at a time: vectorised)
          word o = 0;
          for (int j = 0; j < 8; ++j) o |= b[t + j] & dm[t + j];
          if (o) return false;
        }
        for (; t < W; ++t) if (b[t] & dm[t]) return false;
        cver[c] = nd;
        return true;
      }
      const int* p = &pool[off[c]];
      for (int i = 0, m = len[c]; i < m; ++i) if (!alive[p[i]]) return false;
      return true;
    }
    static void xor_into(vector<int>& acc, const int* a, int na, vector<int>& t) {
      t.clear();
      size_t i = 0;
      int j = 0;
      while (i < acc.size() && j < na) {
        if (acc[i] < a[j]) t.push_back(acc[i++]);
        else if (a[j] < acc[i]) t.push_back(a[j++]);
        else { ++i; ++j; }
      }
      while (i < acc.size()) t.push_back(acc[i++]);
      while (j < na) t.push_back(a[j++]);
      acc.swap(t);
    }
    // expand: rewrite ann[z0] in alive classes only.  Dead classes in it are expanded first (DFS, each
    // at most once per call: vst marks the ones known clean), then combined: by merging when there are
    // one or two of them, otherwise by parity marks over all the elements (linear, then one sort).
    vector<int> vst, pst, touched;
    vector<char> par;
    int vstamp = 0, pstamp = 0;
    void combine(int z) {
      const int* p = &pool[off[z]];
      const int m = len[z];
      int ndead = 0;
      for (int i = 0; i < m; ++i) ndead += !alive[p[i]];
      if (ndead <= 2) {
        t2.clear();
        for (int i = 0; i < m; ++i) if (alive[p[i]]) t2.push_back(p[i]);
        for (int i = 0; i < m; ++i) {
          const int c = p[i];
          if (!alive[c]) { xor_into(t2, &pool[off[c]], len[c], t1); n_upd += len[c]; }
        }
      } else {
        if (pst.size() < alive.size()) { pst.resize(alive.size(), 0); par.resize(alive.size(), 0); }
        ++pstamp;
        touched.clear();
        auto tog = [&](int x) {
          if (pst[x] != pstamp) { pst[x] = pstamp; par[x] = 1; touched.push_back(x); }
          else par[x] ^= 1;
        };
        for (int i = 0; i < m; ++i) {
          const int c = p[i];
          if (alive[c]) tog(c);
          else {
            const int* q = &pool[off[c]];
            for (int j = 0, k = len[c]; j < k; ++j) tog(q[j]);
            n_upd += len[c];
          }
        }
        t2.clear();
        for (int x : touched) if (par[x]) t2.push_back(x);
        std::sort(t2.begin(), t2.end());
      }
      set_ann(z, t2);
      ++n_comp;
    }
    void expand(int z0) {
      if (dense) { expand_d(z0); return; }
      if (clean(z0)) return;
      if (vst.size() < alive.size()) vst.resize(alive.size(), 0);
      ++vstamp;
      stk.clear();
      stk.push_back(z0);
      while (!stk.empty()) {
        const int z = stk.back();
        if (vst[z] == vstamp) { stk.pop_back(); continue; }
        bool pushed = false;
        for (int i = 0; i < len[z]; ++i) {
          const int c = pool[off[z] + i];
          if (alive[c] || vst[c] == vstamp) continue;
          if (clean(c)) { vst[c] = vstamp; continue; }
          stk.push_back(c);
          pushed = true;
        }
        if (pushed) continue;
        combine(z);
        vst[z] = vstamp;
        stk.pop_back();
      }
    }
    // fast path: every annotation is empty or one alive class (the common case) -> r from nf ints
    int process_fast(const int* fid, int nf) {
      int vals[20], m = 0;
      for (int i = 0; i < nf; ++i) {
        const int f = fid[i];
        const int L = len[f];
        if (L == 0) continue;
        if (L != 1) return -2;  // (a bitset has at least 3 classes)
        const int c = pool[off[f]];
        if (!alive[c]) return -2;
        int j = 0;
        while (j < m && vals[j] != c) ++j;
        if (j < m) vals[j] = vals[--m]; else vals[m++] = c;
      }
      if (m == 0) return -1;
      std::sort(vals, vals + m);
      const int y = vals[m - 1];
      r.assign(vals, vals + m - 1);
      set_ann(y, r);
      kill(y);
      return y;
    }
    int process(const int* fid, int nf) {
      {
        const int y = process_fast(fid, nf);
        if (y != -2) return y;
      }
      if (dense) return process_d(fid, nf);
      r.clear();
      for (int i = 0; i < nf; ++i) {
        expand(fid[i]);
        xor_into(r, &pool[off[fid[i]]], len[fid[i]], t1);
      }
      if (r.empty()) return -1;
      const int y = r.back();
      r.pop_back();
      set_ann(y, r);   // ann[y] was {y}
      kill(y);
      maybe_dense();
      return y;
    }
  };
  inline bool prec_edge(int x, int w, double v, u128 ek) const {  // edge (x,w) earlier than e in F
    const double t = wt(x, w);
    if (t != v) return t < v;
    int vs[2] = {std::max(x, w), std::min(x, w)};
    return pack(vs, 2) > ek;
  }
  // all cliques {a, b} u T, |T| = k, T in L (common earlier neighbours), internal edges earlier than e:
  // calls f(vs) with the k + 2 vertices in decreasing order
  // (v30: L is zero outside words [llo, lhi); level j of lv outside [lr[j], hr[j]))
  template <class F>
  void enum_latest(int a, int b, double v, u128 ek, int k, const word* L, int llo, int lhi, vector<word>& lv,
                   F&& f) const {
    int T[16];
    int vs[18];
    auto emit = [&](int kk) {
      // merge {a, b} (a > b) into T (decreasing)
      int m = 0, i = 0;
      bool pa = false, pb = false;
      while (m < kk + 2) {
        int c = i < kk ? T[i] : -1;
        if (!pa && a > c) { vs[m++] = a; pa = true; continue; }
        if (!pb && b > c && pa) { vs[m++] = b; pb = true; continue; }
        if (!pb && b > c && !pa) { vs[m++] = b; pb = true; continue; }
        vs[m++] = c; ++i;
      }
      f(vs);
    };
    if (k == 0) { emit(0); return; }
    // level-wise candidate sets in lv: level j occupies words [j*GW, (j+1)*GW), nonzero only in [lr[j], hr[j])
    int lr[18], hr[18];
    lr[0] = llo;
    hr[0] = std::max(llo, lhi);
    for (int q = lr[0]; q < hr[0]; ++q) lv[q] = L[q];
    struct Rec {
      const Engine* E; int k; double v; u128 ek; int* T; vector<word>& lv; decltype(emit)& em; int* lr; int* hr;
      void run(int j) {
        const int GW = E->GW;
        const word* C = &lv[(size_t)j * GW];
        for (int q = hr[j] - 1; q >= lr[j]; --q) {
          word w = C[q];
          while (w) {
            int bt = 63 - __builtin_clzll(w);
            w &= ~(word(1) << bt);
            int y = q * 64 + bt;
            bool okk = true;
            for (int i = 0; i < j && okk; ++i) okk = E->prec_edge(T[i], y, v, ek);
            if (!okk) continue;
            T[j] = y;
            if (j + 1 == k) { em(k); continue; }
            word* N = &lv[(size_t)(j + 1) * GW];
            const word* ry = E->row(y);
            bool any = false;
            const int l2 = std::max(lr[j], E->wlo[y]), h2 = std::min(q + 1, E->whi[y]);
            for (int t = l2; t < h2; ++t) {
              word lm = (t < q) ? ~word(0) : ((word(1) << bt) - 1);
              N[t] = C[t] & ry[t] & lm;
              any |= N[t] != 0;
            }
            lr[j + 1] = l2;
            hr[j + 1] = std::max(l2, h2);
            if (any) run(j + 1);
          }
        }
      }
    };
    Rec R{this, k, v, ek, T, lv, emit, lr, hr};
    R.run(0);
  }
  // v33: the same for packed rows: L a list (Lq, Lv: Lm words, increasing), level j >= 1 a list at bq / bv + j * cap
  template <class F>
  void enum_latest_p(int a, int b, double v, u128 ek, int k, const int* Lq, const word* Lv, int Lm, int* bq, word* bv,
                     int cap, F&& f) const {
    int T[16];
    int vs[18];
    auto emit = [&](int kk) {
      int m = 0, i = 0;
      bool pa = false, pb = false;
      while (m < kk + 2) {
        int c = i < kk ? T[i] : -1;
        if (!pa && a > c) { vs[m++] = a; pa = true; continue; }
        if (!pb && b > c && pa) { vs[m++] = b; pb = true; continue; }
        if (!pb && b > c && !pa) { vs[m++] = b; pb = true; continue; }
        vs[m++] = c; ++i;
      }
      f(vs);
    };
    if (k == 0) { emit(0); return; }
    const int* lq[18];
    const word* lw[18];
    int lm[18];
    lq[0] = Lq;
    lw[0] = Lv;
    lm[0] = Lm;
    struct Rec {
      const Engine* E; int k; double v; u128 ek; int* T; decltype(emit)& em; const int** lq; const word** lw; int* lm;
      int* bq; word* bv; int cap;
      void run(int j) {
        const int* Cq = lq[j];
        const word* Cv = lw[j];
        const word* Ad = E->A.data();
        for (int i = lm[j] - 1; i >= 0; --i) {
          const int q = Cq[i];
          word w = Cv[i];
          while (w) {
            const int bt = 63 - __builtin_clzll(w);
            w &= ~(word(1) << bt);
            const int y = q * 64 + bt;
            bool okk = true;
            for (int t = 0; t < j && okk; ++t) okk = E->prec_edge(T[t], y, v, ek);
            if (!okk) continue;
            T[j] = y;
            if (j + 1 == k) { em(k); continue; }
            int* Nq = bq + (size_t)(j + 1) * cap;
            word* Nv = bv + (size_t)(j + 1) * cap;
            int m2 = 0;
            PCur cy = E->pcur(y);
            for (int t = 0; t <= i; ++t) {
              const long long p = cy.at(Cq[t]);
              if (p < 0) continue;
              const word c = Cv[t] & Ad[p] & ((t < i) ? ~word(0) : ((word(1) << bt) - 1));
              if (c) { Nq[m2] = Cq[t]; Nv[m2] = c; ++m2; }
            }
            if (!m2) continue;
            lq[j + 1] = Nq;
            lw[j + 1] = Nv;
            lm[j + 1] = m2;
            run(j + 1);
          }
        }
      }
    };
    Rec R{this, k, v, ek, T, emit, lq, lw, lm, bq, bv, cap};
    R.run(0);
  }

  void forward_dim(int d, const ClearSet& clr, bool clr_complete, KeySet& next) {
    if (pk) forward_dim_t<true>(d, clr, clr_complete, next);
    else forward_dim_t<false>(d, clr, clr_complete, next);
  }
  template <bool PK>
  void forward_dim_t(int d, const ClearSet& clr, bool clr_complete, KeySet& next) {
    double t0 = now();
    const bool top = (d == maxdim);
    Lz F;
    F.amap.init(1024);
    vector<word> Lb(pk ? 0 : GW), lv(pk ? 0 : (size_t)(d + 2) * GW), tmp(GW);
    const int pcap = pk ? pmax + 1 : 0;  // v33: L(e) and the levels of enum_latest_p as lists
    vector<int> pLq(pcap), pbq((size_t)(d + 2) * pcap);
    vector<word> pLv(pcap), pbv((size_t)(d + 2) * pcap);
    vector<Simp> gb;   // births of the group
    vector<u128> gt;   // (d+1)-simplices of the group
    Loc L;
    long long n_birth_cand = 0;
    size_t gi = 0;
    int fid[18];
    int grp = -1;  // value group index
    while (gi < E.size()) {
      size_t gj = gi;
      const double v = E[gi].val;
      while (gj < E.size() && E[gj].val == v) ++gj;
      ++grp;
      gb.clear();
      gt.clear();
      for (size_t k = gi; k < gj; ++k) {
        int ev[2];
        unpack(E[k].key, 2, ev);
        const int a = ev[0], b = ev[1];
        const u128 ek = E[k].key;
        if constexpr (PK) {  // v33: L(e) as a list
          int lm = 0;
          pand<true>(A.data(), 1, ev, 2, 0, GW, [&](int q, word w) -> bool {
            word keep = 0;
            while (w) {
              const int bt = __builtin_ctzll(w);
              w &= w - 1;
              const int y = q * 64 + bt;
              if (prec_edge(a, y, v, ek) && prec_edge(b, y, v, ek)) keep |= word(1) << bt;
            }
            if (keep) { pLq[lm] = q; pLv[lm] = keep; ++lm; }
            return false;
          });
          if (d == 1) {
            ++n_birth_cand;
            if (!clr.has(ek, grp)) gb.push_back({v, ek});
          } else if (lm) {
            enum_latest_p(a, b, v, ek, d - 1, pLq.data(), pLv.data(), lm, pbq.data(), pbv.data(), pcap, [&](const int* vs) {
              ++n_birth_cand;
              u128 key = pack(vs, d + 1);
              if (clr.has(key, grp)) return;
              if (!clr_complete) {
                L.k = d + 1; L.val = v;
                for (int i = 0; i < d + 1; ++i) L.vs[i] = vs[i];
                fill_pairs(L); max_pairs(L);
                if (apparent_facet_index(L, tmp.data()) >= 0) return;
              }
              gb.push_back({v, key});
            });
          }
          if (lm) enum_latest_p(a, b, v, ek, d, pLq.data(), pLv.data(), lm, pbq.data(), pbv.data(), pcap, [&](const int* vs) { gt.push_back(pack(vs, d + 2)); });
          continue;
        }
        const word* ra = row(a);
        const word* rb = row(b);
        bool any = false;
        int llo = 0, lhi = GW;
        meet(a, llo, lhi);
        meet(b, llo, lhi);
        lhi = std::max(llo, lhi);
        for (int q = llo; q < lhi; ++q) {
          word w = ra[q] & rb[q];
          word keep = 0;
          while (w) {
            int bt = __builtin_ctzll(w);
            w &= w - 1;
            int y = q * 64 + bt;
            if (prec_edge(a, y, v, ek) && prec_edge(b, y, v, ek)) keep |= word(1) << bt;
          }
          Lb[q] = keep;
          any |= keep != 0;
        }
        // births: d-simplices with latest edge e
        if (d == 1) {
          ++n_birth_cand;
          if (!clr.has(ek, grp)) gb.push_back({v, ek});
        } else if (any) {
          enum_latest(a, b, v, ek, d - 1, Lb.data(), llo, lhi, lv, [&](const int* vs) {
            ++n_birth_cand;
            u128 key = pack(vs, d + 1);
            if (clr.has(key, grp)) return;
            if (!clr_complete) {
              L.k = d + 1; L.val = v;
              for (int i = 0; i < d + 1; ++i) L.vs[i] = vs[i];
              fill_pairs(L); max_pairs(L);
              if (apparent_facet_index(L, tmp.data()) >= 0) return;
            }
            gb.push_back({v, key});
          });
        }
        if (any) enum_latest(a, b, v, ek, d, Lb.data(), llo, lhi, lv, [&](const int* vs) { gt.push_back(pack(vs, d + 2)); });
      }
      if (gb.size() > 1) std::sort(gb.begin(), gb.end(), [](const Simp& x, const Simp& y) { return x.key > y.key; });
      for (auto& s : gb) F.add_birth(s);
      if (gt.size() > 1) std::sort(gt.begin(), gt.end(), [](u128 x, u128 y) { return x > y; });
      for (u128 tk : gt) {
        ++F.n_tau;
        int vs[18], fs[18];
        unpack(tk, d + 2, vs);
        int nf = 0;
        for (int i = 0; i < d + 2; ++i) {
          int m = 0;
          for (int j = 0; j < d + 2; ++j) if (j != i) fs[m++] = vs[j];
          int id = F.amap.get(pack(fs, d + 1));
          if (id >= 0 && F.len[id] > 0) fid[nf++] = id;
        }
        if (!nf) continue;
        ++F.n_act;
        int y = F.process(fid, nf);
        if (y < 0) continue;
        ++F.n_death;
        if (!top) next.put(tk);
        if (v > F.bs[y].val) { odim.push_back(d); obirth.push_back(F.bs[y].val); odeath.push_back(v); }
      }
      gi = gj;
    }
    for (size_t b = 0; b < F.bs.size(); ++b)
      if (F.alive[b]) { odim.push_back(d); obirth.push_back(F.bs[b].val); odeath.push_back(INF); }
    if (prof) {
      fprintf(stderr, "fwd dim %d: d-simplices %lld births %zu tau %lld active %lld deaths %lld upd %lld compact %lld pool %zu | %.3fs\n",
              d, n_birth_cand, F.bs.size(), F.n_tau, F.n_act, F.n_death, F.n_upd, F.n_comp, F.pool.size(), now() - t0);
    }
  }


  // ------------------------------------------------------------ forward annotation, top dimension
  // For the top dimension the order of the (d+1)-simplices of one value is free (nothing is handed on),
  // so they are visited right after their youngest face sigma (a birth: a death simplex is never the
  // youngest face of a simplex), and only when they matter (RedZeD-style active enumeration):
  //   step 1: the cofacets tau = sigma u {t} with youngest face sigma and another active face; those
  //           faces (sigma \ {u}) u {t} are found in act[sigma \ {u}] (active d-simplices by (d-1)-face);
  //   step 2: if sigma is still active, one more such cofacet (any): its reduced boundary is ann[sigma],
  //           so it kills ann[sigma]'s youngest class and leaves sigma inactive; every remaining cofacet
  //           with youngest face sigma then has no active face and reduced boundary 0.
  // The d-simplices keep the order F, so the births (and the H_d diagram) are those of F.

  // directed edge ids for the graph: eid(x, y) = ebase[x] + rank of y among the neighbours of x
  vector<int> ebase, epre;
  void build_eid() {
    if (!ebase.empty()) return;
    ebase.assign(n + 1, 0);
    init_rows(epre, 1, std::numeric_limits<int>::min() / 2);  // v30: windowed, as the rows (y is a neighbour of x)
    if (pk) { build_eid_p(); return; }
    for (int x = 0; x < n; ++x) {
      int c = 0;
      for (int q = wlo[x]; q < whi[x]; ++q) { epre[(size_t)(wb[x] + q)] = c; c += __builtin_popcountll(row(x)[q]); }
      ebase[x + 1] = ebase[x] + c;
    }
  }
  __attribute__((noinline)) void build_eid_p() {  // v33 (packed rows): per stored word
    for (int x = 0; x < n; ++x) {
      int c = 0;
      for (long long i = ppb[x], e = ppb[x + 1] - 1; i < e; ++i) { epre[(size_t)i] = c; c += __builtin_popcountll(A[(size_t)i]); }
      ebase[x + 1] = ebase[x] + c;
    }
  }
  inline int eid_p(int x, int y) const {
    const long long i = spos(x, y >> 6);
    return ebase[x] + epre[(size_t)i] + __builtin_popcountll(A[(size_t)i] & ((word(1) << (y & 63)) - 1));
  }
  inline int eid(int x, int y) const {
    return ebase[x] + epre[(size_t)(wb[x] + (y >> 6))] + __builtin_popcountll(row(x)[y >> 6] & ((word(1) << (y & 63)) - 1));
  }

  // ------------------------------------------------------------ forward annotation, dimension 1, link certificates
  // The triangles {a, b, t} whose latest edge is e = (a, b), t in L(e), reduce (before any of them is added)
  // r_t = ann(e) + ann(a, t) + ann(b, t).  If t, t' in L(e) are joined by an earlier edge, the triangles
  // {a, t, t'} and {b, t, t'} are already in the complex, the annotations sum to zero on their boundaries,
  // and so r_t = r_t'.  Hence r is constant on each component of the graph that the earlier edges induce on
  // L(e), and once the first triangle (in order F) of a component is taken, the others are positive.  The
  // first triangle t1 = max L(e) is taken; another t is taken only if it could reduce a non-zero vector
  // (when ann(e) is zero after t1: t has an active older face) and it is not certified to lie in the
  // component of t1 (adjacent to t1, or to a common neighbour of t1 in L(e)).  The triangles taken are those
  // that order F takes with a non-zero vector, so the deaths and the clearing set are those of order F.
  // In the forward H1 -> top H2 path only, clear the first triangle of a single-edge value group implicitly.
  // Its unique longest edge is its youngest facet, and t1 = max L(e) gives that edge's oldest cofacet.
  // This is an apparent pair (Bauer, Ripser, Lemma 3.3). Ties and all other deaths still need their keys.
  bool implicit_first_triangle() const { return maxdim == 2 && (mode == 0 || mode == 2); }
  void forward_d1(KeySet& next, bool top) {
    double t0 = now();
    // v30: rows in the window layout.  Without adjacency rows (H_0 / H_1 fused) the windows come from the edges
    // here, in their final labels (the unsorted buckets are still in input labels: lperm)
    if (wlo.empty() && !force_windows && !force_packed && (size_t)n * GW <= ((size_t)1 << 22)) {  // small: full rows
      set_windows([&](auto&& add) { (void)add; });
      pk = false;
      dense_rows = true;
      for (int x = 0; x < n; ++x) { wlo[x] = 0; whi[x] = GW; wb[x] = (long long)x * GW; }
      wwords = (size_t)n * GW;
    }
    if (wlo.empty()) {
      const int* P = lperm.empty() ? nullptr : lperm.data();
      set_windows([&](auto&& add) {
        auto rec = [&](size_t i, bool map) {
          int x = (int)(Rs[i].k >> 32), y = (int)(Rs[i].k & 0xffffffffu);
          if (map) { x = P[x]; y = P[y]; }
          add(x, y);
        };
        if (bucketed) {
          for (size_t j = 0; j + 1 < bk.size(); ++j)
            for (size_t i = bk[j]; i < bk[j + 1]; ++i) rec(i, P && !bk_sorted[j]);
        } else {
          for (size_t i = 0; i < Rs.size(); ++i) rec(i, false);
        }
      });
    }
    if (pk) forward_d1_t<true>(next, top, t0);
    else forward_d1_t<false>(next, top, t0);
  }
  // the common stored words of rows x and y inside [lo, hi): f(k, slot in x, slot in y), increasing (ASC) or
  // decreasing; stops when f returns true and returns whether it did (v33, packed rows)
  template <bool ASC, class F>
  inline bool pboth(int x, int y, int lo, int hi, F&& f) const {
    const bool sw = plen(y) < plen(x);  // the shorter row drives
    const int dr = sw ? y : x, ot = sw ? x : y;
    typename std::conditional<ASC, PCur, PCurD>::type c;
    if constexpr (ASC) c = pcur(ot);
    else c = pcurd(ot);
    return pscan<ASC>(dr, lo, hi, [&](int q, long long sd) -> bool {
      const long long so = c.at(q);
      if (so < 0) return false;
      return sw ? f(q, so, sd) : f(q, sd, so);
    });
  }
  template <bool PK>
  void forward_d1_t(KeySet& next, bool top, double t0) {
    const bool implicit = implicit_first_triangle();
    if (!top) {
      size_t cap = Rs.size() > (size_t)n ? Rs.size() - (size_t)n + 1 : 16;
      if (implicit) {
        // Reserve for the remaining deaths, including tied values. The set grows if necessary.
        size_t equal = 0;
        for (size_t i = 1; i < Rs.size(); ++i) equal += Rs[i].f == Rs[i - 1].f;
        cap = std::min(cap, (size_t)n / 2 + 2 * equal);
      }
      next.init(std::max<size_t>(16, cap));
    }
    Lz F;
    F.use_map = false;
    EdgeMap bmap;  // birth id per edge (births only)
    // v53 sized it for half the edges (fewer copies while it grows); v55: at most 8 per vertex, since an input with
    // all its edges (H1 without trimming: R^10 6000, 1.5e7 edges) has few births per edge and got a 268 MB table
    bmap.init(std::max<size_t>(1024, std::min(Rs.size() / 2, (size_t)8 * (size_t)n)));
    vector<word> LA;  // per vertex x: word q of Low(x) at 2 (wb[x] + q), of ActB(x) at 2 (wb[x] + q) + 1
    init_rows(LA, 2, ~word(0));
    if (prof && PK) fprintf(stderr, "fwd-d1 rows: packed, %zu slots (%.2f per vertex)\n", pslots, n ? (double)pslots / n : 0.0);
    if (prof && !PK) fprintf(stderr, "fwd-d1 rows: %zu words in windows (%.1f per vertex; full rows %d)\n", wwords - (size_t)GW,
                             n ? (double)(wwords - (size_t)GW) / n : 0.0, GW);
    const bool drow = dense_rows;  // (full rows: no window lookups)
    auto LAr = [&](int x) -> word* {  // Low(x) word q at [2q], ActB at [2q + 1]
      return &LA[2 * (size_t)(drow ? (long long)x * GW : wb[x])];
    };
    // v33, packed rows: the slot pair of the stored word k of row x (Low at [0], ActB at [1])
    auto LS = [&](int x, int k) -> word* { return &LA[2 * (size_t)spos(x, k)]; };
    vector<int> actcnt(n, 0);  // set bits of ActB(x)
    // which words of Low(x) are not zero (scans skip the empty words of sparse rows); v30: bit q & 63 of summary
    // word q >> 6, kept for the summary words [slo[x], shi[x]) of x's window.  (v33: packed rows store no empty
    // words, no summary)
    const int GS = (GW + 63) >> 6;
    vector<int> slo(PK ? 0 : n), shi(PK ? 0 : n);
    vector<long long> sb(PK ? 0 : n);
    size_t swords = (size_t)GS;
    for (int x = 0; x < n && !PK; ++x) {
      slo[x] = wlo[x] >> 6;
      shi[x] = whi[x] > wlo[x] ? ((whi[x] - 1) >> 6) + 1 : slo[x];
      if (wcheck) { sb[x] = (long long)x * GS; continue; }
      sb[x] = (long long)swords - slo[x];
      swords += (size_t)(shi[x] - slo[x]);
    }
    vector<word> SL(PK ? 0 : (wcheck ? (size_t)n * GS + 1 : swords + 1), 0);
    if (wcheck && !PK)
      for (int x = 0; x < n; ++x)
        for (int t = 0; t < GS; ++t) if (t < slo[x] || t >= shi[x]) SL[(size_t)x * GS + t] = ~word(0);
    auto SLr = [&](int x) -> word* { return &SL[drow ? (size_t)x * GS : (size_t)sb[x]]; };
    auto smeet = [&](int x, int& lo, int& hi) { if (!drow) { lo = std::max(lo, slo[x]); hi = std::min(hi, shi[x]); } };
    auto la_top = [&](int x) -> const word* {
      if constexpr (PK) return &LA[2 * (size_t)ppb[x]];
      return &LA[2 * (size_t)(wb[x] + std::max(wlo[x], whi[x] - 4))];
    };
    vector<size_t> lst_off;  // v30: L(e) of the group's edges (ties) packed: words [lst_lo, lst_hi) at Lst[lst_off]
    vector<int> lst_lo, lst_hi;  // (v33, packed rows: lst_hi = number of entries, words in lstq)
    vector<int> lstq;
    vector<int> lowc(n, 0);  // |Low(x)|
    vector<int> gbirth, bx, by;
    vector<long long> bs1, bs2;  // v53: the slots of a birth's edge (x, y): word y >> 6 of row x, word x >> 6 of row y
    struct UT { int t; long long sa, sb; };  // a triangle {a, b, t} to take, with the slots of word t >> 6 in rows a, b
    vector<UT> unc;
    vector<word> Lst;
    struct TT { u128 key; int x, y, z; };
    vector<TT> gt;
    long long n_fast = 0, n_first = 0, n_unc = 0, n_cert = 0, n_hop2 = 0, n_gen = 0, n_scan = 0, n_clean = 0, n_count = 0;
    long long n_alt = 0;  // first triangles chosen with inactive faces (v26, top dimension)
    const bool free_first = top && !std::getenv("FPH_NOALT");
    // registered births whose ActB bits are set.  An edge turns inactive lazily (its annotation resolves to
    // zero after deaths), so the bits are cleaned when the list has doubled or when the deaths since the last
    // cleaning reach half of it: every annotation is resolved and the inactive edges are dropped (amortised
    // O(1) per registration or death); with no class alive every edge is inactive
    vector<int> reg;
    size_t next_clean = 4096;
    long long n_alive = 0, deaths_since = 0;
    int fid[4];
    // v53: the slot of word y >> 6 of row x (Low at LA[2 slot], ActB at LA[2 slot + 1]; y is a neighbour of x).  The
    // slots found once are carried along (the edge's own at its Low update, the words of L(e) in the scans), so
    // ActB is read and written without searching the packed rows again
    auto slot_of = [&](int x, int y) -> long long {
      if constexpr (PK) return spos(x, y >> 6);
      return (drow ? (long long)x * GW : wb[x]) + (y >> 6);
    };
    auto bit1 = [&](long long s, int t) -> bool { return (LA[2 * (size_t)s + 1] >> (t & 63)) & 1; };  // ActB
    auto drop_id = [&](int id) {  // birth id's edge is set in ActB and no longer active
      const int x = bx[id], y = by[id];
      LA[2 * (size_t)bs1[id] + 1] &= ~(word(1) << (y & 63));
      LA[2 * (size_t)bs2[id] + 1] &= ~(word(1) << (x & 63));
      --actcnt[x];
      --actcnt[y];
    };
    auto tri_key = [&](int a, int b, int t) -> u128 {  // a > b
      int vs[3];
      if (t > a) { vs[0] = t; vs[1] = a; vs[2] = b; }
      else if (t > b) { vs[0] = a; vs[1] = t; vs[2] = b; }
      else { vs[0] = a; vs[1] = b; vs[2] = t; }
      return pack(vs, 3);
    };
    auto kill = [&](int nf, double v, u128 key, bool clear_implicitly = false) {
      ++F.n_tau;
      const int y = F.process(fid, nf);
      if (y < 0) return;
      ++F.n_death;
      --n_alive;
      ++deaths_since;
      if (!top && !clear_implicitly) next.put(key);
      if (v > F.bs[y].val) { odim.push_back(1); obirth.push_back(F.bs[y].val); odeath.push_back(v); }
    };
    auto new_birth = [&](size_t k, int a, int b, long long sab, long long sba) -> int {
      int vs[2] = {a, b};
      const int id = F.add_birth(Simp{fval(Rs[k].f), pack(vs, 2)});
      ++n_alive;
      bmap.put(ekey(a, b), id);
      bx.push_back(a);
      by.push_back(b);
      bs1.push_back(sab);
      bs2.push_back(sba);
      return id;
    };
    // birth id of the active edge (x, t), else -1 (dropped if inactive); s: the slot of word t >> 6 of row x
    auto face = [&](int x, int t, long long s) -> int {
      if (!bit1(s, t)) return -1;
      const int i = bmap.get(ekey(x, t));
      if (F.len[i] > 0) return i;
      drop_id(i);
      return -1;
    };
    auto face_id = [&](int x, int y) -> int {  // birth id of edge {x, y} if active, else -1 (tie groups)
      const int i = bmap.get(ekey(x, y));
      return (i >= 0 && F.len[i] > 0) ? i : -1;
    };
    // the triangle {a, b, t}; sa, sb: the slots of word t >> 6 in rows a and b
    auto take = [&](int eb, int a, int b, int t, double v, long long sa, long long sb, bool clear_implicitly = false) {
      int nf = 0;
      if (eb >= 0 && F.len[eb] > 0) fid[nf++] = eb;
      const int i1 = face(a, t, sa), i2 = face(b, t, sb);
      if (i1 >= 0) fid[nf++] = i1;
      if (i2 >= 0) fid[nf++] = i2;
      if (nf) kill(nf, v, tri_key(a, b, t), clear_implicitly);
    };
    // H_0 by union-find in the same pass when fused (else the tree edges are marked in E_mst)
    vector<int> uf;
    int comps = n;
    if (fused) { uf.resize(n); for (int i = 0; i < n; ++i) uf[i] = i; }
    auto find = [&](int x) { while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; };
    vector<char> gtree;  // tree flags of the current group
    // the edges Rs[lo, hi), sorted in order F, value group by value group
    auto process_range = [&](size_t lo, size_t NE) {
    size_t gi = lo;
    while (gi < NE) {
      // With no H2 clearing set to pass on, refine ties by inserting each
      // edge followed by the triangles it completes. Every face still comes
      // first, the complex at the end of the value is unchanged, and kill()
      // suppresses zero-length bars. This avoids materializing and sorting
      // potentially cubic lists of tied triangles and reuses link certificates.
      size_t gj = gi + 1;
      const uint64_t vf = Rs[gi].f;
      if (!top) while (gj < NE && Rs[gj].f == vf) ++gj;
      const double v = fval(vf);
      const size_t ge = gj - gi;
      if constexpr (PK) {  // v33: the index and the payload of the next edges' rows (the offsets first)
        if (gj + 16 < NE) {
          __builtin_prefetch(&ppb[Rs[gj + 16].k >> 32]);
          __builtin_prefetch(&ppb[Rs[gj + 16].k & 0xffffffffu]);
        }
        if (gj + 8 < NE) {
          const int pa = (int)(Rs[gj + 8].k >> 32), pb = (int)(Rs[gj + 8].k & 0xffffffffu);
          __builtin_prefetch(&pwid[(size_t)ppb[pa]]);
          __builtin_prefetch(&pwid[(size_t)ppb[pb]]);
          __builtin_prefetch(la_top(pa), 1);
          __builtin_prefetch(la_top(pb), 1);
        }
      } else if (gj + 8 < NE) {  // the words that the next edges read first and set
        const int pa = (int)(Rs[gj + 8].k >> 32), pb = (int)(Rs[gj + 8].k & 0xffffffffu);
        __builtin_prefetch(la_top(pa));
        __builtin_prefetch(la_top(pb));
        __builtin_prefetch(&LAr(pa)[2 * (pb >> 6)], 1);
        __builtin_prefetch(&LAr(pb)[2 * (pa >> 6)], 1);
      }
      gtree.resize(ge);
      for (size_t k = gi; k < gj; ++k) {
        if (!fused) { gtree[k - gi] = E_mst[k]; continue; }
        const int x = find((int)(Rs[k].k >> 32)), y = find((int)(Rs[k].k & 0xffffffffu));
        gtree[k - gi] = x != y;
        if (x != y) {
          uf[x] = y;
          --comps;
          if (v > 0) { odim.push_back(0); obirth.push_back(0.0); odeath.push_back(v); }
        }
      }
      if (PK && ge > 1) {  // v33: L(e) of the group's edges as lists, at most min(|row a|, |row b|) words each
        lst_off.resize(ge);
        lst_hi.resize(ge);
        size_t words = 0;
        for (size_t k = gi; k < gj; ++k) {
          const int a = (int)(Rs[k].k >> 32), b = (int)(Rs[k].k & 0xffffffffu);
          lst_off[k - gi] = words;
          words += (size_t)std::min(plen(a), plen(b));
        }
        if (Lst.size() < words + 1) { Lst.resize(words + 1); lstq.resize(words + 1); }
      } else if (ge > 1) {  // v30: the packed L(e) of the group (leading pad: Lst[lst_off - lo] stays inside)
        lst_off.resize(ge);
        lst_lo.resize(ge);
        lst_hi.resize(ge);
        size_t words = (size_t)GW;
        for (size_t k = gi; k < gj; ++k) {
          const int a = (int)(Rs[k].k >> 32), b = (int)(Rs[k].k & 0xffffffffu);
          int lo = 0, hi = GW;
          meet(a, lo, hi);
          meet(b, lo, hi);
          hi = std::max(lo, hi);
          lst_off[k - gi] = words;
          lst_lo[k - gi] = lo;
          lst_hi[k - gi] = hi;
          words += (size_t)(hi - lo);
        }
        if (Lst.size() < words + 1) Lst.resize(words + 1);
      }
      gbirth.clear();
      long long e_sab = -1, e_sba = -1;  // (the slots of the last edge's own words: a group of one edge uses them)
      for (size_t k = gi; k < gj; ++k) {
        const int a = (int)(Rs[k].k >> 32), b = (int)(Rs[k].k & 0xffffffffu);
        e_sab = slot_of(a, b);
        e_sba = slot_of(b, a);
        if constexpr (PK) {
          if (ge > 1) {  // ties: L(e) before the later edges of the group are added
            word* L = &Lst[lst_off[k - gi]];
            int* Lq = &lstq[lst_off[k - gi]];
            int c = 0;
            pboth<true>(a, b, 0, GW, [&](int q, long long sa, long long sb) -> bool {
              const word w = LA[2 * (size_t)sa] & LA[2 * (size_t)sb];
              if (w) { Lq[c] = q; L[c] = w; ++c; }
              return false;
            });
            lst_hi[k - gi] = c;
          }
          LA[2 * (size_t)e_sab] |= word(1) << (b & 63);
          LA[2 * (size_t)e_sba] |= word(1) << (a & 63);
        } else {
          if (ge > 1) {  // ties: L(e) before the later edges of the group are added
            const int lo = lst_lo[k - gi], hi = lst_hi[k - gi];
            word* L = &Lst[lst_off[k - gi]] - lo;
            const word* Ra = LAr(a);
            const word* Rb = LAr(b);
            for (int q = lo; q < hi; ++q) L[q] = Ra[2 * q] & Rb[2 * q];
          }
          // (adding e does not change Low(a) & Low(b): a is not in Low(a), b not in Low(b))
          LA[2 * (size_t)e_sab] |= word(1) << (b & 63);
          LA[2 * (size_t)e_sba] |= word(1) << (a & 63);
          SLr(a)[b >> 12] |= word(1) << ((b >> 6) & 63);
          SLr(b)[a >> 12] |= word(1) << ((a >> 6) & 63);
        }
        ++lowc[a];
        ++lowc[b];
        if (ge > 1 && !gtree[k - gi]) gbirth.push_back(new_birth(k, a, b, e_sab, e_sba));
      }
      if (ge == 1) {
        const int a = (int)(Rs[gi].k >> 32), b = (int)(Rs[gi].k & 0xffffffffu);
        const bool tree = gtree[0];
        if (actcnt[a] == 0 && actcnt[b] == 0 && (tree || ((top || implicit) && lowc[a] + lowc[b] > n))) {
          // no active edge at a or b: every triangle of e reduces ann(e) alone.  A tree edge has none
          // (nothing happens); without an explicit first key a new class dies at once when L(e) is
          // not empty, which holds when |Low(a) - b| + |Low(b) - a| exceeds the n - 2 other vertices
          if (!tree) { ++n_fast; ++n_count; ++F.n_death; }
          gi = gj;
          continue;
        }
        const word* Ra = PK ? nullptr : LAr(a);
        const word* Rb = PK ? nullptr : LAr(b);
        const word* Sa = PK ? nullptr : SLr(a);
        const word* Sb = PK ? nullptr : SLr(b);
        int sab_lo = 0, sab_hi = GS;  // v30: the summary words of both windows
        if (!PK) {
          smeet(a, sab_lo, sab_hi);
          smeet(b, sab_lo, sab_hi);
        }
        // t1 = max L(e): the words where both rows have bits, from the top.  v26, top dimension: the
        // triangles of one value may be taken in any order (nothing is handed on), so the first triangle may
        // be any {a, b, t0}, t0 in L(e) with (a, t0) and (b, t0) inactive: e's class then dies with a zero
        // annotation (e stays inactive, no record) instead of inheriting ann(a, t1) + ann(b, t1), so fewer
        // births are registered and the active edges spread less.  t0 is looked for in the first few words.
        int t1 = -1, t0 = -1;
        long long s1a = -1, s1b = -1, s0a = -1, s0b = -1;  // (v53: the slots of the words of t1 and t0 in rows a, b)
        const bool want0 = !tree && top && free_first && (actcnt[a] | actcnt[b]);
        if constexpr (PK) {  // v33: the common stored words of a and b, from the top
          int seen = 0;
          pboth<false>(a, b, 0, GW, [&](int q, long long sa, long long sb) -> bool {
            const word w = LA[2 * (size_t)sa] & LA[2 * (size_t)sb];
            if (!w) return false;
            if (t1 < 0) { t1 = q * 64 + 63 - __builtin_clzll(w); s1a = sa; s1b = sb; }
            if (!want0) return true;
            const word wi = w & ~(LA[2 * (size_t)sa + 1] | LA[2 * (size_t)sb + 1]);
            if (wi) { t0 = q * 64 + 63 - __builtin_clzll(wi); s0a = sa; s0b = sb; return true; }
            return ++seen >= 3;
          });
        } else {
          int seen = 0;
          bool done = false;
          for (int s = sab_hi - 1; s >= sab_lo && !done; --s) {
            word m = Sa[s] & Sb[s];
            while (m) {
              const int q = s * 64 + 63 - __builtin_clzll(m);
              m &= ~(word(1) << (q & 63));
              const word w = Ra[2 * q] & Rb[2 * q];
              if (!w) continue;
              if (t1 < 0) { t1 = q * 64 + 63 - __builtin_clzll(w); s1a = slot_of(a, t1); s1b = slot_of(b, t1); }
              if (!want0) { done = true; break; }
              const word wi = w & ~(Ra[2 * q + 1] | Rb[2 * q + 1]);
              if (wi) { t0 = q * 64 + 63 - __builtin_clzll(wi); s0a = slot_of(a, t0); s0b = slot_of(b, t0); done = true; break; }
              if (++seen >= 3) { done = true; break; }
            }
          }
        }
        int eb = -1;
        if (t1 < 0) {  // no triangle: a birth stays alive
          if (!tree) { eb = new_birth(gi, a, b, e_sab, e_sba); gbirth.push_back(eb); }
        } else {
          int tz = t1;  // the first triangle {a, b, tz} taken
          long long sza = s1a, szb = s1b;
          bool zfirst = !tree && (actcnt[a] == 0 || !bit1(s1a, t1)) && (actcnt[b] == 0 || !bit1(s1b, t1));
          if (!zfirst && t0 >= 0) { tz = t0; sza = s0a; szb = s0b; zfirst = true; ++n_alt; }
          if (zfirst) {
            // tz kills the new class at once (zero persistence, nothing refers to it): no record
            ++n_fast;
            ++F.n_death;
            if (!top && !implicit) next.put(tri_key(a, b, tz));
          } else {
            if (!tree) { eb = new_birth(gi, a, b, e_sab, e_sba); gbirth.push_back(eb); }
            ++n_first;
            take(eb, a, b, tz, v, sza, szb, implicit);
          }
          const bool aemp = eb < 0 || F.len[eb] == 0;
          if (!aemp || actcnt[a] > 0 || actcnt[b] > 0) {
            ++n_scan;
            unc.clear();
            const word* R1 = PK ? nullptr : LAr(tz);  // Low(tz) at the even words
            const word* S1 = PK ? nullptr : SLr(tz);
            int hub[4], nhub = 0, hpos = 0;
            if constexpr (PK) {  // v33: the same scan over the common stored words of a and b
              const int qh = t1 >> 6, qz = tz >> 6;
              PCurD cz = pcurd(tz);
              pboth<false>(a, b, 0, qh + 1, [&](int q, long long sa, long long sb) -> bool {
                word L = LA[2 * (size_t)sa] & LA[2 * (size_t)sb];
                if (q == qh) L &= (t1 & 63) == 63 ? ~word(0) : ((word(1) << ((t1 & 63) + 1)) - 1);
                if (q == qz) L &= ~(word(1) << (tz & 63));
                const word T = aemp ? (L & (LA[2 * (size_t)sa + 1] | LA[2 * (size_t)sb + 1])) : L;
                if (!T) return false;
                const long long sz = cz.at(q);
                word U = T & ~(sz >= 0 ? LA[2 * (size_t)sz] : word(0));
                n_cert += __builtin_popcountll(T & ~U);
                while (U) {
                  const int bt = 63 - __builtin_clzll(U);
                  U &= ~(word(1) << bt);
                  const int t = q * 64 + bt;
                  // adjacent to a hub (a vertex of L(e) adjacent to t1) found before for this edge?
                  bool ok = false;
                  for (int h = 0; h < nhub; ++h) {
                    const long long sh = ppos(hub[h], q);
                    if (sh >= 0 && ((LA[2 * (size_t)sh] >> bt) & 1)) { ok = true; break; }
                  }
                  if (ok) { ++n_cert; continue; }
                  const int xs4[4] = {t, tz, a, b};
                  ok = pand<false>(LA.data(), 2, xs4, 4, 0, GW, [&](int p, word c) -> bool {
                    hub[hpos] = p * 64 + 63 - __builtin_clzll(c);
                    hpos = (hpos + 1) & 3;
                    if (nhub < 4) ++nhub;
                    return true;
                  });
                  if (ok) { ++n_cert; ++n_hop2; } else unc.push_back({t, sa, sb});
                }
                return false;
              });
            } else {
              // the other vertices of L(e) (all <= t1 = max L(e)), except tz
              const int qh = t1 >> 6, qz = tz >> 6;
              for (int s = std::min(qh >> 6, sab_hi - 1); s >= sab_lo; --s) {
               word sm = Sa[s] & Sb[s];
               if (s == (qh >> 6)) sm &= (qh & 63) == 63 ? ~word(0) : ((word(1) << ((qh & 63) + 1)) - 1);
               while (sm) {
                const int q = s * 64 + 63 - __builtin_clzll(sm);
                sm &= ~(word(1) << (q & 63));
                word L = Ra[2 * q] & Rb[2 * q];
                if (q == qh) L &= (t1 & 63) == 63 ? ~word(0) : ((word(1) << ((t1 & 63) + 1)) - 1);
                if (q == qz) L &= ~(word(1) << (tz & 63));
                const word T = aemp ? (L & (Ra[2 * q + 1] | Rb[2 * q + 1])) : L;
                if (!T) continue;
                word U = T & ~(inwin(tz, q) ? R1[2 * q] : word(0));
                n_cert += __builtin_popcountll(T & ~U);
                while (U) {
                  const int bt = 63 - __builtin_clzll(U);
                  U &= ~(word(1) << bt);
                  const int t = q * 64 + bt;
                  // adjacent to a hub (a vertex of L(e) adjacent to t1) found before for this edge?
                  bool ok = false;
                  for (int h = 0; h < nhub; ++h)
                    if (inwin(hub[h], q) && ((LAr(hub[h])[2 * q] >> bt) & 1)) { ok = true; break; }
                  if (ok) { ++n_cert; continue; }
                  const word* Rt = LAr(t);
                  const word* St = SLr(t);
                  int s2lo = sab_lo, s2hi = sab_hi;
                  smeet(t, s2lo, s2hi);
                  smeet(tz, s2lo, s2hi);
                  for (int s2 = s2hi - 1; s2 >= s2lo && !ok; --s2) {
                    word m2 = St[s2] & S1[s2] & Sa[s2] & Sb[s2];
                    while (m2) {
                      const int p = s2 * 64 + 63 - __builtin_clzll(m2);
                      m2 &= ~(word(1) << (p & 63));
                      const word c = Rt[2 * p] & R1[2 * p] & Ra[2 * p] & Rb[2 * p];
                      if (c) {
                        ok = true;
                        hub[hpos] = p * 64 + 63 - __builtin_clzll(c);
                        hpos = (hpos + 1) & 3;
                        if (nhub < 4) ++nhub;
                        break;
                      }
                    }
                  }
                  if (ok) { ++n_cert; ++n_hop2; } else unc.push_back({t, slot_of(a, t), slot_of(b, t)});
                }
               }
              }
            }
            for (const UT& u : unc) { ++n_unc; take(eb, a, b, u.t, v, u.sa, u.sb); }
          }
        }
      } else {  // ties: all triangles of the group in order F
        gt.clear();
        for (size_t k = gi; k < gj; ++k) {
          const int ev[2] = {(int)(Rs[k].k >> 32), (int)(Rs[k].k & 0xffffffffu)};
          const int lo = PK ? 0 : lst_lo[k - gi], hi = lst_hi[k - gi];  // (v33, packed: entries [0, hi) of a list)
          const word* L = PK ? &Lst[lst_off[k - gi]] : &Lst[lst_off[k - gi]] - lo;
          for (int q = lo; q < hi; ++q) {
            word w = L[q];
            const int qw = PK ? lstq[lst_off[k - gi] + q] : q;
            while (w) {
              int bt = __builtin_ctzll(w);
              w &= w - 1;
              const int t = qw * 64 + bt;
              int vs[3];
              if (t > ev[0]) { vs[0] = t; vs[1] = ev[0]; vs[2] = ev[1]; }
              else if (t > ev[1]) { vs[0] = ev[0]; vs[1] = t; vs[2] = ev[1]; }
              else { vs[0] = ev[0]; vs[1] = ev[1]; vs[2] = t; }
              gt.push_back({pack(vs, 3), vs[0], vs[1], vs[2]});
            }
          }
        }
        std::sort(gt.begin(), gt.end(), [](const TT& x, const TT& y) { return x.key > y.key; });
        for (const TT& tt : gt) {
          ++n_gen;
          int nf = 0, i0 = face_id(tt.x, tt.y), i1 = face_id(tt.x, tt.z), i2 = face_id(tt.y, tt.z);
          if (i0 >= 0) fid[nf++] = i0;
          if (i1 >= 0) fid[nf++] = i1;
          if (i2 >= 0) fid[nf++] = i2;
          if (nf) kill(nf, v, tt.key);
        }
      }
      for (int id : gbirth) {
        if (F.len[id] == 0) continue;
        const int x = bx[id], y = by[id];
        LA[2 * (size_t)bs1[id] + 1] |= word(1) << (y & 63);
        LA[2 * (size_t)bs2[id] + 1] |= word(1) << (x & 63);
        ++actcnt[x];
        ++actcnt[y];
        reg.push_back(id);
      }
      if (!reg.empty() && (reg.size() >= next_clean || 2 * deaths_since >= (long long)reg.size() + 64)) {
        ++n_clean;
        size_t w = 0;
        for (size_t r = 0; r < reg.size(); ++r) {
          const int id = reg[r];
          if (r + 8 < reg.size()) {
            const int ip = reg[r + 8];
            __builtin_prefetch(&LA[2 * (size_t)bs1[ip]]);
            __builtin_prefetch(&F.len[ip]);
            __builtin_prefetch(&actcnt[bx[ip]]);
            __builtin_prefetch(&actcnt[by[ip]]);
          }
          if (!bit1(bs1[id], by[id])) continue;  // dropped already
          if (n_alive > 0 && F.len[id] > 0) F.expand(id);
          if (n_alive == 0 || F.len[id] == 0) { drop_id(id); continue; }
          reg[w++] = id;
        }
        reg.resize(w);
        next_clean = std::max<size_t>(4096, 2 * w);
        deaths_since = 0;
      }
      gi = gj;
    }
    };
    // v53: dimension 1 on two threads (packed rows, the edges in one sorted run).  What a group needs from Low alone
    // is computed by a second thread on its own copy of Low (PL), chunk by chunk: the tree flags, the slots of the
    // edges' own words, t1 = max L(e) with its word's slots, for ties the group's triangles sorted, and while that
    // thread is 4096 edges or more ahead also every word of L(e) with its slots and D = L(e) minus Low(t1).  This
    // thread applies the same Low updates to LA, where the scans read Low at e's time (the 2-step checks, Low(tz) when
    // tz is not t1, the words of L(e) when no list was made), and runs the steps in the same order: every decision is
    // the one of process_range.  FPH_PIPE=0|1 (off / on whatever the size; FPH_PIPE1 for dimension 1 alone),
    // FPH_PIPE1_EDGES (edges per chunk), FPH_PIPE1_LISTS=0|1 (the lists of L(e) never / always): tests
    struct D1E { long long sab, sba, s1a, s1b; int t1, w0, w1; unsigned char tree, cnt, full; };
    struct D1W { int q; long long sa, sb; word L, D; };  // a word of L(e) = Low(a) & Low(b), its slots in a, b, D
    struct D1G { size_t gi, gj; int e0, g0, g1; };       // edges Rs[gi, gj) at ed[e0 ..], ties' triangles gt[g0, g1)
    struct D1C { vector<D1G> grps; vector<D1E> ed; vector<D1W> wl; vector<TT> gt; bool last = false; };
    const char* pe1 = std::getenv("FPH_PIPE1") ? std::getenv("FPH_PIPE1") : std::getenv("FPH_PIPE");  // (FPH_PIPE1: d1 alone)
    const int pipe1_cfg = pe1 && (pe1[0] == '0' || pe1[0] == '1') ? pe1[0] - '0' : -1;
    const bool pipe1 = PK && !bucketed && T >= 2 && !Rs.empty() && (pipe1_cfg == 1 || (pipe1_cfg < 0 && Rs.size() >= 4096));
    const size_t pipe1_edges = std::getenv("FPH_PIPE1_EDGES") ? (size_t)std::max(1, std::atoi(std::getenv("FPH_PIPE1_EDGES"))) : 4096;
    const char* pl1 = std::getenv("FPH_PIPE1_LISTS");
    const int lists_cfg = pl1 && (pl1[0] == '0' || pl1[0] == '1') ? pl1[0] - '0' : -1;
    const long long ahead1 = 4096;  // lists while the producer is this many edges ahead of the steps
    std::atomic<long long> consumed1{0};
    double t1_wait = 0;
    long long n_full1 = 0, n_edges1 = 0;
    auto run_pipe1 = [&]() {
      if constexpr (PK) {
        const size_t NE = Rs.size();
        vector<word> PL(pslots + 8, 0);  // the producer's Low (slot s: word of Low at PL[s]; LA keeps it at LA[2 s])
        vector<int> plowc(n, 0);
        // one value group of the producer, from Rs[gi]; returns its end
        long long produced = 0;
        auto produce = [&](D1C& c, size_t gi) -> size_t {
          const bool full = lists_cfg == 1 || (lists_cfg < 0 && produced - consumed1.load(std::memory_order_relaxed) >= ahead1);
          size_t gj = gi;
          const uint64_t vf = Rs[gi].f;
          while (gj < NE && Rs[gj].f == vf) ++gj;
          const size_t ge = gj - gi;
          if (gj + 16 < NE) {
            __builtin_prefetch(&ppb[Rs[gj + 16].k >> 32]);
            __builtin_prefetch(&ppb[Rs[gj + 16].k & 0xffffffffu]);
          }
          if (gj + 8 < NE) {
            const int pa = (int)(Rs[gj + 8].k >> 32), pb = (int)(Rs[gj + 8].k & 0xffffffffu);
            __builtin_prefetch(&pwid[(size_t)ppb[pa]]);
            __builtin_prefetch(&pwid[(size_t)ppb[pb]]);
            __builtin_prefetch(&PL[(size_t)std::max(0LL, ppb[pa + 1] - 2)], 1);
            __builtin_prefetch(&PL[(size_t)std::max(0LL, ppb[pb + 1] - 2)], 1);
          }
          D1G G{gi, gj, (int)c.ed.size(), (int)c.gt.size(), 0};
          for (size_t k = gi; k < gj; ++k) {
            const int a = (int)(Rs[k].k >> 32), b = (int)(Rs[k].k & 0xffffffffu);
            unsigned char tree;
            if (fused) {
              const int x = find(a), y = find(b);
              tree = x != y;
              if (x != y) uf[x] = y;
            } else
              tree = E_mst[k];
            D1E e{spos(a, b >> 6), spos(b, a >> 6), -1, -1, -1, (int)c.wl.size(), (int)c.wl.size(), tree, 0, full};
            if (ge > 1)  // ties: the triangles of L(e) before e and the later edges of the group are added
              pboth<true>(a, b, 0, GW, [&](int q, long long sa, long long sb) -> bool {
                word w = PL[(size_t)sa] & PL[(size_t)sb];
                while (w) {
                  const int t = q * 64 + __builtin_ctzll(w);
                  w &= w - 1;
                  int vs[3];
                  if (t > a) { vs[0] = t; vs[1] = a; vs[2] = b; }
                  else if (t > b) { vs[0] = a; vs[1] = t; vs[2] = b; }
                  else { vs[0] = a; vs[1] = b; vs[2] = t; }
                  c.gt.push_back({pack(vs, 3), vs[0], vs[1], vs[2]});
                }
                return false;
              });
            PL[(size_t)e.sab] |= word(1) << (b & 63);
            PL[(size_t)e.sba] |= word(1) << (a & 63);
            ++plowc[a];
            ++plowc[b];
            e.cnt = plowc[a] + plowc[b] > n;
            if (ge == 1) {  // L(e) from the top: t1 and its word's slots, all its words when full (adding e does not change L(e))
              int t1 = -1, qz = -1;
              PCurD cz{nullptr, 0, -1, 0};
              pboth<false>(a, b, 0, GW, [&](int q, long long sa, long long sb) -> bool {
                const word w = PL[(size_t)sa] & PL[(size_t)sb];
                if (!w) return false;
                if (t1 < 0) {
                  t1 = q * 64 + 63 - __builtin_clzll(w);
                  qz = q;
                  e.s1a = sa;
                  e.s1b = sb;
                  if (!full) return true;
                  cz = pcurd(t1);
                }
                const long long sz = cz.at(q);
                word D = w & ~(sz >= 0 ? PL[(size_t)sz] : word(0));
                if (q == qz) D &= ~(word(1) << (t1 & 63));
                c.wl.push_back({q, sa, sb, w, D});
                return false;
              });
              e.t1 = t1;
              e.w1 = (int)c.wl.size();
              n_full1 += full;  // (read after the join)
            }
            c.ed.push_back(e);
          }
          produced += (long long)ge;
          if (ge > 1 && c.gt.size() - (size_t)G.g0 > 1)
            std::sort(c.gt.begin() + G.g0, c.gt.end(), [](const TT& x, const TT& y) { return x.key > y.key; });
          G.g1 = (int)c.gt.size();
          c.grps.push_back(G);
          return gj;
        };
        // the steps of one group, in order (process_range's, with what the producer found)
        auto consume = [&](const D1C& c, const D1G& G) {
          const size_t gi = G.gi, gj = G.gj, ge = gj - gi;
          const double v = fval(Rs[gi].f);
          if (fused)
            for (size_t k = gi; k < gj; ++k)
              if (c.ed[(size_t)G.e0 + (k - gi)].tree) {
                --comps;
                if (v > 0) { odim.push_back(0); obirth.push_back(0.0); odeath.push_back(v); }
              }
          gbirth.clear();
          for (size_t k = gi; k < gj; ++k) {
            const D1E& e = c.ed[(size_t)G.e0 + (k - gi)];
            const int a = (int)(Rs[k].k >> 32), b = (int)(Rs[k].k & 0xffffffffu);
            LA[2 * (size_t)e.sab] |= word(1) << (b & 63);
            LA[2 * (size_t)e.sba] |= word(1) << (a & 63);
            if (ge > 1 && !e.tree) gbirth.push_back(new_birth(k, a, b, e.sab, e.sba));
          }
          if (ge == 1) {
            const D1E& e = c.ed[(size_t)G.e0];
            const int a = (int)(Rs[gi].k >> 32), b = (int)(Rs[gi].k & 0xffffffffu);
            const bool tree = e.tree;
            if (actcnt[a] == 0 && actcnt[b] == 0 && (tree || ((top || implicit) && e.cnt))) {
              if (!tree) { ++n_fast; ++n_count; ++F.n_death; }
              return;
            }
            const int t1 = e.t1;
            // the nonzero words of L(e) below qlim from the top: the producer's list, or merged here from LA (Low at
            // e's time; D unknown, ~0); f(q, sa, sb, word, D) returns true to stop
            auto each_word = [&](int qlim, auto&& f) {
              if (e.full) {
                for (int i = e.w0; i < e.w1; ++i) {
                  const D1W& w = c.wl[(size_t)i];
                  if (w.q < qlim && f(w.q, w.sa, w.sb, w.L, w.D)) return;
                }
              } else
                pboth<false>(a, b, 0, qlim, [&](int q, long long sa, long long sb) -> bool {
                  const word w = LA[2 * (size_t)sa] & LA[2 * (size_t)sb];
                  return w && f(q, sa, sb, w, ~word(0));
                });
            };
            int t0 = -1;
            long long s0a = -1, s0b = -1;
            const bool want0 = !tree && top && free_first && (actcnt[a] | actcnt[b]);
            if (t1 >= 0 && want0) {
              int seen = 0;
              each_word(GW, [&](int q, long long sa, long long sb, word w, word) -> bool {
                const word wi = w & ~(LA[2 * (size_t)sa + 1] | LA[2 * (size_t)sb + 1]);
                if (wi) { t0 = q * 64 + 63 - __builtin_clzll(wi); s0a = sa; s0b = sb; return true; }
                return ++seen >= 3;
              });
            }
            int eb = -1;
            if (t1 < 0) {  // no triangle: a birth stays alive
              if (!tree) { eb = new_birth(gi, a, b, e.sab, e.sba); gbirth.push_back(eb); }
            } else {
              int tz = t1;
              long long sza = e.s1a, szb = e.s1b;
              bool zfirst = !tree && (actcnt[a] == 0 || !bit1(e.s1a, t1)) && (actcnt[b] == 0 || !bit1(e.s1b, t1));
              if (!zfirst && t0 >= 0) { tz = t0; sza = s0a; szb = s0b; zfirst = true; ++n_alt; }
              if (zfirst) {
                ++n_fast;
                ++F.n_death;
                if (!top && !implicit) next.put(tri_key(a, b, tz));
              } else {
                if (!tree) { eb = new_birth(gi, a, b, e.sab, e.sba); gbirth.push_back(eb); }
                ++n_first;
                take(eb, a, b, tz, v, sza, szb, implicit);
              }
              const bool aemp = eb < 0 || F.len[eb] == 0;
              if (!aemp || actcnt[a] > 0 || actcnt[b] > 0) {
                ++n_scan;
                unc.clear();
                int hub[4], nhub = 0, hpos = 0;
                const int qh = t1 >> 6, qz = tz >> 6;
                const bool useD = e.full && tz == t1;  // (the producer's D is relative to t1)
                PCurD cz{nullptr, 0, -1, 0};
                if (!useD) cz = pcurd(tz);
                each_word(qh + 1, [&](int q, long long sa, long long sb, word L, word D) -> bool {
                  if (q == qh) L &= (t1 & 63) == 63 ? ~word(0) : ((word(1) << ((t1 & 63) + 1)) - 1);
                  if (q == qz) L &= ~(word(1) << (tz & 63));
                  const word T = aemp ? (L & (LA[2 * (size_t)sa + 1] | LA[2 * (size_t)sb + 1])) : L;
                  if (!T) return false;
                  word U;
                  if (useD) U = T & D;
                  else {
                    const long long sz = cz.at(q);
                    U = T & ~(sz >= 0 ? LA[2 * (size_t)sz] : word(0));
                  }
                  n_cert += __builtin_popcountll(T & ~U);
                  while (U) {
                    const int bt = 63 - __builtin_clzll(U);
                    U &= ~(word(1) << bt);
                    const int t = q * 64 + bt;
                    bool ok = false;
                    for (int h = 0; h < nhub; ++h) {
                      const long long sh = ppos(hub[h], q);
                      if (sh >= 0 && ((LA[2 * (size_t)sh] >> bt) & 1)) { ok = true; break; }
                    }
                    if (ok) { ++n_cert; continue; }
                    auto hubbed = [&](int pq, word cw) -> bool {
                      hub[hpos] = pq * 64 + 63 - __builtin_clzll(cw);
                      hpos = (hpos + 1) & 3;
                      if (nhub < 4) ++nhub;
                      return true;
                    };
                    if (e.full) {  // the list holds Low(a) & Low(b): only the rows of t and tz are searched
                      PCurD ct = pcurd(t), cz2 = pcurd(tz);
                      for (int i = e.w0; i < e.w1 && !ok; ++i) {
                        const D1W& w2 = c.wl[(size_t)i];
                        const long long st = ct.at(w2.q);
                        if (st < 0) continue;
                        const long long sz2 = cz2.at(w2.q);
                        if (sz2 < 0) continue;
                        const word cw = w2.L & LA[2 * (size_t)st] & LA[2 * (size_t)sz2];
                        if (cw) ok = hubbed(w2.q, cw);
                      }
                    } else {
                      const int xs4[4] = {t, tz, a, b};
                      ok = pand<false>(LA.data(), 2, xs4, 4, 0, GW, hubbed);
                    }
                    if (ok) { ++n_cert; ++n_hop2; } else unc.push_back({t, sa, sb});
                  }
                  return false;
                });
                for (const UT& u : unc) { ++n_unc; take(eb, a, b, u.t, v, u.sa, u.sb); }
              }
            }
          } else {  // ties: all triangles of the group in order F
            for (int i = G.g0; i < G.g1; ++i) {
              const TT& tt = c.gt[(size_t)i];
              ++n_gen;
              int nf = 0, i0 = face_id(tt.x, tt.y), i1 = face_id(tt.x, tt.z), i2 = face_id(tt.y, tt.z);
              if (i0 >= 0) fid[nf++] = i0;
              if (i1 >= 0) fid[nf++] = i1;
              if (i2 >= 0) fid[nf++] = i2;
              if (nf) kill(nf, v, tt.key);
            }
          }
          for (int id : gbirth) {
            if (F.len[id] == 0) continue;
            const int x = bx[id], y = by[id];
            LA[2 * (size_t)bs1[id] + 1] |= word(1) << (y & 63);
            LA[2 * (size_t)bs2[id] + 1] |= word(1) << (x & 63);
            ++actcnt[x];
            ++actcnt[y];
            reg.push_back(id);
          }
          if (!reg.empty() && (reg.size() >= next_clean || 2 * deaths_since >= (long long)reg.size() + 64)) {
            ++n_clean;
            size_t w = 0;
            for (size_t r = 0; r < reg.size(); ++r) {
              const int id = reg[r];
              if (r + 8 < reg.size()) {
                const int ip = reg[r + 8];
                __builtin_prefetch(&LA[2 * (size_t)bs1[ip]]);
                __builtin_prefetch(&F.len[ip]);
                __builtin_prefetch(&actcnt[bx[ip]]);
                __builtin_prefetch(&actcnt[by[ip]]);
              }
              if (!bit1(bs1[id], by[id])) continue;  // dropped already
              if (n_alive > 0 && F.len[id] > 0) F.expand(id);
              if (n_alive == 0 || F.len[id] == 0) { drop_id(id); continue; }
              reg[w++] = id;
            }
            reg.resize(w);
            next_clean = std::max<size_t>(4096, 2 * w);
            deaths_since = 0;
          }
        };
        D1C pool[4];
        std::mutex mu;
        std::condition_variable cv;
        vector<D1C*> freeq{&pool[0], &pool[1], &pool[2], &pool[3]};
        std::deque<D1C*> ready;
        bool stop = false, pfail = false;
        std::exception_ptr perr;
        std::thread prod([&]() {
          try {
            size_t gi = 0;
            for (;;) {
              D1C* c;
              {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !freeq.empty(); });
                if (stop) return;
                c = freeq.back();
                freeq.pop_back();
              }
              c->grps.clear();
              c->ed.clear();
              c->wl.clear();
              c->gt.clear();
              do gi = produce(*c, gi);
              while (gi < NE && c->ed.size() < pipe1_edges && c->wl.size() < ((size_t)1 << 18) && c->gt.size() < ((size_t)1 << 18));
              c->last = gi >= NE;
              const bool last = c->last;
              {
                std::lock_guard<std::mutex> lk(mu);
                ready.push_back(c);
              }
              cv.notify_all();
              if (last) return;
            }
          } catch (...) {
            std::lock_guard<std::mutex> lk(mu);
            perr = std::current_exception();
            pfail = true;
            cv.notify_all();
          }
        });
        try {
          for (;;) {
            D1C* c;
            {
              const double tw = prof ? now() : 0;
              std::unique_lock<std::mutex> lk(mu);
              cv.wait(lk, [&] { return pfail || !ready.empty(); });
              if (ready.empty()) std::rethrow_exception(perr);
              c = ready.front();
              ready.pop_front();
              if (prof) t1_wait += now() - tw;
            }
            // what the steps of the next edges read and write first (their own Low words, ActB at t1's word, the
            // counters, the birth map's slot); the chunk's edges are Rs[base ..] in order
            const size_t base = c->grps.empty() ? 0 : c->grps[0].gi, ne = c->ed.size();
            size_t pf = 0;
            for (const D1G& G : c->grps) {
              for (const size_t until = std::min(ne, (size_t)G.e0 + 10); pf < until; ++pf) {
                const D1E& e = c->ed[pf];
                const int pa = (int)(Rs[base + pf].k >> 32), pb = (int)(Rs[base + pf].k & 0xffffffffu);
                __builtin_prefetch(&LA[2 * (size_t)e.sab], 1);
                __builtin_prefetch(&LA[2 * (size_t)e.sba], 1);
                __builtin_prefetch(&actcnt[pa]);
                __builtin_prefetch(&actcnt[pb]);
                if (e.t1 >= 0) {  // (and the birth map's slots of the first triangle's faces (a, t1), (b, t1))
                  __builtin_prefetch(&LA[2 * (size_t)e.s1a]);
                  __builtin_prefetch(&LA[2 * (size_t)e.s1b]);
                  __builtin_prefetch(&bmap.t[EdgeMap::hsh(ekey(pa, e.t1)) & bmap.mask]);
                  __builtin_prefetch(&bmap.t[EdgeMap::hsh(ekey(pb, e.t1)) & bmap.mask]);
                }
                __builtin_prefetch(&bmap.t[EdgeMap::hsh(ekey(pa, pb)) & bmap.mask]);
              }
              consume(*c, G);
              n_edges1 += (long long)(G.gj - G.gi);
            }
            consumed1.store(n_edges1, std::memory_order_relaxed);
            const bool last = c->last;
            {
              std::lock_guard<std::mutex> lk(mu);
              freeq.push_back(c);
            }
            cv.notify_all();
            if (last) break;
          }
        } catch (...) {
          {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
          }
          cv.notify_all();
          prod.join();
          throw;
        }
        prod.join();
      }
    };
    // v26, unsorted buckets (top dimension).  If no class is alive at the start of a bucket and every edge
    // e = (a, b) of the bucket already has a common neighbour z there (a and b joined to z by edges of
    // earlier buckets: |Low(a)| + |Low(b)| > n - 2, else a word of Low(a) & Low(b)), then the bucket changes
    // nothing: each annotation is zero, so the first triangle {a, b, t1} of e kills e's new class at once
    // (zero persistence) and its other triangles reduce zero vectors; e is no tree edge (a, b already joined
    // through z).  Such a bucket is never sorted: its edges are only added to Low.  The test is order-free
    // (z in the bucket start's Low sets is earlier than every edge of the bucket), so the bucket keeps its
    // input order, and it stops at the first edge without such a z (the bucket is then sorted and run).
    long long n_btry = 0, n_bbuck = 0, n_bedges = 0, n_bcount = 0, n_bexact = 0;
    double tt_boring = 0, tt_sort = 0, tt_exact = 0;
    // With classes alive the same holds edge by edge when neither a nor b has an active edge (actcnt, which
    // may count edges that turned inactive, so the test is only stricter): every face annotation of the
    // triangles of e other than e is zero.  (No edge of such a bucket is registered, so actcnt stays put.)
    const size_t PD = 12;  // prefetch distance (the rows are random accesses)
    // the test: every edge of Rs[lo, hi) has a common neighbour in the current Low sets (and, with classes
    // alive, no active edge at its ends); cnt += the edges passed by count
    auto bucket_test = [&](size_t lo, size_t hi, bool any_alive, long long& cnt) -> bool {
      const int* P = lperm.empty() ? nullptr : lperm.data();
      for (size_t i = lo; i < hi; ++i) {
        if constexpr (PK) {  // v33: the offsets two steps ahead, then the words and the payload
          if (i + 2 * PD < hi) {
            int pa = (int)(Rs[i + 2 * PD].k >> 32), pb = (int)(Rs[i + 2 * PD].k & 0xffffffffu);
            if (P) { pa = P[pa]; pb = P[pb]; }
            __builtin_prefetch(&ppb[pa]);
            __builtin_prefetch(&ppb[pb]);
          }
          if (i + PD < hi) {
            int pa = (int)(Rs[i + PD].k >> 32), pb = (int)(Rs[i + PD].k & 0xffffffffu);
            if (P) { pa = P[pa]; pb = P[pb]; }
            __builtin_prefetch(&pwid[(size_t)ppb[pa]]);
            __builtin_prefetch(&pwid[(size_t)ppb[pb]]);
            __builtin_prefetch(la_top(pa));
            __builtin_prefetch(la_top(pb));
          }
        } else if (i + PD < hi) {
          int pa = (int)(Rs[i + PD].k >> 32), pb = (int)(Rs[i + PD].k & 0xffffffffu);
          if (P) { pa = P[pa]; pb = P[pb]; }
          __builtin_prefetch(&SLr(pb)[drow ? 0 : slo[pb]]);
          __builtin_prefetch(&SLr(pa)[drow ? 0 : slo[pa]]);
        }
        int a = (int)(Rs[i].k >> 32), b = (int)(Rs[i].k & 0xffffffffu);
        if (P) { a = P[a]; b = P[b]; }
        if (any_alive && (actcnt[a] | actcnt[b])) return false;
        if (lowc[a] + lowc[b] > n - 2) { ++cnt; continue; }
        if constexpr (PK) {
          if (!pboth<true>(a, b, 0, GW, [&](int, long long sa, long long sb) -> bool { return (LA[2 * (size_t)sa] & LA[2 * (size_t)sb]) != 0; }))
            return false;
          continue;
        }
        const word* Sa = SLr(a);
        const word* Sb = SLr(b);
        const word* Ra = LAr(a);
        const word* Rb = LAr(b);
        bool ok = false;
        int s0 = 0, se = GS;
        smeet(a, s0, se);
        smeet(b, s0, se);
        for (int s = s0; s < se && !ok; ++s) {
          word m = Sa[s] & Sb[s];
          while (m) {
            const int q = s * 64 + __builtin_ctzll(m);
            m &= m - 1;
            if (Ra[2 * q] & Rb[2 * q]) { ok = true; break; }
          }
        }
        if (!ok) return false;
      }
      return true;
    };
    auto bucket_add = [&](size_t lo, size_t hi) {  // the edges of Rs[lo, hi) into Low
      const int* P = lperm.empty() ? nullptr : lperm.data();
      for (size_t i = lo; i < hi; ++i) {
        if constexpr (PK) {
          if (i + 2 * PD < hi) {
            int pa = (int)(Rs[i + 2 * PD].k >> 32), pb = (int)(Rs[i + 2 * PD].k & 0xffffffffu);
            if (P) { pa = P[pa]; pb = P[pb]; }
            __builtin_prefetch(&ppb[pa]);
            __builtin_prefetch(&ppb[pb]);
          }
          if (i + PD < hi) {
            int pa = (int)(Rs[i + PD].k >> 32), pb = (int)(Rs[i + PD].k & 0xffffffffu);
            if (P) { pa = P[pa]; pb = P[pb]; }
            __builtin_prefetch(&pwid[(size_t)ppb[pa]]);
            __builtin_prefetch(&pwid[(size_t)ppb[pb]]);
            __builtin_prefetch(la_top(pa), 1);
            __builtin_prefetch(la_top(pb), 1);
          }
          int a = (int)(Rs[i].k >> 32), b = (int)(Rs[i].k & 0xffffffffu);
          if (P) { a = P[a]; b = P[b]; }
          LS(a, b >> 6)[0] |= word(1) << (b & 63);
          LS(b, a >> 6)[0] |= word(1) << (a & 63);
          ++lowc[a];
          ++lowc[b];
          continue;
        }
        if (i + PD < hi) {
          int pa = (int)(Rs[i + PD].k >> 32), pb = (int)(Rs[i + PD].k & 0xffffffffu);
          if (P) { pa = P[pa]; pb = P[pb]; }
          __builtin_prefetch(&LAr(pa)[2 * (pb >> 6)], 1);
          __builtin_prefetch(&LAr(pb)[2 * (pa >> 6)], 1);
          __builtin_prefetch(&SLr(pb)[drow ? 0 : slo[pb]], 1);
        }
        int a = (int)(Rs[i].k >> 32), b = (int)(Rs[i].k & 0xffffffffu);
        if (P) { a = P[a]; b = P[b]; }
        LAr(a)[2 * (b >> 6)] |= word(1) << (b & 63);
        LAr(b)[2 * (a >> 6)] |= word(1) << (a & 63);
        SLr(a)[b >> 12] |= word(1) << ((b >> 6) & 63);
        SLr(b)[a >> 12] |= word(1) << ((a >> 6) & 63);
        ++lowc[a];
        ++lowc[b];
      }
    };
    if (bucketed) {
      const size_t NB = bk.size() - 1;
      // A triangle with two strictly earlier edges rules out a new H1
      // interval (the relative-neighborhood graph criterion). With no live
      // H1, Low may be a subset of the earlier graph for this test. Defer
      // inserting such buckets and replay before any exact step or retry.
      size_t pending = 0;
      const bool lazy = top && Rs.size() > 65536 && !std::getenv("FPH_NOFILTER");
      for (size_t j = 0; j < NB; ++j) {
        const size_t lo = bk[j], hi = bk[j + 1];
        if (lo == hi) continue;
        if (!bk_sorted[j] && top) {
          const double q0 = prof ? now() : 0.0;
          ++n_btry;
          long long cnt = 0;
          bool ok = bucket_test(lo, hi, n_alive > 0, cnt);
          if (!ok && pending < lo) {
            bucket_add(pending, lo);
            pending = lo;
            cnt = 0;
            ok = bucket_test(lo, hi, n_alive > 0, cnt);
          }
          if (ok && (!lazy || n_alive > 0)) {
            bucket_add(pending, hi);
            pending = hi;
          }
          if (prof) tt_boring += now() - q0;
          if (ok) {
            ++n_bbuck;
            n_bcount += cnt;
            n_bedges += (long long)(hi - lo);
            F.n_death += (long long)(hi - lo);
            continue;
          }
        }
        const double q0 = prof ? now() : 0.0;
        if (pending < lo) bucket_add(pending, lo);
        pending = hi;
        if (!bk_sorted[j]) sort_bucket(j);
        const double q1 = prof ? now() : 0.0;
        process_range(lo, hi);
        if (prof) { tt_sort += q1 - q0; tt_exact += now() - q1; }
        n_bexact += (long long)(hi - lo);
      }
    } else if (pipe1) {
      run_pipe1();
    } else {
      process_range(0, Rs.size());
    }
    for (size_t b = 0; b < F.bs.size(); ++b)
      if (F.alive[b]) { odim.push_back(1); obirth.push_back(F.bs[b].val); odeath.push_back(INF); }
    if (fused) for (int i = 0; i < comps; ++i) { odim.push_back(0); obirth.push_back(0.0); odeath.push_back(INF); }
    if (prof) {
      fprintf(stderr, "fwd-d1 dim 1: births %zu (+%lld at once, %lld of them by an inactive first triangle, %lld by count) first %lld scans %lld certified %lld (2-step %lld) taken %lld tie-tri %lld deaths %lld expand %lld cleanings %lld | %.3fs\n",
              F.bs.size(), n_fast, n_alt, n_count, n_first, n_scan, n_cert, n_hop2, n_unc, n_gen, F.n_death, F.n_comp, n_clean, now() - t0);
      if (pipe1) fprintf(stderr, "fwd-d1 pipeline: Low's part on a second thread, lists of L(e) for %lld edges, the steps waited %.3fs\n", n_full1, t1_wait);
      if (bucketed)
        fprintf(stderr, "fwd-d1 buckets: %zu; unsorted-tested %lld, passed %lld (%lld edges, %lld by count) %.3fs | in order: %lld edges, sort %.3fs pass %.3fs\n",
                bk.size() - 1, n_btry, n_bbuck, n_bedges, n_bcount, tt_boring, n_bexact, tt_sort, tt_exact);
    }
  }

  void forward_top(int d, const ClearSet& clr, bool clr_complete) {
    if (pk) forward_top_t<true>(d, clr, clr_complete);
    else forward_top_t<false>(d, clr, clr_complete);
  }
  template <bool PK>
  void forward_top_t(int d, const ClearSet& clr, bool clr_complete) {
    double t0 = now();
    Lz F;
    F.use_map = false;
    F.track_zero = true;
    // ---- lists of active d-simplices by (d-1)-face: entries (extra vertex, birth id), lazily pruned
    // v33: one chain per face in a shared pool (ahead[face] = first entry, -1 none; removed entries are reused),
    // instead of a vector per face: 4 bytes per face slot instead of 24 plus an allocation per active face
    // (cube R^3, 10^6 points: 13.5 million slots, about 0.4 GB less)
    struct AE { int t, id, next; };
    vector<int> ahead;
    vector<AE> apool;
    int afree = -1;
    HashMap facemap;
    int nface = 0;  // (d >= 3) the face map's slots, given by the thread that enumerates (enum_group)
    // v54: when the d vertices of a face fit in 63 bits (d = 3 up to 2^21 vertices) the face map takes 64-bit keys
    // (16-byte slots instead of 32, a cheaper hash)
    const bool fm64 = d >= 3 && (size_t)d * (size_t)bits <= 63;
    EdgeMap facemap64;
    if (fm64) facemap64.init(1 << 15);
    auto face_get = [&](const int* f, bool create) -> int {  // f: d vertices, decreasing (only enum_group's thread)
      if (fm64) {
        uint64_t k = 0;
        for (int j = 0; j < d; ++j) k = (k << bits) | (uint64_t)(unsigned)f[j];
        int i = facemap64.get(k);
        if (i >= 0 || !create) return i;
        i = nface++;
        facemap64.put(k, i);
        return i;
      }
      const u128 k = pack(f, d);
      int i = facemap.get(k);
      if (i >= 0 || !create) return i;
      i = nface++;
      facemap.put(k, i);
      return i;
    };
    // v51 (d = 2, CSR rows): a face is an edge with an end of the edge e whose births are processed, so its slot is
    // read from e's scattered rows (sc_set) instead of a search in the packed row per face: und[i] = the undirected
    // edge of CSR entry i
    const bool use_sid = d == 2 && !dense;
    vector<int> und;
    if (d == 1) ahead.assign(n, -1);
    else if (use_sid) {
      und.resize(rc.size());
      vector<int> cur(n);
      for (int x = 0; x < n; ++x) cur[x] = (int)(std::upper_bound(rc.begin() + rp[x], rc.begin() + rp[x + 1], x) - rc.begin());
      int cnt = 0;
      for (int x = 0; x < n; ++x)
        for (int i = rp[x]; i < rp[x + 1] && rc[i] < x; ++i) { und[i] = cnt; und[cur[rc[i]]++] = cnt; ++cnt; }
      ahead.assign(cnt, -1);
    }
    else if (d == 2) { build_eid(); ahead.assign(ebase[n], -1); }
    else facemap.init(1 << 12);
    // v54: the chains of active d-simplices per face as contiguous runs (per face: offset, length, capacity in cpool)
    // where they are long (dense rows, d >= 3: random distances read 4-5 entries per face lookup, each a cache miss in
    // the linked pool); a dropped entry takes the run's last one (the candidates are sorted anyway, so the bars and the
    // decisions do not change).  The linked pool stays for the sparse inputs of dimension 2, where chains are short and
    // a face slot costs 4 bytes (cube R^3 10^6: 13.5 M slots).  The pool is packed again when it holds more than twice
    // the entries and 65536 (FPH_CCHAIN_MIN: tests).  FPH_CCHAIN=0|1: tests
    const char* pcc = std::getenv("FPH_CCHAIN");
    const bool cchain = pcc && (pcc[0] == '0' || pcc[0] == '1') ? pcc[0] == '1' : (dense || d >= 3);
    struct CF { int off, len, cap; };
    vector<CF> cf;
    vector<std::pair<int, int>> cpool;
    size_t ctot = 0;  // entries in the runs
    static const size_t cc_min = std::getenv("FPH_CCHAIN_MIN") ? (size_t)std::atol(std::getenv("FPH_CCHAIN_MIN")) : 65536;
    long long n_ccompact = 0;
    if (cchain && !ahead.empty()) { cf.assign(ahead.size(), CF{0, 0, 0}); vector<int>().swap(ahead); }
    auto ccompact = [&]() {  // the runs packed again, each with room for twice its length rounded up to a power of 2
      size_t tot = 0;
      for (const CF& c : cf) if (c.len) tot += (size_t)std::max(2, 1 << (32 - __builtin_clz((unsigned)c.len)));
      vector<std::pair<int, int>> np(tot);
      size_t o = 0;
      for (CF& c : cf) {
        if (!c.len) { c.off = c.cap = 0; continue; }
        std::copy(cpool.begin() + c.off, cpool.begin() + c.off + c.len, np.begin() + (long)o);
        c.off = (int)o;
        c.cap = std::max(2, 1 << (32 - __builtin_clz((unsigned)c.len)));
        o += (size_t)c.cap;
      }
      cpool.swap(np);
      ++n_ccompact;
    };
    // sigma's (d-1)-face li gets the active d-simplex id with extra vertex t
    auto chain_add = [&](int li, int t, int id) {
      if (!cchain) {
        if ((size_t)li >= ahead.size()) ahead.resize((size_t)li + 1, -1);  // (d >= 3: slots from the producer)
        int ix = afree;
        if (ix >= 0) afree = apool[(size_t)ix].next;
        else { ix = (int)apool.size(); apool.push_back(AE{}); }
        apool[(size_t)ix] = AE{t, id, ahead[li]};
        ahead[li] = ix;
        return;
      }
      if (cpool.size() > 2 * ctot + cc_min) ccompact();
      if ((size_t)li >= cf.size()) cf.resize((size_t)li + 1, CF{0, 0, 0});
      CF& c = cf[(size_t)li];
      if (c.len == c.cap) {
        const int ncap = c.cap ? 2 * c.cap : 2;
        const size_t noff = cpool.size();
        cpool.resize(noff + (size_t)ncap);
        if (c.len) std::copy(cpool.begin() + c.off, cpool.begin() + c.off + c.len, cpool.begin() + (long)noff);
        c.off = (int)noff;
        c.cap = ncap;
      }
      cpool[(size_t)c.off + (size_t)c.len++] = {t, id};
      ++ctot;
    };
    // the active d-simplices on face li: the ones whose annotation is zero for good are dropped, f(t, id) for the rest
    auto chain_walk = [&](int li, auto&& f) {
      if (!cchain) {
        if ((size_t)li >= ahead.size()) return;
        for (int* p = &ahead[li]; *p >= 0;) {
          AE& e = apool[(size_t)*p];
          if (F.is_zero(e.id)) {  // inactive for good: drop (v50: a bit per birth instead of len[])
            const int nx = e.next;
            e.next = afree;
            afree = *p;
            *p = nx;
            continue;
          }
          f(e.t, e.id);
          p = &e.next;
        }
        return;
      }
      if ((size_t)li >= cf.size()) return;
      CF& c = cf[(size_t)li];
      std::pair<int, int>* R = cpool.data() + c.off;
      for (int i = 0; i < c.len;) {
        if (F.is_zero(R[i].second)) { R[i] = R[--c.len]; --ctot; continue; }
        f(R[i].first, R[i].second);
        ++i;
      }
    };
    Sc cs;  // the steps' scattered rows (v51, v52)
    // v54, contiguous runs: the runs' headers of the births 8 ahead in the chunk and the runs of the births 4 ahead
    // (their face slots are in the chunk: always for d >= 3, for the groups with V for d = 2; -1 otherwise)
    auto pf_runs = [&](const vector<int>& slt, size_t nb, size_t gx) {
      const size_t k = (size_t)d + 1;
      if (gx + 8 < nb)
        for (size_t i = 0; i < k; ++i) {
          const int li = slt[(gx + 8) * k + i];
          if (li >= 0 && (size_t)li < cf.size()) __builtin_prefetch(&cf[(size_t)li]);
        }
      if (gx + 4 < nb)
        for (size_t i = 0; i < k; ++i) {
          const int li = slt[(gx + 4) * k + i];
          if (li >= 0 && (size_t)li < cf.size()) __builtin_prefetch(cpool.data() + cf[(size_t)li].off);
        }
    };
    auto face_slot = [&](const int* fs, bool create) -> int {  // fs: d vertices, decreasing
      if (d == 1) return fs[0];
      if (use_sid) return sc_slot(cs, fs[0], fs[1]);
      if (d == 2) return PK ? eid_p(fs[0], fs[1]) : eid(fs[0], fs[1]);
      return face_get(fs, create);  // (v54: d >= 3 reaches here only from enum_group's thread; the steps read ch.slt)
    };
    vector<word> tmp(GW), X(PK ? 0 : GW);
    const int pcap = PK ? pmax + 1 : 0;
    vector<int> pTq(pcap);
    vector<word> pTv(pcap);
    struct GB { Simp s; int e, x; };  // x: the chunk's entry of edge e (v52; in the padding)
    vector<std::pair<int, int>> cand;
    Loc Ls;
    long long n_birth_cand = 0, n_step1 = 0, n_step2 = 0, n_scan = 0, n_reg = 0, n_norec = 0, n_vt = 0;
    int fid[20];
    int vs[18], fs[18];
    // FPH_PIPE=0 never, 1 whenever there are two threads (tests); FPH_PIPE_BIRTHS: births per chunk (tests: tiny chunks)
    const char* pe = std::getenv("FPH_PIPE");
    const int pipe_cfg = pe && (pe[0] == '0' || pe[0] == '1') ? pe[0] - '0' : -1;
    const bool pipe = T >= 2 && !E.empty() && (pipe_cfg == 1 || (pipe_cfg < 0 && E.size() >= 4096));
    const char* pb = std::getenv("FPH_PIPE_BIRTHS");
    const size_t pipe_births = pb ? (size_t)std::max(1, std::atoi(pb)) : 2048;
    // the producer finds a group's V and slots when it is far enough ahead of the steps (vpol -1: adaptive, the
    // default with the pipeline), always (1) or never (0, the default without it): the steps take the groups with V
    // through consume_group_v and the others through consume_group, which decide alike (FPH_VMODE=0|1: tests)
    const char* pvm = std::getenv("FPH_VMODE");
    const int vpol = pvm && (pvm[0] == '0' || pvm[0] == '1') ? pvm[0] - '0' : (pipe ? -1 : 0);
    const bool vmode = vpol != 0;
    std::atomic<long long> consumed{0};  // births the steps have taken (published every 256)
    const long long ahead_min = 3072;
    // valid_rest: t (above tmax, in L'(e) and the rows of T) completes sigma (L) to a cofacet of value v whose
    // youngest face is sigma; ev_ the edge's ends.  v52: each pair (vs[j], t) is looked up once (latest_facet looked
    // some up several times), the pairs with an end of the edge in the scattered rows S
    auto vrest = [&](const Sc& S, const Loc& L, const int* ev_, int tmax, double v, int t) -> bool {
      if (t <= tmax) return false;
      const int k = L.k;
      double wq[18];
      for (int j = 0; j < k; ++j) {
        const int x = L.vs[j];
        if (x == ev_[0] || x == ev_[1]) continue;
        wq[j] = sc_wt(S, x, t);
        if (wq[j] > v) return false;
      }
      int ni = 0;  // latest_facet(L, t): the vertices above t
      while (ni < k && L.vs[ni] > t) ++ni;
      if (ni == 0) return true;
      for (int i = 0; i < ni; ++i) if (zero_facet(L, i)) return false;
      for (int j = ni == 1 ? 1 : 0; j < k; ++j) {
        const int x = L.vs[j];
        const double w = (x == ev_[0] || x == ev_[1]) ? sc_wt(S, x, t) : wq[j];
        if (w >= L.val) return false;
      }
      return true;
    };
    // ---- v52: the births of each value group (and L'(e) of its edges) are enumerated by a producer into chunks, ahead
    // of the steps that read and change the annotations; with two or more threads the producer runs on a second
    // thread.  The enumeration reads only the rows, the weights, the clearing set and its own Low (edges are added
    // in E's order), never the annotations, so the births and L'(e) are the same whichever thread makes them, and
    // the steps take them in the same order: the bars are the same.
    struct Grp { size_t gi, gj; double v; int grp; bool store_l, hv; size_t g0, g1, x0; };  // births gb[g0, g1), their edges x0..; hv: V found
    struct Chunk {
      vector<Grp> grps;
      vector<GB> gb;
      vector<size_t> lle_off;  // per edge with births (lle_e): L'(e) at Lle[lle_off] (packed rows: lists, words lleq)
      vector<int> lle_lo, lle_hi, lle_e;
      vector<word> Lle;
      vector<int> lleq;
      vector<int> vt, vbeg, slt;  // (vmode) per birth: V at vt[vbeg[i], vbeg[i + 1]); d = 2: its faces' slots at slt[3 i]
      size_t lle_used = 0;
      long long n_cand = 0;
      bool last = false;
    };
    struct PS {  // the producer's own state
      vector<word> Ls_, lv, tmp, Low, pLv, pbv, pTv, Lt, X;
      vector<int> pLq, pbq, pTq;
      Loc L;
      Sc sc;
    };
    PS ps;
    ps.Ls_.assign(PK ? 0 : (size_t)GW, 0);
    ps.lv.assign(PK ? 0 : (size_t)(d + 2) * GW, 0);
    ps.tmp.assign(GW, 0);
    init_rows(ps.Low, 1, ~word(0));  // v30: windowed as A (Low(x) is a subset of x's neighbours)
    ps.pLq.assign(pcap, 0);
    ps.pLv.assign(pcap, 0);
    ps.pbq.assign((size_t)(d + 2) * pcap, 0);  // v33, packed rows: L(e) and the levels of enum_latest_p as lists
    ps.pbv.assign((size_t)(d + 2) * pcap, 0);
    if (vmode) {
      ps.pTq.assign(pcap, 0);
      ps.pTv.assign(pcap, 0);
      ps.Lt.assign(PK ? 0 : (size_t)GW, 0);
      ps.X.assign(PK ? 0 : (size_t)GW, 0);
    }
    auto chunk_reset = [&](Chunk& ch) {
      ch.grps.clear();
      ch.gb.clear();
      ch.lle_off.clear();
      ch.lle_lo.clear();
      ch.lle_hi.clear();
      ch.lle_e.clear();
      ch.vt.clear();
      ch.vbeg.clear();
      ch.slt.clear();
      ch.lle_used = PK ? 0 : (size_t)GW;  // (leading pad: Lle[lle_off - lo] stays inside the array)
      ch.n_cand = 0;
      ch.last = false;
    };
    // the value group starting at gi: its births (sorted, latest first) appended to ch, with the L'(e) of the edges
    // that have births (v52: only these; the steps read no other); returns the group's end.  A group without births
    // leaves ch as it was, but for n_cand
    auto enum_group = [&](PS& S, Chunk& ch, size_t gi, int grp, bool want_v) -> size_t {
      size_t gj = gi;
      const double v = E[gi].val;
      while (gj < E.size() && E[gj].val == v) ++gj;
      const size_t ge = gj - gi;
      vector<GB>& gb = ch.gb;
      vector<word>& Low = S.Low;
      const size_t g0 = gb.size(), x0 = ch.lle_off.size();
      const bool implicit = d == 2 && clr_complete && ge == 1 && implicit_first_triangle();
      // L(e) is traversed in decreasing vertex order. Skip t1 locally, leaving the full link
      // intact for the cofacet tests. The other H1 deaths are still in the clearing set.
      auto triangle_births = [&](int a, int b, const int* qs, const word* L, int lo, int hi) {
        bool first = true;
        for (int i = hi - 1; i >= lo; --i) {
          word w = L[i];
          if (!w) continue;
          if (first) {
            w ^= word(1) << (63 - __builtin_clzll(w));
            first = false;
            ++ch.n_cand;
          }
          while (w) {
            const int bt = 63 - __builtin_clzll(w);
            w ^= word(1) << bt;
            const int t = (PK ? qs[i] : i) * 64 + bt;
            ++ch.n_cand;
            const u128 key = ins_field(E[gi].key, t > a ? 0 : t > b ? 1 : 2, t);
            if (!clr.hm.has(key)) gb.push_back({{v, key}, (int)gi, 0});
          }
        }
      };
      // the edges with births in order, at x0..: their windows [lo, hi) (dense rows) and the words for their L'(e);
      // their births point to them (x)
      size_t lle_words = 0;
      auto mark = [&](size_t k, size_t b0, int lo, int hi, size_t words) {
        const int x = (int)ch.lle_off.size();
        for (size_t i = b0; i < gb.size(); ++i) gb[i].x = x;
        ch.lle_off.push_back(ch.lle_used + lle_words);
        ch.lle_lo.push_back(lo);
        ch.lle_hi.push_back(hi);
        ch.lle_e.push_back((int)k);
        lle_words += words;
      };
      int lm1 = 0;  // (a group of one edge, packed rows: L'(e) = L(e), still in S.pLq / S.pLv after the loop)
      for (size_t k = gi; k < gj; ++k) {  // L(e) = Low(a) & Low(b) before e is added: earlier in F
        int ev[2];
        unpack(E[k].key, 2, ev);
        const int a = ev[0], b = ev[1];
        const size_t b0 = gb.size();
        if constexpr (PK) {
          int lm = 0;
          int* pLq = S.pLq.data();
          word* pLv = S.pLv.data();
          pboth<true>(a, b, 0, GW, [&](int q, long long sa, long long sb) -> bool {
            const word w = Low[(size_t)sa] & Low[(size_t)sb];
            if (w) { pLq[lm] = q; pLv[lm] = w; ++lm; }
            return false;
          });
          Low[(size_t)spos(a, b >> 6)] |= word(1) << (b & 63);
          Low[(size_t)spos(b, a >> 6)] |= word(1) << (a & 63);
          if (d == 1) {
            ++ch.n_cand;
            if (!clr.has(E[k].key, grp)) gb.push_back({{v, E[k].key}, (int)k, 0});
          } else if (implicit) {
            triangle_births(a, b, pLq, pLv, 0, lm);
          } else if (lm) {
            enum_latest_p(a, b, v, E[k].key, d - 1, pLq, pLv, lm, S.pbq.data(), S.pbv.data(), pcap, [&](const int* ws) {
              ++ch.n_cand;
              u128 key = pack(ws, d + 1);
              if (clr.has(key, grp)) return;
              if (!clr_complete) {
                Loc& L = S.L;
                L.k = d + 1; L.val = v;
                for (int i = 0; i < d + 1; ++i) L.vs[i] = ws[i];
                fill_pairs(L); max_pairs(L);
                if (apparent_facet_index(L, S.tmp.data()) >= 0) return;
              }
              gb.push_back({{v, key}, (int)k, 0});
            });
          }
          if (gb.size() != b0) {
            lm1 = lm;
            mark(k, b0, 0, 0, ge == 1 ? (size_t)lm : (size_t)std::min(plen(a), plen(b)));
          }
          continue;
        }
        int lo = 0, hi = GW;
        meet(a, lo, hi);
        meet(b, lo, hi);
        hi = std::max(lo, hi);
        word* Ls_ = S.Ls_.data();
        const word* la = &Low[(size_t)wb[a]];
        const word* lb = &Low[(size_t)wb[b]];
        bool any = false;
        for (int q = lo; q < hi; ++q) { Ls_[q] = la[q] & lb[q]; any |= Ls_[q] != 0; }
        Low[(size_t)(wb[a] + (b >> 6))] |= word(1) << (b & 63);
        Low[(size_t)(wb[b] + (a >> 6))] |= word(1) << (a & 63);
        if (d == 1) {
          ++ch.n_cand;
          if (!clr.has(E[k].key, grp)) gb.push_back({{v, E[k].key}, (int)k, 0});
        } else if (implicit && any) {
          triangle_births(a, b, nullptr, Ls_, lo, hi);
        } else if (any) {
          enum_latest(a, b, v, E[k].key, d - 1, Ls_, lo, hi, S.lv, [&](const int* ws) {
            ++ch.n_cand;
            u128 key = pack(ws, d + 1);
            if (clr.has(key, grp)) return;
            if (!clr_complete) {
              Loc& L = S.L;
              L.k = d + 1; L.val = v;
              for (int i = 0; i < d + 1; ++i) L.vs[i] = ws[i];
              fill_pairs(L); max_pairs(L);
              if (apparent_facet_index(L, S.tmp.data()) >= 0) return;
            }
            gb.push_back({{v, key}, (int)k, 0});
          });
        }
        if (gb.size() != b0) mark(k, b0, lo, hi, (size_t)(hi - lo));
      }
      if (gb.size() == g0) return gj;  // v52: no births, nothing for the steps
      const size_t x1 = ch.lle_off.size();
      // v30: L'(e) stored for the whole group when the windows of its edges with births add up to at most 2^22 words
      // (v33, packed rows: when the shorter rows of these edges do)
      const bool store_l = lle_words <= ((size_t)1 << 22);
      Grp G{gi, gj, v, grp, store_l, want_v, g0, 0, x0};
      if (store_l) {
        const size_t need = ch.lle_used + lle_words + 1;
        if (ch.Lle.size() < need) ch.Lle.resize(std::max(need, ch.Lle.size() + ch.Lle.size() / 2));
        if (PK && ch.lleq.size() < need) ch.lleq.resize(std::max(need, ch.lleq.size() + ch.lleq.size() / 2));
        ch.lle_used += lle_words;
        if constexpr (PK) {  // v33: L'(e) as lists
          for (size_t x = x0; x < x1; ++x) {
            int* Lq = &ch.lleq[ch.lle_off[x]];
            word* Lv = &ch.Lle[ch.lle_off[x]];
            if (ge == 1) {  // (v51: a group of one edge: L'(e) = L(e), no second pass over the rows)
              std::memcpy(Lq, S.pLq.data(), sizeof(int) * (size_t)lm1);
              std::memcpy(Lv, S.pLv.data(), sizeof(word) * (size_t)lm1);
              ch.lle_hi[x] = lm1;
              continue;
            }
            int ev[2];
            unpack(E[ch.lle_e[x]].key, 2, ev);
            int c = 0;
            pboth<true>(ev[0], ev[1], 0, GW, [&](int q, long long sa, long long sb) -> bool {
              const word w = Low[(size_t)sa] & Low[(size_t)sb];
              if (w) { Lq[c] = q; Lv[c] = w; ++c; }
              return false;
            });
            ch.lle_hi[x] = c;
          }
        } else {  // L'(e) = Low(a) & Low(b) after the whole group: values <= v
          for (size_t x = x0; x < x1; ++x) {
            int ev[2];
            unpack(E[ch.lle_e[x]].key, 2, ev);
            const int lo = ch.lle_lo[x], hi = ch.lle_hi[x];
            word* Lc = &ch.Lle[ch.lle_off[x]] - lo;  // word q at Lc[q], q in [lo, hi)
            const word* la = &Low[(size_t)wb[ev[0]]];
            const word* lb = &Low[(size_t)wb[ev[1]]];
            for (int q = lo; q < hi; ++q) Lc[q] = la[q] & lb[q];
          }
        }
      }
      const size_t* lle_off = ch.lle_off.data();
      const int* lle_lo = ch.lle_lo.data();
      const int* lle_hi = ch.lle_hi.data();
      (void)lle_lo;
      if (gb.size() - G.g0 > 1)
        std::sort(gb.begin() + (long)G.g0, gb.end(), [](const GB& x, const GB& y) { return x.s.key > y.s.key; });
      G.g1 = gb.size();
      if (d >= 3)  // v54: every birth's face slots, here (the face map belongs to the thread that enumerates)
        for (size_t gx = G.g0; gx < G.g1; ++gx) {
          int pv[18], f3[18];
          unpack(gb[gx].s.key, d + 1, pv);
          for (int i = 0; i < d + 1; ++i) {
            int m = 0;
            for (int j = 0; j < d + 1; ++j) if (j != i) f3[m++] = pv[j];
            ch.slt.push_back(face_get(f3, true));
          }
        }
      if (vmode && !want_v)  // (the per-birth entries stay aligned with gb)
        for (size_t gx = G.g0; gx < G.g1; ++gx) {
          ch.vbeg.push_back((int)ch.vt.size());
          if (d == 2) for (int i = 0; i < 3; ++i) ch.slt.push_back(-1);
        }
      if (want_v) {  // v52: each birth's valid cofacet vertices V (increasing) and, in dimension 2, its faces' slots
        int cur_e = -1, pev[2] = {-1, -1}, pvs[18], Tp[18];
        const word* Lb = nullptr;
        const int* Lbq = nullptr;
        int lbl = 0, lbh = 0;
        Loc& L = S.L;
        for (size_t gx = G.g0; gx < G.g1; ++gx) {
          const GB& g = gb[gx];
          unpack(g.s.key, d + 1, pvs);
          if (g.e != cur_e) {
            cur_e = g.e;
            unpack(E[g.e].key, 2, pev);
            sc_set(S.sc, pev[0], pev[1], use_sid ? und.data() : nullptr);
            const size_t i = (size_t)g.x;
            if (store_l) {
              if constexpr (PK) {
                Lbq = &ch.lleq[lle_off[i]];
                Lb = &ch.Lle[lle_off[i]];
                lbh = lle_hi[i];
              } else {
                lbl = lle_lo[i];
                lbh = lle_hi[i];
                Lb = &ch.Lle[lle_off[i]] - lbl;
              }
            } else if constexpr (PK) {  // L'(e) of this edge alone (values <= v)
              const int a = pev[0], b = pev[1];
              int c = 0;
              int* Lq = S.pTq.data();
              word* Lv = S.pTv.data();
              pand<true>(A.data(), 1, pev, 2, 0, GW, [&](int q, word w) -> bool {
                word kc = 0;
                while (w) {
                  const int bt = __builtin_ctzll(w);
                  w &= w - 1;
                  const int y = q * 64 + bt;
                  if (sc_wt(S.sc, a, y) <= v && sc_wt(S.sc, b, y) <= v) kc |= word(1) << bt;
                }
                if (kc) { Lq[c] = q; Lv[c] = kc; ++c; }
                return false;
              });
              Lbq = Lq;
              Lb = Lv;
              lbh = c;
            } else {
              const int a = pev[0], b = pev[1];
              int lo = 0, hi = GW;
              meet(a, lo, hi);
              meet(b, lo, hi);
              hi = std::max(lo, hi);
              const word* ra = row(a);
              const word* rb = row(b);
              word* Lc = S.Lt.data();
              for (int q = lo; q < hi; ++q) {
                word w = ra[q] & rb[q], kc = 0;
                while (w) {
                  const int bt = __builtin_ctzll(w);
                  w &= w - 1;
                  const int y = q * 64 + bt;
                  if (sc_wt(S.sc, a, y) <= v && sc_wt(S.sc, b, y) <= v) kc |= word(1) << bt;
                }
                Lc[q] = kc;
              }
              lbl = lo;
              lbh = hi;
              Lb = Lc;
            }
          }
          int nt = 0, tmax = -1;  // T: the vertices of sigma other than the edge's ends
          for (int i = 0; i < d + 1; ++i) if (pvs[i] != pev[0] && pvs[i] != pev[1]) { Tp[nt++] = pvs[i]; tmax = std::max(tmax, pvs[i]); }
          L.k = d + 1;
          L.val = v;
          for (int i = 0; i < d + 1; ++i) L.vs[i] = pvs[i];
          for (int i = 0; i < d + 1; ++i)
            for (int j = i + 1; j < d + 1; ++j) L.P[i][j] = L.P[j][i] = sc_wt(S.sc, pvs[i], pvs[j]);
          max_pairs(L);
          ch.vbeg.push_back((int)ch.vt.size());
          const int q0 = (tmax + 1) >> 6;  // V: t above tmax in L'(e) and the rows of T, with valid_rest(t)
          if constexpr (PK) {
            PCur tcs[18];
            for (int i = 0; i < nt; ++i) tcs[i] = pcur(Tp[i]);
            for (int i = 0; i < lbh; ++i) {
              const int q = Lbq[i];
              if (q < q0) continue;
              word w = Lb[i];
              if (tmax >= 0 && (tmax >> 6) == q0 && q == q0) w &= ~((word(2) << (tmax & 63)) - 1);
              for (int j = 0; j < nt && w; ++j) {
                const long long p = tcs[j].at(q);
                w = p < 0 ? 0 : (w & A[(size_t)p]);
              }
              while (w) {
                const int t = q * 64 + __builtin_ctzll(w);
                w &= w - 1;
                if (vrest(S.sc, L, pev, tmax, v, t)) ch.vt.push_back(t);
              }
            }
          } else {
            int xl = std::max(q0, lbl), xh = lbh;
            for (int i = 0; i < nt; ++i) meet(Tp[i], xl, xh);
            word* Xp = S.X.data();
            for (int q = xl; q < xh; ++q) Xp[q] = Lb[q];
            if (tmax >= 0 && (tmax >> 6) == q0 && xl == q0 && xl < xh) Xp[q0] &= ~((word(2) << (tmax & 63)) - 1);
            for (int i = 0; i < nt; ++i) { const word* rx = row(Tp[i]); for (int q = xl; q < xh; ++q) Xp[q] &= rx[q]; }
            for (int q = xl; q < xh; ++q) {
              word w = Xp[q];
              while (w) {
                const int t = q * 64 + __builtin_ctzll(w);
                w &= w - 1;
                if (vrest(S.sc, L, pev, tmax, v, t)) ch.vt.push_back(t);
              }
            }
          }
          if (d == 2) {  // face i omits pvs[i]; each face holds an end of the edge
            for (int i = 0; i < 3; ++i) {
              int f2[2], m = 0;
              for (int j = 0; j < 3; ++j) if (j != i) f2[m++] = pvs[j];
              ch.slt.push_back(use_sid ? sc_slot(S.sc, f2[0], f2[1]) : (PK ? eid_p(f2[0], f2[1]) : eid(f2[0], f2[1])));
            }
          }
        }
      }
      ch.grps.push_back(G);
      return gj;
    };
    // the steps for the births of one group, in order
    auto consume_group = [&](const Chunk& ch, const Grp& G) {
      const double v = G.v;
      const bool store_l = G.store_l;
      const size_t* lle_off = ch.lle_off.data();  // (v52: per edge with births; a birth's entry is g.x)
      const int* lle_lo = ch.lle_lo.data();
      const int* lle_hi = ch.lle_hi.data();
      const word* Lle = ch.Lle.data();
      const int* lleq = ch.lleq.data();
      (void)lle_lo;
      (void)lleq;
        // per edge of the group: L(e) (earlier in F, for the births) and L'(e) (values <= v, superset), over the
        // words [lo, hi) of the windows of both ends (v30)
        auto edge_sets = [&](size_t k, word* Lst, word* Lc, int& lo, int& hi) -> bool {
          int ev[2];
          unpack(E[k].key, 2, ev);
          const int a = ev[0], b = ev[1];
          const u128 ek = E[k].key;
          const word* ra = row(a);
          const word* rb = row(b);
          bool any = false;
          lo = 0;
          hi = GW;
          meet(a, lo, hi);
          meet(b, lo, hi);
          hi = std::max(lo, hi);
          for (int q = lo; q < hi; ++q) {
            word w = ra[q] & rb[q], ks = 0, kc = 0;
            while (w) {
              int bt = __builtin_ctzll(w);
              w &= w - 1;
              int y = q * 64 + bt;
              const double wa = wt(a, y), wb = wt(b, y);
              if (wa <= v && wb <= v) {
                kc |= word(1) << bt;
                if (prec_edge(a, y, v, ek) && prec_edge(b, y, v, ek)) ks |= word(1) << bt;
              }
            }
            if (Lst) Lst[q] = ks;
            Lc[q] = kc;
            any |= ks != 0;
          }
          return any;
        };
        // v33, packed rows: L'(e) as a list (values <= v), into Lq / Lv; returns its length
        auto edge_sets_p = [&](size_t k, int* Lq, word* Lv) -> int {
          int ev[2];
          unpack(E[k].key, 2, ev);
          const int a = ev[0], b = ev[1];
          int c = 0;
          pand<true>(A.data(), 1, ev, 2, 0, GW, [&](int q, word w) -> bool {
            word kc = 0;
            while (w) {
              const int bt = __builtin_ctzll(w);
              w &= w - 1;
              const int y = q * 64 + bt;
              if (wt(a, y) <= v && wt(b, y) <= v) kc |= word(1) << bt;
            }
            if (kc) { Lq[c] = q; Lv[c] = kc; ++c; }
            return false;
          });
          return c;
        };
        int cur_e = -1;
        const word* Lb = nullptr;
        int lbl = 0, lbh = 0;  // v30: Lb is zero outside words [lbl, lbh)
        const int* Lbq = nullptr;  // v33, packed rows: Lb a list of lbh entries, words Lbq
        for (size_t gx = G.g0; gx < G.g1; ++gx) {
          const GB& g = ch.gb[gx];
          if (cchain && d >= 3) pf_runs(ch.slt, ch.gb.size(), gx);
          unpack(g.s.key, d + 1, vs);
          if (g.e != cur_e) {  // (v51)
            int se[2];
            unpack(E[g.e].key, 2, se);
            sc_set(cs, se[0], se[1], use_sid ? und.data() : nullptr);
          }
          Ls.k = d + 1; Ls.val = v;
          for (int i = 0; i < d + 1; ++i) Ls.vs[i] = vs[i];
          for (int i = 0; i < d + 1; ++i)
            for (int j = i + 1; j < d + 1; ++j) Ls.P[i][j] = Ls.P[j][i] = sc_wt(cs, vs[i], vs[j]);
          max_pairs(Ls);
          if (g.e != cur_e && PK) {
            cur_e = g.e;
            if (store_l) {
              const size_t i = (size_t)g.x;
              Lbq = &lleq[lle_off[i]];
              Lb = &Lle[lle_off[i]];
              lbh = lle_hi[i];
            } else {
              lbh = edge_sets_p((size_t)g.e, pTq.data(), pTv.data());
              Lbq = pTq.data();
              Lb = pTv.data();
            }
          } else if (g.e != cur_e) {
            cur_e = g.e;
            if (store_l) {
              const size_t i = (size_t)g.x;
              lbl = lle_lo[i];
              lbh = lle_hi[i];
              Lb = &Lle[lle_off[i]] - lbl;
            } else {
              edge_sets((size_t)g.e, nullptr, tmp.data(), lbl, lbh);
              Lb = tmp.data();
            }
          }
          int ev[2];
          unpack(E[g.e].key, 2, ev);
          int Tp[18], nt = 0, tmax = -1;  // vertices of sigma other than the edge's ends
          for (int i = 0; i < d + 1; ++i) if (vs[i] != ev[0] && vs[i] != ev[1]) { Tp[nt++] = vs[i]; tmax = std::max(tmax, vs[i]); }
          // t completes sigma to a cofacet of value v with youngest face sigma (t in L'(e) assumed)
          auto valid_rest = [&](int t) -> bool { return vrest(cs, Ls, ev, tmax, v, t); };
          // step 1
          cand.clear();
          const int* sl3 = d >= 3 ? &ch.slt[gx * (size_t)(d + 1)] : nullptr;  // (v54: the producer's face slots)
          for (int i = 0; i < d + 1; ++i) {
            int li;
            if (sl3) li = sl3[i];
            else {
              int m = 0;
              for (int j = 0; j < d + 1; ++j) if (j != i) fs[m++] = vs[j];
              li = face_slot(fs, false);
            }
            if (li < 0) continue;
            chain_walk(li, [&](int t, int id) { cand.push_back({t, id}); });
          }
          if (cand.size() > 1) std::sort(cand.begin(), cand.end());
          size_t ci = 0;
          int lbc = 0;  // (packed rows: cursor in the list Lb and in the rows of T; cand is sorted)
          PCur tcs[18];
          // step 2's scan: the first t above tmax in L'(e) and the rows of T, not handled in step 1, with valid_rest(t)
          auto find2 = [&]() -> int {
            int found = -1;
            if constexpr (PK) {  // v33: X = L'(e) & rows of T above tmax, word by word over the list Lb
            const int q0 = (tmax + 1) >> 6;
            size_t cp = 0;  // cand is sorted by vertex
            bool done = false;
            for (int i = 0; i < nt; ++i) tcs[i] = pcur(Tp[i]);
            for (int i = 0; i < lbh && !done; ++i) {
              const int q = Lbq[i];
              if (q < q0) continue;
              word w = Lb[i];
              if (tmax >= 0 && (tmax >> 6) == q0 && q == q0) w &= ~((word(2) << (tmax & 63)) - 1);
              for (int j = 0; j < nt && w; ++j) {
                const long long p = tcs[j].at(q);
                w = p < 0 ? 0 : (w & A[(size_t)p]);
              }
              while (w) {
                int bt = __builtin_ctzll(w);
                w &= w - 1;
                int t = q * 64 + bt;
                ++n_scan;
                while (cp < cand.size() && cand[cp].first < t) ++cp;
                if (cp < cand.size() && cand[cp].first == t) continue;  // handled in step 1
                if (!valid_rest(t)) continue;
                found = t;
                done = true;
                break;
              }
            }
            } else {
            const int q0 = (tmax + 1) >> 6;
            int xl = std::max(q0, lbl), xh = lbh;  // v30: X = L'(e) & rows of T, above tmax, in [xl, xh)
            for (int i = 0; i < nt; ++i) meet(Tp[i], xl, xh);
            for (int q = xl; q < xh; ++q) X[q] = Lb[q];
            if (tmax >= 0 && (tmax >> 6) == q0 && xl == q0 && xl < xh) X[q0] &= ~((word(2) << (tmax & 63)) - 1);
            for (int i = 0; i < nt; ++i) { const word* rx = row(Tp[i]); for (int q = xl; q < xh; ++q) X[q] &= rx[q]; }
            size_t cp = 0;  // cand is sorted by vertex
            bool done = false;
            for (int q = xl; q < xh && !done; ++q) {
              word w = X[q];
              while (w) {
                int bt = __builtin_ctzll(w);
                w &= w - 1;
                int t = q * 64 + bt;
                ++n_scan;
                while (cp < cand.size() && cand[cp].first < t) ++cp;
                if (cp < cand.size() && cand[cp].first == t) continue;  // handled in step 1
                if (!valid_rest(t)) continue;
                found = t;
                done = true;
                break;
              }
            }
          }
            return found;
          };
          // v51: sigma's record is made only when it is needed: at the first cofacet of step 1, or when step 2 finds
          // none.  With no cofacet in step 1 and one in step 2, sigma would be born and die at once with an empty rule
          // and never be read again: no record at all (most of the births of a Gaussian cloud in R^10)
          bool probed = false;
          int id = -1;
          if constexpr (PK) for (int i = 0; i < nt; ++i) tcs[i] = pcur(Tp[i]);
          while (ci < cand.size()) {
            size_t cj = ci;
            const int t = cand[ci].first;
            while (cj < cand.size() && cand[cj].first == t) ++cj;
            const int tw = t >> 6;
            bool ok;
            if constexpr (PK) {
              while (lbc < lbh && Lbq[lbc] < tw) ++lbc;
              ok = lbc < lbh && Lbq[lbc] == tw && ((Lb[lbc] >> (t & 63)) & 1) != 0;
              for (int i = 0; i < nt && ok; ++i) {
                const long long p = tcs[i].at(tw);
                ok = p >= 0 && ((A[(size_t)p] >> (t & 63)) & 1) != 0;
              }
            } else {
              ok = tw >= lbl && tw < lbh && ((Lb[tw] >> (t & 63)) & 1) != 0;
              for (int i = 0; i < nt && ok; ++i) ok = inwin(Tp[i], tw) && ((row(Tp[i])[tw] >> (t & 63)) & 1) != 0;
            }
            if (ok && valid_rest(t)) {
              if (id < 0) id = F.add_birth(g.s);
              int nf = 0;
              fid[nf++] = id;
              for (size_t q = ci; q < cj; ++q) if (F.len[cand[q].second] > 0) fid[nf++] = cand[q].second;
              ++n_step1;
              ++F.n_tau;
              int y = F.process(fid, nf);
              if (y >= 0) {
                ++F.n_death;
                if (v > F.bs[y].val) { odim.push_back(d); obirth.push_back(F.bs[y].val); odeath.push_back(v); }
              }
            }
            ci = cj;
          }
          // step 2
          if (id < 0) {
            if (find2() >= 0) { ++n_step2; ++F.n_tau; ++F.n_death; ++n_norec; continue; }
            probed = true;
            id = F.add_birth(g.s);
          }
          F.expand(id);
          if (!probed && F.len[id] > 0) {
            const int t2 = find2();
            if (t2 >= 0) {
              fid[0] = id;
              ++n_step2;
              ++F.n_tau;
              int y = F.process(fid, 1);
              if (y >= 0) {
                ++F.n_death;
                if (v > F.bs[y].val) { odim.push_back(d); obirth.push_back(F.bs[y].val); odeath.push_back(v); }
              }
              F.zero_out(id);  // sigma's reduced boundary is now 0
            }
          }
          // register sigma by its (d-1)-faces while it is active
          if (F.len[id] > 0) {
            ++n_reg;
            for (int i = 0; i < d + 1; ++i) {
              int li;
              if (sl3) li = sl3[i];
              else {
                int m = 0;
                for (int j = 0; j < d + 1; ++j) if (j != i) fs[m++] = vs[j];
                li = face_slot(fs, true);
              }
              chain_add(li, vs[i], id);
            }
          }
        }
    };
    // v52: the steps for the births of one group with V and the slots from the producer: no geometry left here
    auto consume_group_v = [&](const Chunk& ch, const Grp& G) {
      const double v = G.v;
      for (size_t gx = G.g0; gx < G.g1; ++gx) {
        const GB& g = ch.gb[gx];
        if (cchain && d >= 2) pf_runs(ch.slt, ch.gb.size(), gx);
        unpack(g.s.key, d + 1, vs);
        const int vb = ch.vbeg[gx];
        const int* V = ch.vt.data() + vb;
        const int nv = (gx + 1 < ch.vbeg.size() ? ch.vbeg[gx + 1] : (int)ch.vt.size()) - vb;
        n_vt += nv;
        const int* sl = d >= 2 ? &ch.slt[gx * (size_t)(d + 1)] : nullptr;
        auto slot_of = [&](int i, bool create) -> int {  // the face omitting vs[i]
          if (sl) return sl[i];
          int m = 0;
          for (int j = 0; j < d + 1; ++j) if (j != i) fs[m++] = vs[j];
          return face_slot(fs, create);
        };
        // step 1
        cand.clear();
        for (int i = 0; i < d + 1; ++i) {
          const int li = slot_of(i, false);
          if (li < 0) continue;
          chain_walk(li, [&](int t, int id) { cand.push_back({t, id}); });
        }
        if (cand.size() > 1) std::sort(cand.begin(), cand.end());
        int id = -1;  // (v51: sigma's record only when it is needed)
        size_t ci = 0;
        int vi = 0;
        while (ci < cand.size()) {
          size_t cj = ci;
          const int t = cand[ci].first;
          while (cj < cand.size() && cand[cj].first == t) ++cj;
          while (vi < nv && V[vi] < t) ++vi;
          if (vi < nv && V[vi] == t) {
            if (id < 0) id = F.add_birth(g.s);
            int nf = 0;
            fid[nf++] = id;
            for (size_t q = ci; q < cj; ++q) if (F.len[cand[q].second] > 0) fid[nf++] = cand[q].second;
            ++n_step1;
            ++F.n_tau;
            int y = F.process(fid, nf);
            if (y >= 0) {
              ++F.n_death;
              if (v > F.bs[y].val) { odim.push_back(d); obirth.push_back(F.bs[y].val); odeath.push_back(v); }
            }
          }
          ci = cj;
        }
        auto first2 = [&]() -> int {  // step 2: the first t of V not among the candidates of step 1
          size_t cp = 0;
          for (int k = 0; k < nv; ++k) {
            const int t = V[k];
            while (cp < cand.size() && cand[cp].first < t) ++cp;
            if (cp < cand.size() && cand[cp].first == t) continue;
            return t;
          }
          return -1;
        };
        bool probed = false;
        if (id < 0) {
          if (first2() >= 0) { ++n_step2; ++F.n_tau; ++F.n_death; ++n_norec; continue; }
          probed = true;
          id = F.add_birth(g.s);
        }
        F.expand(id);
        if (!probed && F.len[id] > 0) {
          const int t2 = first2();
          if (t2 >= 0) {
            fid[0] = id;
            ++n_step2;
            ++F.n_tau;
            int y = F.process(fid, 1);
            if (y >= 0) {
              ++F.n_death;
              if (v > F.bs[y].val) { odim.push_back(d); obirth.push_back(F.bs[y].val); odeath.push_back(v); }
            }
            F.zero_out(id);  // sigma's reduced boundary is now 0
          }
        }
        if (F.len[id] > 0) {  // register sigma by its (d-1)-faces while it is active
          ++n_reg;
          for (int i = 0; i < d + 1; ++i) chain_add(slot_of(i, true), vs[i], id);
        }
      }
    };
    double t_wait = 0;
    long long n_cons = 0, n_pub = 0, n_vgrp = 0;
    // groups in this thread, one at a time; with the pipeline only until the births are frequent (2048 of them and one
    // per 16 edges at least): with fewer the steps have little to do, and the enumeration ran slower on the second
    // thread than here (torus 10^5: 762 births for 297k edges)
    size_t gi0 = 0;
    int grp0 = -1;
    {
      Chunk ch;
      chunk_reset(ch);
      long long nb = 0;
      while (gi0 < E.size()) {
        if (pipe && pipe_cfg != 1 && nb >= 2048 && (long long)gi0 <= 16 * nb) break;
        if (pipe && pipe_cfg == 1) break;  // (tests: the pipeline from the first group)
        gi0 = enum_group(ps, ch, gi0, ++grp0, vpol == 1);
        if (ch.grps.empty()) continue;  // (no births)
        nb += (long long)ch.gb.size();
        if (ch.grps[0].hv) consume_group_v(ch, ch.grps[0]);
        else consume_group(ch, ch.grps[0]);
        n_birth_cand += ch.n_cand;
        chunk_reset(ch);
      }
      n_birth_cand += ch.n_cand;
    }
    const bool piped = pipe && gi0 < E.size();
    if (piped) {
      // four chunks: the producer fills one while the steps run on another; a chunk closes at 2048 births
      // (pipe_births), 2^19 words of L'(e) or 16384 groups, and always holds whole groups
      Chunk pool[4];
      std::mutex mu;
      std::condition_variable cv;
      vector<Chunk*> freeq{&pool[0], &pool[1], &pool[2], &pool[3]};
      std::deque<Chunk*> ready;
      bool stop = false, pfail = false;
      std::exception_ptr perr;
      std::thread prod([&]() {
        try {
          size_t gi = gi0;
          int grp = grp0;
          long long produced = 0;
          for (;;) {
            Chunk* c;
            {
              std::unique_lock<std::mutex> lk(mu);
              cv.wait(lk, [&] { return stop || !freeq.empty(); });
              if (stop) return;
              c = freeq.back();
              freeq.pop_back();
            }
            chunk_reset(*c);
            int ng = 0;  // groups read into this chunk, with births or not
            do {
              const bool want_v = vpol == 1 || (vpol < 0 && produced - consumed.load(std::memory_order_relaxed) >= ahead_min);
              const size_t g0 = c->gb.size();
              gi = enum_group(ps, *c, gi, ++grp, want_v);
              produced += (long long)(c->gb.size() - g0);
              ++ng;
            } while (gi < E.size() && c->gb.size() < pipe_births && c->lle_used < ((size_t)1 << 19) && ng < 16384);
            c->last = gi >= E.size();
            const bool last = c->last;
            {
              std::lock_guard<std::mutex> lk(mu);
              ready.push_back(c);
            }
            cv.notify_all();
            if (last) return;
          }
        } catch (...) {
          std::lock_guard<std::mutex> lk(mu);
          perr = std::current_exception();
          pfail = true;
          cv.notify_all();
        }
      });
      try {
        for (;;) {
          Chunk* c;
          {
            const double tw = prof ? now() : 0;
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return pfail || !ready.empty(); });
            if (ready.empty()) std::rethrow_exception(perr);
            c = ready.front();
            ready.pop_front();
            if (prof) t_wait += now() - tw;
          }
          n_birth_cand += c->n_cand;
          for (const Grp& G : c->grps) {
            if (G.hv) { consume_group_v(*c, G); ++n_vgrp; }
            else consume_group(*c, G);
            n_cons += (long long)(G.g1 - G.g0);
            if (n_cons - n_pub >= 256) {
              consumed.store(n_cons, std::memory_order_relaxed);
              n_pub = n_cons;
            }
          }
          const bool last = c->last;
          {
            std::lock_guard<std::mutex> lk(mu);
            freeq.push_back(c);
          }
          cv.notify_all();
          if (last) break;
        }
      } catch (...) {
        {
          std::lock_guard<std::mutex> lk(mu);
          stop = true;
        }
        cv.notify_all();
        prod.join();
        throw;
      }
      prod.join();
    }
    for (size_t b = 0; b < F.bs.size(); ++b)
      if (F.alive[b]) { odim.push_back(d); obirth.push_back(F.bs[b].val); odeath.push_back(INF); }
    if (prof) {
      if (cchain) fprintf(stderr, "fwd-top chains: contiguous runs, %zu faces, %zu entries in a pool of %zu, %lld compactions\n", cf.size(), ctot, cpool.size(), n_ccompact);
      fprintf(stderr, "fwd-top dim %d: d-simplices %lld births %zu (+%lld without a record) step1 %lld step2 %lld scan %lld V %lld registered %lld deaths %lld subst %lld expand %lld pool %zu | %.3fs\n",
              d, n_birth_cand, F.bs.size(), n_norec, n_step1, n_step2, n_scan, n_vt, n_reg, F.n_death, F.n_upd, F.n_comp, F.pool.size(), now() - t0);
      if (F.dense) fprintf(stderr, "fwd-top dense: epochs %lld, W %d words, alive %d, bitsets %zu\n", F.n_epoch, F.W, F.n_alive, F.bit_ids.size());
      if (piped) fprintf(stderr, "fwd-top pipeline from edge %zu of %zu: births on a second thread, with V and slots for %lld groups; the steps waited %.3fs\n", gi0, E.size(), n_vgrp, t_wait);
    }
  }

  // v26: H_0 / H_1 straight from a condensed distance matrix (forward annotation; no edge list, no full sort)
  bool run_condensed(int n_, const double* D, double thr, int maxdim_, int threads) {
    n = n_;
    maxdim = maxdim_;
    GW = (n + 63) / 64;
    bits = 1;
    while ((1 << bits) < n) ++bits;
    S = maxdim + 2;
    if (bits * S > 128 || S > 16 || maxdim > 1) return false;
    init_fields();
    T = threads > 0 ? threads : (int)std::max(1u, std::thread::hardware_concurrency());
    nowt = true;
    fused = maxdim == 1;
    dense = false;
    in_D = D;
    in_thr = thr;
    const double t0 = now();
    if (n >= 2) buckets_from_condensed();
    else { Rs.clear(); bk.assign(2, 0); bk_sorted.assign(1, 0); bucketed = true; }
    tb_scatter = now() - t0;
    bucket_tree(maxdim == 0);
    if (prof) fprintf(stderr, "dim 0 (condensed): %zu edges in %zu buckets | scatter %.3fs tree %.3fs (%zu buckets sorted)\n",
                      Rs.size(), bk.size() - 1, tb_scatter, tb_tree, nb_tree);
    if (maxdim == 0) return true;
    ClearSet nxt;
    forward_d1(nxt.hm, true);
    method_used |= 2u;
    return true;
  }

  // v30: locality order of a graph (reverse Cuthill-McKee, as in het.cpp): perm[label] = new label
  static vector<int> rcm_order(int n, int M, const int* u, const int* v) {
    vector<int> dg(n, 0), off(n + 1, 0);
    for (int e = 0; e < M; ++e) if (u[e] != v[e]) { ++dg[u[e]]; ++dg[v[e]]; }
    for (int i = 0; i < n; ++i) off[i + 1] = off[i] + dg[i];
    vector<int> adjl((size_t)off[n] + 1);
    {
      vector<int> pos(off.begin(), off.end() - 1);
      for (int e = 0; e < M; ++e) if (u[e] != v[e]) { adjl[pos[u[e]]++] = v[e]; adjl[pos[v[e]]++] = u[e]; }
    }
    vector<int> byd(n);
    for (int i = 0; i < n; ++i) byd[i] = i;
    std::sort(byd.begin(), byd.end(), [&](int x, int y) { return dg[x] < dg[y] || (dg[x] == dg[y] && x < y); });
    vector<int> ord, level(n, -1), q, nb;
    ord.reserve(n);
    vector<char> seen(n, 0);
    auto bfs_last = [&](int s0) {  // a minimum-degree vertex of the last BFS level from s0
      q.assign(1, s0);
      level[s0] = 0;
      size_t h = 0;
      while (h < q.size()) {
        const int x = q[h++];
        for (int t = off[x]; t < off[x + 1]; ++t) {
          const int y = adjl[t];
          if (level[y] < 0) { level[y] = level[x] + 1; q.push_back(y); }
        }
      }
      const int L = level[q.back()];
      int best = q.back();
      for (int x : q) if (level[x] == L && dg[x] < dg[best]) best = x;
      for (int x : q) level[x] = -1;
      return best;
    };
    for (int s0 : byd) {
      if (seen[s0]) continue;
      const int st0 = bfs_last(s0);
      size_t h = ord.size();
      ord.push_back(st0);
      seen[st0] = 1;
      while (h < ord.size()) {
        const int x = ord[h++];
        nb.clear();
        for (int t = off[x]; t < off[x + 1]; ++t)
          if (!seen[adjl[t]]) { seen[adjl[t]] = 1; nb.push_back(adjl[t]); }
        std::sort(nb.begin(), nb.end(), [&](int p1, int p2) { return dg[p1] < dg[p2] || (dg[p1] == dg[p2] && p1 < p2); });
        for (int y : nb) ord.push_back(y);
      }
    }
    std::reverse(ord.begin(), ord.end());
    vector<int> perm(n);
    for (int i = 0; i < n; ++i) perm[ord[i]] = i;
    return perm;
  }
  vector<double> wclamp;
  bool run(int n_, int M, const int* u, const int* v, const double* w, int maxdim_, int threads) {
    // vertices have value 0 and every simplex the largest value of its faces: negative edge values count as 0
    for (int e = 0; e < M; ++e)
      if (w[e] < 0) {
        wclamp.assign(w, w + M);
        for (double& x : wclamp) x = std::max(x, 0.0);
        w = wclamp.data();
        break;
      }
    n = n_;
    maxdim = maxdim_;
    GW = (n + 63) / 64;
    bits = 1;
    while ((1 << bits) < n) ++bits;
    S = maxdim + 2;
    if (bits * S <= 128 && S <= 16) init_fields();
    if (bits * S > 128 || S > 16) return false;
    T = threads > 0 ? threads : (int)std::max(1u, std::thread::hardware_concurrency());
    // edge values are looked up by the cohomology path and by forward annotation above dimension 1;
    // H_0 / H_1 by forward annotation only need the input list (no n x n matrix, no adjacency lists)
    nowt = (maxdim <= 1 && mode != 1);
    fused = nowt && maxdim == 1;
    if (!nowt) {  // (H_0 / H_1 by forward annotation need no adjacency bitsets)
      // v30: a large sparse graph is relabelled in a locality order (reverse Cuthill-McKee), so that the windows
      // of the rows are short (the bars do not depend on the labels); FPH_RCM=1 / 0 forces it on / off
      const char* fr = std::getenv("FPH_RCM");
      const bool want = fr ? std::atoi(fr) != 0 : (n >= 4096 && (double)M < 0.0625 * (double)n * (n - 1));
      if (want && n >= 2) {
        const vector<int> perm = rcm_order(n, M, u, v);
        rl_u.resize(M);
        rl_v.resize(M);
        for (int e = 0; e < M; ++e) { rl_u[e] = perm[u[e]]; rl_v[e] = perm[v[e]]; }
        u = rl_u.data();
        v = rl_v.data();
      }
      set_windows([&](auto&& add) { for (int e = 0; e < M; ++e) add(u[e], v[e]); });
      init_rows(A, 1, ~word(0));
    }
    in_u = u; in_v = v; in_w = w; in_M = M;
    // dense n x n value matrix when it is small or the vertices have many neighbours (average degree >= 32:
    // many lookups per row); sorted rows otherwise.  v26: a trimmed graph is often sparse, and filling 72 MB
    // for n = 3000 (torus 3000: 8933 edges) cost more than the whole engine
    dense = !nowt && n <= 3000 && (n <= 1024 || (double)M >= 16.0 * n);
    if (nowt) {
    } else if (dense) Wd.assign((size_t)n * n, INF);
    else {
      rp.assign(n + 1, 0);
      for (int e = 0; e < M; ++e) { ++rp[u[e] + 1]; ++rp[v[e] + 1]; }
      for (int i = 0; i < n; ++i) rp[i + 1] += rp[i];
      vector<std::pair<int, double>> tmp(2 * (size_t)M);
      vector<int> fill(rp.begin(), rp.end() - 1);
      for (int e = 0; e < M; ++e) { tmp[fill[u[e]]++] = {v[e], w[e]}; tmp[fill[v[e]]++] = {u[e], w[e]}; }
      rc.resize(2 * (size_t)M);
      rv.resize(2 * (size_t)M);
      for (int i = 0; i < n; ++i) {
        std::sort(tmp.begin() + rp[i], tmp.begin() + rp[i + 1]);
        for (int t = rp[i]; t < rp[i + 1]; ++t) { rc[t] = tmp[t].first; rv[t] = tmp[t].second; }
      }
    }
    for (int e = 0; e < M && !nowt; ++e) {
      int a = u[e], b = v[e];
      if (a == b) continue;
      if (pk) {  // v33
        A[(size_t)spos(a, b >> 6)] |= word(1) << (b & 63);
        A[(size_t)spos(b, a >> 6)] |= word(1) << (a & 63);
      } else {
        A[(size_t)(wb[a] + (b >> 6))] |= word(1) << (b & 63);
        A[(size_t)(wb[b] + (a >> 6))] |= word(1) << (a & 63);
      }
      if (dense) Wd[(size_t)a * n + b] = Wd[(size_t)b * n + a] = w[e];
    }
    if (prof) fph_mem_print("after rows:");
    ClearSet clr, nxt;
    dim0(clr.hm);
    if (prof) fph_mem_print("after dimension 0:");
    bool complete = true;  // clr holds every death of the previous dimension
    bool heavy = false;
    for (int d = 1; d <= maxdim; ++d) {
      nxt.clear();
      const bool top = (d == maxdim);
      // method: forward annotation for H1 (always) and for the top dimension 2; cohomology otherwise,
      // switching to forward annotation when its reduction exceeds the fill-in budget
      bool fwd = mode == 2 || (mode == 0 && (d == 1 || (d == 2 && top) || (heavy && d <= 3)));
      if (!fwd) {
        const size_t mark = odim.size();
        if (d >= 2 && !E.empty() && !std::getenv("FPH_OLDSTREAM") && !std::getenv("FPH_FLATRED")) reduce_groups(d, clr, nxt);
        else reduce_dim(d, clr, nxt);
        if (aborted) {  // discard this dimension's partial output and redo it forward
          odim.resize(mark); obirth.resize(mark); odeath.resize(mark);
          nxt.clear();
          aborted = false;
          ++n_switched;
          heavy = true;  // homology-heavy input: the next low dimension goes straight to forward annotation
          fwd = true;
        } else complete = false;
      }
      if (fwd) {
        const size_t mark = odim.size();
        if (d == 1) {
          forward_d1(nxt.hm, top);
          if (!E.empty()) { decltype(Rs)().swap(Rs); vector<char>().swap(E_mst); }  // v33: E carries the edges on
        }
        else if (top) forward_top(d, clr, complete);
        else forward_dim(d, clr, complete, nxt.hm);
        complete = true;
        method_used |= 1u << d;
        // many H_1 bars per vertex (random distances, noise): H_2 and H_3 are homology-heavy as well, so they
        // go straight to forward annotation instead of first trying cohomology against the fill-in budget
        if (d == 1 && mode == 0 && (double)(odim.size() - mark) > 3.0 * n) heavy = true;
      }
      if (prof) {
        char where[32];
        std::snprintf(where, sizeof where, "after dimension %d:", d);
        fph_mem_print(where);
      }
      std::swap(clr, nxt);
    }
    return true;
  }
};

}  // namespace

// mode: 0 auto (forward annotation for H1 and a top H2, cohomology elsewhere with a switch to forward
// annotation past the fill-in budget), 1 cohomology only, 2 forward annotation only.
// budget: pushes per simplex before the switch (0 = default 30; < 0: |budget| without the 3e6 allowance).
extern "C" void* fph_run3(int n, int M, const int* u, const int* v, const double* w, int maxdim, int threads,
                          double budget, int mode) {
  Engine* E = new Engine();
  E->budget = budget == 0 ? 30.0 : budget;
  E->mode = mode;
  if (const char* s = std::getenv("FPH_MODE")) E->mode = std::atoi(s);
  if (!E->run(n, M, u, v, w, maxdim, threads)) { delete E; return nullptr; }
  return E;
}
// v26: from a condensed distance matrix D (scipy pdist order, n (n - 1) / 2 entries); the entries <= thr are
// the edges.  maxdim <= 1 (forward annotation): read straight into value buckets; otherwise (or mode 1, or
// FPH_NOBUCKET set) the edge list is built and fph_run3 runs on it.
extern "C" void* fph_run_condensed(int n, const double* D, double thr, int maxdim, int threads, double budget,
                                   int mode) {
  int md = mode;
  if (const char* s = std::getenv("FPH_MODE")) md = std::atoi(s);
  if (maxdim <= 1 && md != 1 && !std::getenv("FPH_NOBUCKET")) {
    Engine* E = new Engine();
    E->budget = budget == 0 ? 30.0 : budget;
    E->mode = md;
    if (!E->run_condensed(n, D, thr, maxdim, threads)) { delete E; return nullptr; }
    return E;
  }
  const size_t N = n >= 2 ? (size_t)n * (n - 1) / 2 : 0;
  size_t M = 0;
  for (size_t i = 0; i < N; ++i) M += (D[i] <= thr);
  if (M > (size_t)std::numeric_limits<int>::max()) return nullptr;
  vector<int> u(M), v(M);
  vector<double> w(M);
  size_t k = 0, idx = 0;
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j, ++idx)
      if (D[idx] <= thr) { u[k] = i; v[k] = j; w[k] = D[idx]; ++k; }
  return fph_run3(n, (int)M, u.data(), v.data(), w.data(), maxdim, threads, budget, mode);
}
extern "C" long long fph_nedges(void* h) {
  if (!h) return -1;
  const auto& e = *(Engine*)h;
  return (long long)(e.bucketed ? e.bucket_input_size : e.Rs.size());
}
extern "C" void* fph_run2(int n, int M, const int* u, const int* v, const double* w, int maxdim, int threads,
                          double budget) {
  return fph_run3(n, M, u, v, w, maxdim, threads, budget, 0);
}
extern "C" void* fph_run(int n, int M, const int* u, const int* v, const double* w, int maxdim, int threads) {
  return fph_run3(n, M, u, v, w, maxdim, threads, 0.0, 0);
}
extern "C" int fph_aborted(void* h) { return h ? (int)((Engine*)h)->aborted : 0; }
extern "C" int fph_switched(void* h) { return h ? ((Engine*)h)->n_switched : 0; }
extern "C" unsigned fph_methods(void* h) { return h ? ((Engine*)h)->method_used : 0u; }
extern "C" long long fph_count(void* h) { return h ? (long long)((Engine*)h)->odim.size() : -1; }
extern "C" void fph_fetch(void* h, int* dims, double* births, double* deaths) {
  Engine* E = (Engine*)h;
  for (size_t i = 0; i < E->odim.size(); ++i) { dims[i] = E->odim[i]; births[i] = E->obirth[i]; deaths[i] = E->odeath[i]; }
}
extern "C" void fph_free(void* h) { delete (Engine*)h; }
