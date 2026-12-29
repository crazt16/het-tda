// Integer torsion of a flag filtration, every degree 1..p, every prime and exponent, in one pass over the edges.
//
// Each k-simplex s of the current complex carries ann(s), an integer vector in the coordinates of the classes alive now
// (persistent cohomology's annotations, over Z).  A new (k+1)-simplex has the class  sum +-ann(face)  in
// Z^alive / <core relations>:  0 -> nothing happens (the usual case: k+2 look-ups);  a leading coefficient +-1 -> that
// coordinate is eliminated everywhere;  any other leading coefficient -> the relation joins the core.  So
//   core empty at t      <=>  no H_k(K_t, K_s; Z) has torsion (rows ordered by the filtration),
//   SNF of the core at t  =   the torsion subgroup of H_k(K_t; Z), every prime and exponent.
// k-simplices whose own class was eliminated by a unit one degree below have annotation 0 (they carry no cycle).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>
#include <string>
#include <vector>
namespace ztor {
using std::vector; using std::pair;
typedef long long ll; typedef __int128 LL; typedef unsigned __int128 u128;
struct Overflow {}; struct TooBig {};
struct Event { int dim; double t; int core; vector<LL> tor; };
struct Bar { int dim; double b, d; };

struct Result { double reached = 0; vector<Event> ev; vector<Bar> bars; vector<long long> cnt; long long simplices = 0; vector<double> maxc; vector<long long> upd, elim, ncore; };
struct Hash {  // sorted vertices (21 bits each) -> index
  vector<u128> K; vector<int> V; size_t mask = 0, n = 0;
  Hash() { K.assign(1024, 0); V.assign(1024, -1); mask = 1023; }
  static inline size_t h(u128 k) { uint64_t x = (uint64_t)k * 0x9E3779B97F4A7C15ull ^ (uint64_t)(k >> 64) * 0xC2B2AE3D27D4EB4Full; x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ull; return x ^ (x >> 32); }
  void put(u128 k, int v) {
    if (2 * (n + 1) > K.size()) { vector<u128> k0; vector<int> v0; k0.swap(K); v0.swap(V); K.assign(k0.size() * 2, 0); V.assign(k0.size() * 2, -1); mask = K.size() - 1; for (size_t i = 0; i < k0.size(); ++i) if (v0[i] >= 0) raw(k0[i], v0[i]); }
    raw(k, v); ++n;
  }
  void raw(u128 k, int v) { size_t p = h(k) & mask; while (V[p] >= 0) p = (p + 1) & mask; K[p] = k; V[p] = v; }
  int get(u128 k) const { size_t p = h(k) & mask; while (V[p] >= 0) { if (K[p] == k) return V[p]; p = (p + 1) & mask; } return -1; }
};

template <class I> struct Core {  // I: int64, and __int128 when that overflows (every operation is checked)
struct T { int i; I c; };
typedef vector<T> Vec;  // coordinates increasing
static inline I add(I a, I b) { I r; if (__builtin_add_overflow(a, b, &r)) throw Overflow(); return r; }
static inline I mul(I a, I b) { I r; if (__builtin_mul_overflow(a, b, &r)) throw Overflow(); return r; }
static inline I neg(I a) { return mul(a, (I)-1); }
static inline I iabs(I a) { return a < 0 ? neg(a) : a; }
static void axpy(const Vec& a, I x, const Vec& b, I y, Vec& o) {
  o.clear(); size_t i = 0, j = 0;
  while (i < a.size() || j < b.size()) {
    if (j == b.size() || (i < a.size() && a[i].i < b[j].i)) { if (x) o.push_back({a[i].i, mul(x, a[i].c)}); ++i; }
    else if (i == a.size() || b[j].i < a[i].i) { if (y) o.push_back({b[j].i, mul(y, b[j].c)}); ++j; }
    else { const I v = add(mul(x, a[i].c), mul(y, b[j].c)); if (v) o.push_back({a[i].i, v}); ++i; ++j; }
  }
}
static I egcd(I a, I b, I& x, I& y) { if (!b) { x = a < 0 ? -1 : 1; y = 0; return iabs(a); } I x1, y1; const I g = egcd(b, a % b, x1, y1); x = y1; y = add(x1, neg(mul(a / b, y1))); return g; }
static vector<I> snf(vector<vector<I>> M) {
  vector<I> d; const int m = (int)M.size(), n = m ? (int)M[0].size() : 0; vector<char> ur(m, 0), uc(n, 0);
  for (;;) {
    int pi = -1, pj = -1; I best = 0;
    for (int i = 0; i < m; ++i) if (!ur[i]) for (int j = 0; j < n; ++j) if (!uc[j] && M[i][j]) { const I v = iabs(M[i][j]); if (pi < 0 || v < best) { best = v; pi = i; pj = j; } }
    if (pi < 0) break;
    const I p = M[pi][pj]; bool clean = true;
    for (int i = 0; i < m; ++i) if (!ur[i] && i != pi && M[i][pj]) { const I q = M[i][pj] / p; for (int j = 0; j < n; ++j) if (!uc[j]) M[i][j] = add(M[i][j], neg(mul(q, M[pi][j]))); if (M[i][pj]) clean = false; }
    for (int j = 0; j < n; ++j) if (!uc[j] && j != pj && M[pi][j]) { const I q = M[pi][j] / p; for (int i = 0; i < m; ++i) if (!ur[i]) M[i][j] = add(M[i][j], neg(mul(q, M[i][pj]))); if (M[pi][j]) clean = false; }
    if (!clean) continue;
    int bi = -1;
    for (int i = 0; i < m && bi < 0; ++i) if (!ur[i] && i != pi) for (int j = 0; j < n; ++j) if (!uc[j] && j != pj && M[i][j] % p) { bi = i; break; }
    if (bi >= 0) { for (int j = 0; j < n; ++j) if (!uc[j]) M[pi][j] = add(M[pi][j], M[bi][j]); continue; }
    d.push_back(best); ur[pi] = 1; uc[pj] = 1;
  }
  return d;
}

struct Level {  // homology in degree k
  vector<Vec> ann;             // of the k-simplices
  vector<vector<int>> occ;     // coordinate -> k-simplices whose annotation has (or had) it
  vector<double> val;          // coordinate -> value at which it appeared
  vector<char> dead;
  std::map<int, Vec> core;     // leading coordinate -> relation (leading coefficient > 1)
  bool dirty = false; vector<I> last; int lastcore = 0;
  long long n_elim = 0, n_upd = 0, n_core = 0; I maxc = 1;
  Vec t1, t2, t3; int silent = 0;
  vector<Vec*> flight;  // relations waiting to be inserted: eliminations reach them too
  bool any_unit = false;  // absolute torsion only: any unit coefficient is eliminated (smaller numbers; no relative torsion, no bars)
  int add(int rank, double w) {  // new k-simplex; rank: what its boundary did one degree below (insert's value)
    const int s = (int)ann.size(); ann.emplace_back();
    if (rank != 1) { const int c = (int)val.size(); val.push_back(w); dead.push_back(rank == 2 ? 2 : 0);  // 2: carries no cycle over Q
      occ.push_back(vector<int>(1, s)); ann[s].push_back({c, 1}); }
    return s;
  }
  static I coef(const Vec& a, int i) {
    if (a.size() < 9) { for (auto& t : a) if (t.i == i) return t.c; return 0; }
    auto it = std::lower_bound(a.begin(), a.end(), i, [](const T& t, int x) { return t.i < x; });
    return it != a.end() && it->i == i ? it->c : 0;
  }
  // flags of a coordinate: 1 eliminated, 2 its simplex carries no cycle over Q, 4 it died over Q (led a relation; bar recorded)
  void die(int i, const Vec& y, double w, vector<Bar>* bars, int dim) {
    if (dead[i] & 4) return;
    if (dead[i] & 2)  // equal values: which simplex of the group carries the cycle is a matter of order
      for (auto& t : y) if (t.i != i && val[t.i] == val[i] && !dead[t.i]) { dead[t.i] |= 2; dead[i] &= ~2; break; }
    dead[i] |= 4; if (bars && !silent && w > val[i]) bars->push_back({dim, val[i], w});
  }
  // representatives modulo the core relations: the coefficient at a core pivot goes to (-a/2, a/2]
  void shrink(Vec& a, int below) {
    for (auto it = core.rbegin(); it != core.rend(); ++it) {
      if (it->first >= below) continue;
      const I c = coef(a, it->first); if (!c) continue;
      const I p = it->second.back().c; I q = c / p; const I m = c - q * p; if (m > p - m) ++q; else if (m <= -p - m) --q;
      if (q) { axpy(a, 1, it->second, neg(q), t3); a.swap(t3); }
    }
  }
  // returns whether no core relation had i.  Then the functional e_i shows the relation is not in p(Z^alive/core) for any p:
  // the new column is independent mod every p of those before it, so its simplex can be dropped one degree up
  bool eliminate(int i, Vec r, double w, vector<Bar>* bars, int dim) {  // relation r, coefficient +-1 at i
    const I u = coef(r, i); ++n_elim; dead[i] |= 1; dirty = true;
    die(i, r, w, bars, dim);
    if (!core.empty()) shrink(r, i);
    // core relations that contain i: take the whole core out, substitute, and rebuild its echelon form at the end
    vector<Vec> redo; bool hit = false;
    for (auto& c : core) hit |= coef(c.second, i) != 0;
    if (hit) {
      for (auto& c : core) { const I q = coef(c.second, i); if (q) { axpy(c.second, 1, r, neg(mul(q, u)), t2); redo.push_back(t2); } else redo.push_back(c.second); }
      for (auto& c : core) dead[c.first] &= ~4;  // the leads may move within one value: same bars
      core.clear();
    }
    for (Vec* f : flight) { const I q = coef(*f, i); if (q) { Vec z; axpy(*f, 1, r, neg(mul(q, u)), z); f->swap(z); } }
    vector<int> os; os.swap(occ[i]);
    for (int s : os) {
      const I q = coef(ann[s], i); if (!q) continue;
      ++n_upd;
      if (r.size() == 1) { Vec& a = ann[s]; a.erase(std::find_if(a.begin(), a.end(), [&](const T& t) { return t.i == i; })); continue; }
      axpy(ann[s], 1, r, neg(mul(q, u)), t2);
      if (!core.empty()) { shrink(t2, 1 << 30); for (auto& t : t2) if (!coef(ann[s], t.i)) occ[t.i].push_back(s); }
      else for (auto& t : r) if (t.i != i && !coef(ann[s], t.i)) occ[t.i].push_back(s);
      ann[s].assign(t2.begin(), t2.end());
      for (auto& t : ann[s]) maxc = std::max(maxc, iabs(t.c));
    }
    if (hit) {
      ++silent; const size_t f0 = flight.size(); for (auto& c : redo) flight.push_back(&c);
      for (auto& c : redo) { Vec z; z.swap(c); insert(z, w, bars, dim); }
      flight.resize(f0); --silent;
    }
    return !hit;
  }
  // 0: no new rank, 1: new rank, eliminated directly by a unit (its simplex can be dropped one degree up), 2: new rank otherwise
  int insert(Vec y, double w, vector<Bar>* bars, int dim) {
    while (!y.empty()) {
      if (any_unit) {
        if (!core.empty()) shrink(y, 1 << 30);
        if (y.empty()) return 0;
        int bq = -1; for (int q = 0; q < (int)y.size(); ++q) if ((y[q].c == 1 || y[q].c == -1) && !core.count(y[q].i) && (bq < 0 || occ[y[q].i].size() < occ[y[bq].i].size())) bq = q;
        if (bq >= 0) return eliminate(y[bq].i, y, w, bars, dim) ? 1 : 2;
      }
      const int i = y.back().i; const I c = y.back().c;
      auto it = core.find(i);
      if (it == core.end()) {
        if (c == 1 || c == -1) return eliminate(i, y, w, bars, dim) ? 1 : 2;
        for (int q = (int)y.size() - 2; q >= 0 && val[y[q].i] == val[i]; --q)  // same value: the order is ours to choose
          if ((y[q].c == 1 || y[q].c == -1) && !core.count(y[q].i)) return eliminate(y[q].i, y, w, bars, dim) ? 1 : 2;
        if (c < 0) for (auto& t : y) t.c = neg(t.c);
        die(i, y, w, bars, dim); shrink(y, i); core.emplace(i, y); ++n_core; dirty = true; return 2;
      }
      dirty = true;
      Vec& b = it->second; const I a = b.back().c;
      if (c % a == 0) { axpy(y, 1, b, neg(c / a), t1); y.swap(t1); continue; }
      I x, z; const I g = egcd(a, c, x, z); Vec nb, ny;
      axpy(b, x, y, z, nb); axpy(y, a / g, b, neg(c / g), ny);
      core.erase(it);
      if (g == 1) { flight.push_back(&ny); eliminate(i, nb, w, bars, dim); flight.pop_back(); y.swap(ny); }  // ny has no i
      else { shrink(nb, i); core.emplace(i, nb); y.swap(ny); }
    }
    return 0;
  }
  vector<I> torsion() {
    if (core.empty()) return {};
    std::map<int, int> rows; for (auto& c : core) for (auto& t : c.second) rows.emplace(t.i, 0);
    int m = 0; for (auto& r : rows) r.second = m++;
    vector<vector<I>> A(m, vector<I>(core.size(), 0)); int j = 0;
    for (auto& c : core) { for (auto& t : c.second) A[rows[t.i]][j] = t.c; ++j; }
    vector<I> o; for (I d : snf(A)) if (d > 1) o.push_back(d);
    return o;
  }
};
// edges must be sorted by value; degrees 1..p
static void run(int n, int M, const int* U, const int* V, const double* W, int p, long long max_simplices, bool want_bars, bool any_unit, Result& R) {
  vector<Level> L(p + 1); R = Result(); for (auto& X : L) X.any_unit = any_unit; vector<Hash> H(p + 1);  // H[k]: k-simplices, k >= 2 (edges: through the adjacency lists)
  vector<vector<pair<int, int>>> adj(n);           // (neighbour, edge), sorted by neighbour
  vector<int> uf(n); for (int i = 0; i < n; ++i) uf[i] = i;
  auto find = [&](int x) { while (uf[x] != x) x = uf[x] = uf[uf[x]]; return x; };
  vector<int> lk, ea, eb; vector<vector<int>> ladj; Vec y, t;
  struct Cl { int v[8]; }; vector<Cl> cur, nxt;
  auto key = [&](const int* v, int m, int skip) { u128 k = 0; for (int i = 0; i < m; ++i) if (i != skip) k = (k << 21) | (u128)(v[i] + 1); return k; };
  for (int e = 0; e < M; ++e) {
    R.reached = W[e];
    const int a = std::min(U[e], V[e]), b = std::max(U[e], V[e]); const double w = W[e];
    const int ra = find(a), rb = find(b); if (ra != rb) uf[ra] = rb;
    L[1].add(ra != rb ? 1 : 0, w); ++R.simplices;
    // link among the earlier edges
    lk.clear(); ea.clear(); eb.clear();
    { auto &A = adj[a], &B = adj[b]; size_t i = 0, j = 0;
      while (i < A.size() && j < B.size()) { if (A[i].first < B[j].first) ++i; else if (A[i].first > B[j].first) ++j; else { lk.push_back(A[i].first); ea.push_back(A[i].second); eb.push_back(B[j].second); ++i; ++j; } } }
    const int m = (int)lk.size();
    auto cls = [&](int k, const int* face, int cnt, vector<Bar>* bars) -> int {  // class of a (k+1)-simplex; faces in order, signs + - + ...
      Level& X = L[k];
      int nz = 0; for (int i = 0; i < cnt; ++i) nz += !X.ann[face[i]].empty();
      if (!nz) return 0;
      if (nz == 2) {  // very common: two equal annotations that cancel
        int p1 = -1, p2 = -1; for (int i = 0; i < cnt; ++i) if (!X.ann[face[i]].empty()) { if (p1 < 0) p1 = i; else p2 = i; }
        const Vec &A = X.ann[face[p1]], &B = X.ann[face[p2]];
        if (A.size() == B.size()) { const I s = ((p1 ^ p2) & 1) ? 1 : -1; size_t q = 0; while (q < A.size() && A[q].i == B[q].i && A[q].c == s * B[q].c) ++q; if (q == A.size()) return 0; }
      }
      y.clear(); bool first = true;
      for (int i = 0; i < cnt; ++i) { const Vec& A = X.ann[face[i]]; if (A.empty()) continue; const I s = i & 1 ? -1 : 1; if (first) { y = A; if (s < 0) for (auto& q : y) q.c = -q.c; first = false; } else { axpy(y, 1, A, s, t); y.swap(t); } }
      if (y.empty()) return 0;
      return X.insert(y, w, bars, k);
    };
    vector<Bar>* bars = want_bars ? &R.bars : nullptr;
    // triangles
    cur.clear();
    for (int i = 0; i < m; ++i) {
      int v[3] = {a, b, lk[i]}; int f[3];  // boundary of the sorted triangle: d0 = (v1 v2), d1 = (v0 v2), d2 = (v0 v1)
      const int c = lk[i];
      if (c > b) { f[0] = eb[i]; f[1] = ea[i]; f[2] = e; } else if (c > a) { f[0] = eb[i]; f[1] = e; f[2] = ea[i]; v[1] = c; v[2] = b; } else { f[0] = e; f[1] = eb[i]; f[2] = ea[i]; v[0] = c; v[1] = a; v[2] = b; }
      const int dir = cls(1, f, 3, bars); ++R.simplices;
      if (p >= 2) { const int id = L[2].add(dir, w); H[2].put(key(v, 3, -1), id); }
    }
    if (R.simplices > max_simplices) throw TooBig();
    if (p >= 2 && m >= 2) {
      // cliques of the link, by size; local adjacency among link vertices through the earlier edges
      ladj.assign(m, {});
      for (int i = 0; i < m; ++i) { auto& A = adj[lk[i]]; size_t q = 0; int j = i + 1; while (q < A.size() && j < m) { if (A[q].first < lk[j]) ++q; else if (A[q].first > lk[j]) ++j; else { ladj[i].push_back(j); ++q; ++j; } } }
      cur.resize(m); for (int i = 0; i < m; ++i) cur[i].v[0] = i;
      for (int sz = 2; sz <= p; ++sz) {  // cliques of size sz: (sz+1)-simplices, classes in degree sz
        nxt.clear();
        for (auto& c : cur) for (int j : ladj[c.v[sz - 2]]) { bool ok = true; for (int q = 0; q + 2 < sz && ok; ++q) ok = std::binary_search(ladj[c.v[q]].begin(), ladj[c.v[q]].end(), j); if (ok) { Cl d = c; d.v[sz - 1] = j; nxt.push_back(d); } }
        for (auto& c : nxt) {
          int v[10], f[10], cnt = 0; bool ia = false, ib = false;
          for (int q = 0; q < sz; ++q) { const int x = lk[c.v[q]]; if (!ia && a < x) { v[cnt++] = a; ia = true; } if (!ib && b < x) { v[cnt++] = b; ib = true; } v[cnt++] = x; }
          if (!ia) v[cnt++] = a;
          if (!ib) v[cnt++] = b;
          for (int q = 0; q < cnt; ++q) f[q] = H[sz].get(key(v, cnt, q));
          const int dir = cls(sz, f, cnt, bars); ++R.simplices;
          if (sz < p) { const int id = L[sz + 1].add(dir, w); H[sz + 1].put(key(v, cnt, -1), id); }
        }
        if (R.simplices > max_simplices) throw TooBig();
        cur.swap(nxt); if (cur.empty()) break;
      }
    }
    auto ins = [&](int x, int z) { auto& A = adj[x]; A.insert(std::lower_bound(A.begin(), A.end(), std::make_pair(z, -1)), {z, e}); };
    ins(a, b); ins(b, a);
    if (e + 1 == M || W[e + 1] > w)
      for (int k = 1; k <= p; ++k) if (L[k].dirty) {
        L[k].dirty = false; const int cs = (int)L[k].core.size(); if (!cs && !L[k].lastcore) continue;
        vector<I> tr = L[k].torsion();
        if (tr != L[k].last || (cs > 0) != (L[k].lastcore > 0)) { R.ev.push_back({k, w, cs, vector<LL>(tr.begin(), tr.end())}); L[k].last = tr; }
        L[k].lastcore = cs;
      }
  }
  for (int k = 1; k <= p; ++k) {
    R.cnt.push_back((long long)L[k].ann.size()); R.maxc.push_back((double)L[k].maxc); R.upd.push_back(L[k].n_upd); R.elim.push_back(L[k].n_elim); R.ncore.push_back(L[k].n_core);
    if (want_bars) for (size_t i = 0; i < L[k].val.size(); ++i) if (!L[k].dead[i]) R.bars.push_back({k, L[k].val[i], 1.0 / 0.0});
  }
}
};
// mode: 0 everything (relative torsion, rational bars), 1 the torsion of H_k(K_t) only, 2 stopped at R.reached (numbers beyond 128 bits)
static int run(int n, int M, const int* U, const int* V, const double* W, int p, long long mx, bool bars, Result& R, int first = 0) {
  if (first <= 0) {
    try { Core<ll>::run(n, M, U, V, W, p, mx, bars, false, R); return 0; } catch (Overflow&) {}
    try { Core<LL>::run(n, M, U, V, W, p, mx, bars, false, R); return 0; } catch (Overflow&) {}
  }
  try { Core<ll>::run(n, M, U, V, W, p, mx, false, true, R); return 1; } catch (Overflow&) {}
  try { Core<LL>::run(n, M, U, V, W, p, mx, false, true, R); return 1; } catch (Overflow&) {}
  return 2;
}
}  // namespace ztor


static std::string dec(__int128 d) { char z[48]; int q = 47; z[q] = 0; do { z[--q] = (char)('0' + (int)(d % 10)); d /= 10; } while (d); return std::string(z + q); }

extern "C" {
// edges sorted by value.  Returns a text (free it with het_ztor_free), one line each:
//   "M mode reached simplices" (mode as in ztor::run, 3: more than max_simplices simplices, 4: out of memory)
//   "E dim t core d1 d2 ..."   from the value t on the torsion of H_dim is Z/d1 + Z/d2 + ... (invariant factors);
//                              core > 0: some H_dim(K_t, K_s; Z) has torsion
char* het_ztor(int n, int M, const int* u, const int* v, const double* w, int p, long long max_simplices) {
  std::string o; ztor::Result R; int mode;
  for (int e = 1; e < M; ++e) if (!(w[e - 1] <= w[e])) return nullptr;  // not sorted
  try { mode = ztor::run(n, M, u, v, w, p, max_simplices, false, R); } catch (ztor::TooBig&) { mode = 3; } catch (std::bad_alloc&) { mode = 4; }
  char b[96];
  snprintf(b, sizeof b, "M %d %.17g ", mode, R.reached); o += b; o += dec(R.simplices); o += "\n";
  if (mode < 3) for (auto& e : R.ev) { snprintf(b, sizeof b, "E %d %.17g %d", e.dim, e.t, e.core); o += b; for (__int128 d : e.tor) { o += ' '; o += dec(d); } o += '\n'; }
  char* r = (char*)malloc(o.size() + 1); if (r) memcpy(r, o.c_str(), o.size() + 1);
  return r;
}
void het_ztor_free(char* p) { free(p); }
}
