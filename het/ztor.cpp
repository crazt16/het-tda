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
typedef long long ll; typedef unsigned __int128 u128;
struct Overflow {}; struct TooBig {}; struct Timeout {};

// Integers of any size: |x| < 2^62 in place, larger ones as a magnitude on the heap (as in FLINT's fmpz).
static thread_local long long big_work = 0, big_limit = 1LL << 62;  // word operations of the big numbers, and their budget
static inline void big_tick(long long k) { if ((big_work += k) > big_limit) throw Timeout(); }
class Big {
  typedef uint64_t W;
  struct Mag { uint32_t n, cap; W* d() { return (W*)(this + 1); } const W* d() const { return (const W*)(this + 1); } };
  ll v = 0; Mag* m = nullptr;  // m: the value is v (+-1) times the magnitude m (at least 2^62)
  static const ll LIM = 1LL << 62;
  static Mag* mk(size_t cap) { Mag* p = (Mag*)malloc(sizeof(Mag) + sizeof(W) * cap); if (!p) throw std::bad_alloc(); p->n = 0; p->cap = (uint32_t)cap; return p; }
  struct View { const W* d; uint32_t n; W one; };  // magnitude, small or not
  static void view(const Big& a, View& o) { if (a.m) { o.d = a.m->d(); o.n = a.m->n; } else { o.one = a.v < 0 ? 0 - (W)a.v : (W)a.v; o.d = &o.one; o.n = a.v != 0; } }
  static int cmpm(const W* a, uint32_t na, const W* b, uint32_t nb) { if (na != nb) return na < nb ? -1 : 1; for (uint32_t i = na; i-- > 0;) if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1; return 0; }
  void take(Mag* p, bool neg) {  // p becomes the value (p is ours)
    while (p->n && !p->d()[p->n - 1]) --p->n;
    if (p->n == 0 || (p->n == 1 && p->d()[0] < (W)LIM)) { const ll x = p->n ? (ll)p->d()[0] : 0; free(p); if (m) free(m); m = nullptr; v = neg ? -x : x; return; }
    if (m && m != p) free(m);
    m = p; v = neg ? -1 : 1;
  }
  static Mag* clone(const Mag* o) { Mag* p = mk(o->n); p->n = o->n; memcpy(p->d(), o->d(), sizeof(W) * o->n); return p; }
  // r (rn words, room for more) += x * y, all magnitudes; returns the new length.  r is long enough (zero padded) for the result
  static void addmulm(W* r, uint32_t rl, const W* x, uint32_t nx, const W* y, uint32_t ny) {
    for (uint32_t i = 0; i < nx; ++i) { u128 c = 0; const W xi = x[i]; if (!xi) continue; uint32_t j = 0; for (; j < ny; ++j) { c += (u128)xi * y[j] + r[i + j]; r[i + j] = (W)c; c >>= 64; } for (uint32_t k = i + j; c && k < rl; ++k) { c += r[k]; r[k] = (W)c; c >>= 64; } }
  }
  static bool submulm(W* r, uint32_t rl, const W* x, uint32_t nx, const W* y, uint32_t ny) {  // r -= x y; true if it went below 0 (two's complement left)
    bool under = false;
    for (uint32_t i = 0; i < nx; ++i) {
      const W xi = x[i]; if (!xi) continue; W c = 0; uint32_t j = 0;
      for (; j < ny; ++j) { const u128 t = (u128)xi * y[j] + c; const W lo = (W)t; c = (W)(t >> 64); const W q = r[i + j]; r[i + j] = q - lo; c += q < lo; }
      for (uint32_t k = i + j; c && k < rl; ++k) { const W q = r[k]; r[k] = q - c; c = q < c; }
      if (c) under = true;
    }
    return under;
  }
  static void divm(const W* a, uint32_t na, const W* b, uint32_t nb, Mag*& q, Mag*& rem) {  // Knuth D; a >= b > 0
    big_tick((long long)(na - nb + 1) * nb + 8);
    if (nb == 1) { q = mk(na); rem = mk(1); q->n = na; u128 c = 0; for (uint32_t i = na; i-- > 0;) { c = c << 64 | a[i]; q->d()[i] = (W)(c / b[0]); c %= b[0]; } rem->n = 1; rem->d()[0] = (W)c; return; }
    const int s = __builtin_clzll(b[nb - 1]); const uint32_t k = nb, l = na - k;
    Mag* U = mk(na + 1); Mag* Y = mk(k); W* u = U->d(); W* w = Y->d();
    u[na] = s ? a[na - 1] >> (64 - s) : 0; for (uint32_t i = na; i-- > 0;) u[i] = a[i] << s | (s && i ? a[i - 1] >> (64 - s) : 0);
    for (uint32_t i = k; i-- > 0;) w[i] = b[i] << s | (s && i ? b[i - 1] >> (64 - s) : 0);
    q = mk(l + 1); q->n = l + 1;
    for (uint32_t j = l + 1; j-- > 0;) {
      const u128 t = (u128)u[j + k] << 64 | u[j + k - 1]; u128 qh, rh;
      if (u[j + k] >= w[k - 1]) { qh = ~(W)0; rh = t - qh * w[k - 1]; } else { qh = t / w[k - 1]; rh = t % w[k - 1]; }
      while (!(rh >> 64) && (u128)(W)qh * w[k - 2] > (rh << 64 | u[j + k - 2])) { --qh; rh += w[k - 1]; }
      const W Q = (W)qh; W c = 0;
      for (uint32_t i = 0; i < k; ++i) { const u128 z = (u128)Q * w[i] + c; const W lo = (W)z; c = (W)(z >> 64); const W x = u[i + j]; u[i + j] = x - lo; c += x < lo; }
      const W x = u[j + k]; u[j + k] = x - c; W d = Q;
      if (x < c) { --d; u128 e = 0; for (uint32_t i = 0; i < k; ++i) { e += (u128)u[i + j] + w[i]; u[i + j] = (W)e; e >>= 64; } u[j + k] += (W)e; }
      q->d()[j] = d;
    }
    free(Y); rem = U; if (s) for (uint32_t i = 0; i < k; ++i) u[i] = u[i] >> s | u[i + 1] << (64 - s);
    rem->n = k;
  }
 public:
  Big() {} Big(int x) : v(x) {}
  Big(ll x) : v(x) { if (x >= LIM || x <= -LIM) { const W a = x < 0 ? 0 - (W)x : (W)x; m = mk(1); m->n = 1; m->d()[0] = a; v = x < 0 ? -1 : 1; } }
  Big(const Big& o) : v(o.v), m(o.m ? clone(o.m) : nullptr) {}
  Big(Big&& o) noexcept : v(o.v), m(o.m) { o.m = nullptr; o.v = 0; }
  Big& operator=(const Big& o) { if (this == &o) return *this; if (o.m) { if (m && m->cap >= o.m->n) { m->n = o.m->n; memcpy(m->d(), o.m->d(), sizeof(W) * o.m->n); } else { Mag* p = clone(o.m); if (m) free(m); m = p; } } else if (m) { free(m); m = nullptr; } v = o.v; return *this; }
  Big& operator=(Big&& o) noexcept { std::swap(v, o.v); std::swap(m, o.m); return *this; }
  ~Big() { if (m) free(m); }
  bool neg() const { return v < 0; }
  // *this += x * y
  void addmul(const Big& x, const Big& y) {
    if (!x.m && !y.m) {
      ll z, s; if (!__builtin_mul_overflow(x.v, y.v, &z)) { if (!z) return; if (!m && !__builtin_add_overflow(v, z, &s) && s < LIM && s > -LIM) { v = s; return; } }
    }
    View X, Y; view(x, X); view(y, Y); if (!X.n || !Y.n) return;
    const bool nz = x.neg() != y.neg(); View A; view(*this, A); const bool na = neg(); big_tick((long long)X.n * Y.n + 4);
    const uint32_t len = std::max(A.n, X.n + Y.n) + 1; Mag* p;
    if (m && m->cap >= len && x.m != m && y.m != m) p = m; else { p = mk(len + len / 4); memcpy(p->d(), A.d, sizeof(W) * A.n); }
    memset(p->d() + A.n, 0, sizeof(W) * (len - A.n)); p->n = len;
    bool sg = A.n ? na : nz;
    if (na == nz || !A.n) addmulm(p->d(), len, X.d, X.n, Y.d, Y.n);
    else {
      submulm(p->d(), len, X.d, X.n, Y.d, Y.n);
      if (p->d()[len - 1] >> 63) { sg = !sg; W c = 1; for (uint32_t i = 0; i < len; ++i) { p->d()[i] = ~p->d()[i] + c; c = c && !p->d()[i]; } }  // it went below 0
    }
    if (p == m) { Mag* z = m; m = nullptr; take(z, sg); } else take(p, sg);
  }
  friend Big operator+(const Big& a, const Big& b) { if (!a.m && !b.m) return Big(a.v + b.v); Big r(a); r.addmul(b, Big(1)); return r; }
  friend Big operator-(const Big& a, const Big& b) { if (!a.m && !b.m) return Big(a.v - b.v); Big r(a); r.addmul(b, Big(-1)); return r; }
  friend Big operator*(const Big& a, const Big& b) { ll x; if (!a.m && !b.m && !__builtin_mul_overflow(a.v, b.v, &x)) return Big(x); Big r; r.addmul(a, b); return r; }
  Big operator-() const { Big r(*this); r.v = -r.v; return r; }
  static void divmod(const Big& a, const Big& b, Big* q, Big* r) {  // towards 0, like C
    if (!a.m && !b.m) { if (q) *q = Big(a.v / b.v); if (r) *r = Big(a.v % b.v); return; }
    View A, B; view(a, A); view(b, B); const bool na = a.neg(), nb = b.neg();
    if (cmpm(A.d, A.n, B.d, B.n) < 0) { if (r) *r = a; if (q) *q = Big(0); return; }
    Mag *x, *y; divm(A.d, A.n, B.d, B.n, x, y);
    if (q) q->take(x, na != nb); else free(x);
    if (r) r->take(y, na); else free(y);
  }
  friend Big operator/(const Big& a, const Big& b) { Big q; divmod(a, b, &q, nullptr); return q; }
  friend Big operator%(const Big& a, const Big& b) { Big r; divmod(a, b, nullptr, &r); return r; }
  friend int cmp(const Big& a, const Big& b) { if (!a.m && !b.m) return a.v < b.v ? -1 : a.v > b.v; if (a.neg() != b.neg()) return a.neg() ? -1 : 1; View A, B; view(a, A); view(b, B); const int c = cmpm(A.d, A.n, B.d, B.n); return a.neg() ? -c : c; }
  friend bool operator<(const Big& a, const Big& b) { return cmp(a, b) < 0; } friend bool operator>(const Big& a, const Big& b) { return cmp(a, b) > 0; }
  friend bool operator<=(const Big& a, const Big& b) { return cmp(a, b) <= 0; } friend bool operator>=(const Big& a, const Big& b) { return cmp(a, b) >= 0; }
  friend bool operator==(const Big& a, const Big& b) { return cmp(a, b) == 0; } friend bool operator!=(const Big& a, const Big& b) { return cmp(a, b) != 0; }
  explicit operator bool() const { return m || v; }
  std::string str() const {
    if (!m) return std::to_string(v);
    vector<W> a(m->d(), m->d() + m->n); std::string s; const W B = 1000000000000000000ull;
    while (!a.empty()) { u128 c = 0; for (size_t i = a.size(); i-- > 0;) { c = c << 64 | a[i]; a[i] = (W)(c / B); c %= B; } while (!a.empty() && !a.back()) a.pop_back(); W x = (W)c; for (int i = 0; i < 18 && (x || !a.empty()); ++i) { s += (char)('0' + x % 10); x /= 10; } }
    if (v < 0) s += '-';
    std::reverse(s.begin(), s.end()); return s;
  }
  bool small() const { return !m; } ll value() const { return v; }
};
static inline ll add_(ll a, ll b) { ll r; if (__builtin_add_overflow(a, b, &r)) throw Overflow(); return r; }
static inline ll mul_(ll a, ll b) { ll r; if (__builtin_mul_overflow(a, b, &r)) throw Overflow(); return r; }
static inline Big add_(const Big& a, const Big& b) { return a + b; }
static inline Big mul_(const Big& a, const Big& b) { return a * b; }
static inline void addmul_(ll& a, ll x, ll y) { a = add_(a, mul_(x, y)); }
static inline void addmul_(Big& a, const Big& x, const Big& y) { a.addmul(x, y); }
static inline void conv(ll a, ll& o) { o = a; }
static inline void conv(ll a, Big& o) { o = Big(a); }
static inline void conv(const Big& a, Big& o) { o = a; }
static inline void conv(const Big& a, ll& o) { if (!a.small()) throw Overflow(); o = a.value(); }
static inline std::string str_(ll a) { return std::to_string(a); }
static inline std::string str_(const Big& a) { return a.str(); }
// from t on: H_dim(K_t; Z) has torsion Z/tor[0] + Z/tor[1] + ... ; map: the previous group -> this one (rows: these summands, columns: the previous ones)
struct Event { int dim; double t; int core; vector<std::string> tor, map; };
struct Bar { int dim; double b, d; };

struct Result { double reached = 0; vector<Event> ev; vector<Bar> bars; vector<long long> cnt; long long simplices = 0; vector<long long> upd, elim, ncore; };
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

// Torsion of Z^m / <columns of A> (independent columns), with coordinates.  In: A (m x n), Z (m x g): torsion elements to be located.
// Out: d (invariant factors > 1), X (d.size() x g): coordinates of the columns of Z, G: a new basis, G[l] of order d[l] (m entries each).
// Everything is done mod N = (a multiple of every invariant factor)^2, so no entry grows beyond N.  With U A V = D:
// the coordinates of z are (U z)_l mod d_l, and G[l] = A V_l / d_l, which only needs V_l mod d_l and is exactly a torsion element.
template <class J> struct Smith {
  typedef vector<vector<J>> Mat;
  static J ab(const J& a) { return a < J(0) ? mul_(a, J(-1)) : a; }
  static J bal(const J& a, const J& N) { J r = a % N; if (r < J(0)) r = r + N; if (r > N - r) r = r - N; return r; }
  static J red(const J& a, const J& q, const J& b, const J& N) { return bal(add_(a, mul_(mul_(q, b), J(-1))), N); }  // a - q b
  static J gcd(J a, J b) { a = ab(a); b = ab(b); while (b) { J r = a % b; a = b; b = r; } return a; }
  static void run(const Mat& A, const Mat& Z, const J& P, vector<J>& d, Mat& X, Mat& G) {
    const int m = (int)A.size(), n = m ? (int)A[0].size() : 0, g = m ? (int)Z[0].size() : 0; const J N = mul_(P, P);
    Mat M = A, C = Z, V(n, vector<J>(n, J(0))); for (int i = 0; i < n; ++i) V[i][i] = J(1);
    for (auto& r : M) for (auto& x : r) x = bal(x, N);
    for (auto& r : C) for (auto& x : r) x = bal(x, N);
    vector<char> ur(m, 0), uc(n, 0); d.clear(); X.clear(); G.clear();
    for (int step = 0; step < n;) {
      int pi = -1, pj = -1; J best(0);
      for (int i = 0; i < m; ++i) if (!ur[i]) for (int j = 0; j < n; ++j) if (!uc[j] && M[i][j]) { const J v = ab(M[i][j]); if (pi < 0 || v < best) { best = v; pi = i; pj = j; } }
      if (pi < 0) throw std::bad_alloc();  // cannot happen: every invariant factor divides P, so it is not 0 mod P^2
      const J p = M[pi][pj]; bool clean = true;
      for (int i = 0; i < m; ++i) if (!ur[i] && i != pi && M[i][pj]) {
        const J q = M[i][pj] / p; for (int j = 0; j < n; ++j) if (!uc[j] && M[pi][j]) M[i][j] = red(M[i][j], q, M[pi][j], N);
        for (int j = 0; j < g; ++j) if (C[pi][j]) C[i][j] = red(C[i][j], q, C[pi][j], N);
        if (M[i][pj]) clean = false;
      }
      for (int j = 0; j < n; ++j) if (!uc[j] && j != pj && M[pi][j]) {
        const J q = M[pi][j] / p; for (int i = 0; i < m; ++i) if (!ur[i] && M[i][pj]) M[i][j] = red(M[i][j], q, M[i][pj], N);
        for (int i = 0; i < n; ++i) if (V[i][pj]) V[i][j] = red(V[i][j], q, V[i][pj], N);
        if (M[pi][j]) clean = false;
      }
      if (!clean) continue;
      const J e = gcd(p, N);
      if (e != p) {  // p = unit * e mod N: scale the row by a unit u with u p = e
        J a = ab(p), b = N, x0(1), x1(0); while (b) { const J q = a / b; J t = a - mul_(q, b); a = b; b = t; t = add_(x0, mul_(mul_(q, x1), J(-1))); x0 = x1; x1 = t; }
        J u = p < J(0) ? mul_(x0, J(-1)) : x0; const J s = N / e; while (gcd(u, N) != J(1)) u = add_(u, s);
        u = bal(u, N); M[pi][pj] = e; for (int j = 0; j < g; ++j) C[pi][j] = bal(mul_(C[pi][j], u), N);
      }
      int bi = -1;
      if (e != J(1)) for (int i = 0; i < m && bi < 0; ++i) if (!ur[i] && i != pi) for (int j = 0; j < n; ++j) if (!uc[j] && j != pj && M[i][j] % e) { bi = i; break; }
      if (bi >= 0) { for (int j = 0; j < n; ++j) if (!uc[j]) M[pi][j] = bal(add_(M[pi][j], M[bi][j]), N); for (int j = 0; j < g; ++j) C[pi][j] = bal(add_(C[pi][j], C[bi][j]), N); continue; }
      ur[pi] = 1; uc[pj] = 1; ++step;
      if (e == J(1)) continue;
      d.push_back(e); vector<J> x(g), z(m, J(0)), v(n);
      for (int j = 0; j < g; ++j) { x[j] = C[pi][j] % e; if (x[j] < J(0)) x[j] = x[j] + e; }
      for (int j = 0; j < n; ++j) v[j] = bal(V[j][pj], e);
      for (int i = 0; i < m; ++i) { for (int j = 0; j < n; ++j) if (A[i][j] && v[j]) z[i] = add_(z[i], mul_(A[i][j], v[j])); if (z[i] % e) throw std::bad_alloc(); z[i] = z[i] / e; }
      X.push_back(x); G.push_back(z);
    }
  }
};
template <class I> struct Core {  // I: int64 (every operation checked), and Big when that overflows
struct T { int i; I c; };
typedef vector<T> Vec;  // coordinates increasing
static inline I add(const I& a, const I& b) { return add_(a, b); }
static inline I mul(const I& a, const I& b) { return mul_(a, b); }
static inline I neg(const I& a) { return mul_(a, I(-1)); }
static inline I iabs(const I& a) { return a < I(0) ? neg(a) : a; }
static void axpy(const Vec& a, I x, const Vec& b, I y, Vec& o) {
  o.clear(); size_t i = 0, j = 0;
  while (i < a.size() || j < b.size()) {
    if (j == b.size() || (i < a.size() && a[i].i < b[j].i)) { if (x) o.push_back({a[i].i, mul(x, a[i].c)}); ++i; }
    else if (i == a.size() || b[j].i < a[i].i) { if (y) o.push_back({b[j].i, mul(y, b[j].c)}); ++j; }
    else { const I v = add(mul(x, a[i].c), mul(y, b[j].c)); if (v) o.push_back({a[i].i, v}); ++i; ++j; }
  }
}
// a += y b; a may trade its storage with o
static void addto(Vec& a, const I& y, const Vec& b, Vec& o) {
  o.clear(); size_t i = 0, j = 0;
  while (i < a.size() || j < b.size()) {
    if (j == b.size() || (i < a.size() && a[i].i < b[j].i)) o.push_back(std::move(a[i++]));
    else if (i == a.size() || b[j].i < a[i].i) { o.push_back({b[j].i, mul(y, b[j].c)}); ++j; }
    else { addmul_(a[i].c, y, b[j].c); if (a[i].c) o.push_back(std::move(a[i])); ++i; ++j; }
  }
  a.swap(o);
}
static I egcd(I a, I b, I& x, I& y) { if (!b) { x = I(a < I(0) ? -1 : 1); y = I(0); return iabs(a); } I x1, y1; const I g = egcd(b, a % b, x1, y1); x = y1; y = add(x1, neg(mul(a / b, y1))); return g; }
struct Level {  // homology in degree k
  vector<Vec> ann;             // of the k-simplices
  vector<vector<int>> occ;     // coordinate -> k-simplices whose annotation has (or had) it
  vector<double> val;          // coordinate -> value at which it appeared
  vector<char> dead;
  std::map<int, Vec> core;     // leading coordinate -> relation (leading coefficient > 1)
  bool dirty = false; vector<std::string> last; int lastcore = 0;  // dirty: the torsion may have changed
  vector<Vec> gens;            // generators of the torsion as of the last value, carried along
  long long n_elim = 0, n_upd = 0, n_core = 0;
  Vec t1, t2, t3; vector<int> sup; int silent = 0;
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
      const I p = it->second.back().c; I q = c / p; const I m = c - q * p; if (m > p - m) q = q + I(1); else if (m <= neg(p) - m) q = q - I(1);
      if (q) addto(a, neg(q), it->second, t3);
    }
  }
  // returns whether no core relation had i.  Then the functional e_i shows the relation is not in p(Z^alive/core) for any p:
  // the new column is independent mod every p of those before it, so its simplex can be dropped one degree up
  bool eliminate(int i, Vec r, double w, vector<Bar>* bars, int dim) {  // relation r, coefficient +-1 at i
    const I u = coef(r, i); ++n_elim; dead[i] |= 1;
    die(i, r, w, bars, dim);
    if (!core.empty()) shrink(r, i);
    // core relations that contain i: take the whole core out, substitute, and rebuild its echelon form at the end
    vector<Vec> redo; bool hit = false;
    for (auto& c : core) hit |= coef(c.second, i) != 0;
    if (hit) {
      for (auto& c : core) { const I q = coef(c.second, i); redo.push_back(std::move(c.second)); if (q) addto(redo.back(), neg(mul(q, u)), r, t2); }
      for (auto& c : core) dead[c.first] &= ~4;  // the leads may move within one value: same bars
      core.clear(); dirty = true;
    }
    for (Vec& z : gens) { const I q = coef(z, i); if (q) { addto(z, neg(mul(q, u)), r, t2); dirty = true; } }
    for (Vec* f : flight) { const I q = coef(*f, i); if (q) addto(*f, neg(mul(q, u)), r, t2); }
    vector<int> os; os.swap(occ[i]);
    for (int s : os) {
      const I q = coef(ann[s], i); if (!q) continue;
      ++n_upd;
      if (r.size() == 1) { Vec& a = ann[s]; a.erase(std::find_if(a.begin(), a.end(), [&](const T& t) { return t.i == i; })); continue; }
      Vec& A = ann[s]; sup.clear(); for (auto& t : A) sup.push_back(t.i);
      addto(A, neg(mul(q, u)), r, t2); if (!core.empty()) shrink(A, 1 << 30);
      size_t z = 0; for (auto& t : A) { while (z < sup.size() && sup[z] < t.i) ++z; if (z == sup.size() || sup[z] != t.i) occ[t.i].push_back(s); }
      A.shrink_to_fit();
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
      if (!(c % a)) { addto(y, neg(c / a), b, t1); continue; }
      I x, z; const I g = egcd(a, c, x, z); Vec nb, ny;
      axpy(b, x, y, z, nb); axpy(y, a / g, b, neg(c / g), ny);
      core.erase(it);
      if (g == 1) { flight.push_back(&ny); eliminate(i, nb, w, bars, dim); flight.pop_back(); y.swap(ny); }  // ny has no i
      else { shrink(nb, i); core.emplace(i, nb); y.swap(ny); }
    }
    return 0;
  }
  // the torsion now, and where the previous generators went
  template <class J> void smith(vector<std::string>& ds, vector<std::string>& mp) {
    std::map<int, int> rows; for (auto& c : core) for (auto& t : c.second) rows.emplace(t.i, 0);
    int m = 0; vector<int> back; for (auto& r : rows) { r.second = m++; back.push_back(r.first); }
    typename Smith<J>::Mat A(m, vector<J>(core.size(), J(0))), Z(m, vector<J>(gens.size(), J(0))), X, G; int j = 0; J P(1); vector<J> d;
    for (auto& c : core) { for (auto& t : c.second) conv(t.c, A[rows[t.i]][j]); J q; conv(c.second.back().c, q); P = mul_(P, q); ++j; }
    j = 0; for (auto& z : gens) { for (auto& t : z) conv(t.c, Z[rows.at(t.i)][j]); ++j; }  // a torsion element lives on the coordinates of the core
    Smith<J>::run(A, Z, P, d, X, G);
    vector<Vec> ng; for (auto& g : G) { Vec z; for (int i = 0; i < m; ++i) if (g[i]) { I c; conv(g[i], c); z.push_back({back[i], c}); } ng.push_back(z); }
    for (auto& x : d) ds.push_back(str_(x));
    for (auto& r : X) for (auto& x : r) mp.push_back(str_(x));
    gens.swap(ng); for (auto& z : gens) shrink(z, 1 << 30);
  }
  void torsion(vector<std::string>& ds, vector<std::string>& mp) {
    if (core.empty()) { gens.clear(); return; }
    try { smith<ll>(ds, mp); } catch (Overflow&) { ds.clear(); mp.clear(); smith<Big>(ds, mp); }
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
      for (int i = 0; i < cnt; ++i) { const Vec& A = X.ann[face[i]]; if (A.empty()) continue; const I s = i & 1 ? -1 : 1; if (first) { y = A; if (s < 0) for (auto& q : y) q.c = -q.c; first = false; } else addto(y, s, A, t); }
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
        vector<std::string> ds, mp; L[k].torsion(ds, mp); bool same = ds == L[k].last;
        if (same) for (size_t i = 0, r = ds.size(); i < r * r && same; ++i) same = mp[i] == (i % (r + 1) ? "0" : "1");
        if (!same || (cs > 0) != (L[k].lastcore > 0)) { R.ev.push_back({k, w, cs, ds, mp}); L[k].last = ds; }
        L[k].lastcore = cs;
      }
  }
  for (int k = 1; k <= p; ++k) {
    R.cnt.push_back((long long)L[k].ann.size()); R.upd.push_back(L[k].n_upd); R.elim.push_back(L[k].n_elim); R.ncore.push_back(L[k].n_core);
    if (want_bars) for (size_t i = 0; i < L[k].val.size(); ++i) if (!L[k].dead[i]) R.bars.push_back({k, L[k].val[i], 1.0 / 0.0});
  }
}
};
// mode: 0 everything (relative torsion, rational bars), 1 the torsion of H_k(K_t) only, 2 stopped at R.reached (budget spent).
// Four attempts: relations in filtration order with int64, the same with Big (on a smaller budget: numbers grow faster there),
// then absolute torsion only with int64 and with Big.  budget: word operations on big numbers.  first: skip attempts (tests)
static int run(int n, int M, const int* U, const int* V, const double* W, int p, long long mx, bool bars, long long budget, Result& R, int first = 0) {
  for (int a = first; a < 4; ++a) {
    big_work = 0; big_limit = a == 3 ? budget : std::min(budget, 300000000LL);
    const bool b = bars && a < 2, x = a >= 2;
    try { if (a & 1) Core<Big>::run(n, M, U, V, W, p, mx, b, x, R); else Core<ll>::run(n, M, U, V, W, p, mx, b, x, R); return a < 2 ? 0 : 1; } catch (Overflow&) {} catch (Timeout&) {}
  }
  return 2;
}
}  // namespace ztor


extern "C" {
// edges sorted by value.  Returns a text (free it with het_ztor_free), one line each:
//   "M mode reached simplices" (mode as in ztor::run, 3: more than max_simplices simplices, 4: out of memory)
//   "E dim t core r d1 ... dr m11 m12 ..."   from the value t on the torsion of H_dim is Z/d1 + ... + Z/dr (invariant factors); the matrix
//        (r rows, one column for each summand of the previous E line of this dim) is the map from the previous group;
//        core > 0: some H_dim(K_t, K_s; Z) has torsion
char* het_ztor(int n, int M, const int* u, const int* v, const double* w, int p, long long max_simplices, long long budget) {
  std::string o; ztor::Result R; int mode;
  for (int e = 1; e < M; ++e) if (!(w[e - 1] <= w[e])) return nullptr;  // not sorted
  try { mode = ztor::run(n, M, u, v, w, p, max_simplices, false, budget, R); } catch (ztor::TooBig&) { mode = 3; } catch (std::bad_alloc&) { mode = 4; }
  char b[96];
  snprintf(b, sizeof b, "M %d %.17g %lld\n", mode, R.reached, R.simplices); o += b;
  if (mode < 3) for (auto& e : R.ev) { snprintf(b, sizeof b, "E %d %.17g %d %d", e.dim, e.t, e.core, (int)e.tor.size()); o += b; for (auto* q : {&e.tor, &e.map}) for (auto& d : *q) { o += ' '; o += d; } o += '\n'; }
  char* r = (char*)malloc(o.size() + 1); if (r) memcpy(r, o.c_str(), o.size() + 1);
  return r;
}
void het_ztor_free(char* p) { free(p); }
}
#ifdef ZTOR_MAIN  // stdin: n M p, then u v w.  argv: b (bars), first, budget
int main(int argc, char** argv) {
  int n, M, p; if (scanf("%d %d %d", &n, &M, &p) != 3) return 1;
  std::vector<int> u(M), v(M); std::vector<double> w(M); for (int i = 0; i < M; ++i) if (scanf("%d %d %lf", &u[i], &v[i], &w[i]) != 3) return 1;
  std::vector<int> o(M); for (int i = 0; i < M; ++i) o[i] = i; std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return w[a] < w[b]; });
  std::vector<int> U(M), V(M); std::vector<double> W(M); for (int i = 0; i < M; ++i) { U[i] = u[o[i]]; V[i] = v[o[i]]; W[i] = w[o[i]]; }
  ztor::Result R; int mode = 3;
  try { mode = ztor::run(n, M, U.data(), V.data(), W.data(), p, 1LL << 60, argc > 1 && argv[1][0] == 'b', argc > 3 ? atoll(argv[3]) : 1LL << 60, R, argc > 2 ? atoi(argv[2]) : 0); } catch (ztor::TooBig&) {}
  for (auto& e : R.ev) { printf("E %d %.17g %d %d", e.dim, e.t, e.core, (int)e.tor.size()); for (auto* q : {&e.tor, &e.map}) for (auto& d : *q) printf(" %s", d.c_str()); puts(""); }
  for (auto& b : R.bars) printf("B%d %.17g %.17g\n", b.dim, b.b, b.d);
  printf("M %d %.17g %lld work %lld\n", mode, R.reached, R.simplices, ztor::big_work);
}
#endif
