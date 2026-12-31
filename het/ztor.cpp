// Integer torsion of a flag filtration, every degree 1..p, every prime and exponent, in one pass over the edges.
//
// Each k-simplex s of the current complex carries ann(s), an integer vector in the coordinates of the classes alive now
// (persistent cohomology's annotations, over Z).  A new (k+1)-simplex has the class  sum +-ann(face)  in
// Z^alive / <core relations>:  0 -> nothing happens (the usual case: k+2 look-ups);  a leading coefficient +-1 -> that
// coordinate is eliminated everywhere;  any other leading coefficient -> the relation joins the core.  So
//   SNF of the core at t                                  =  the torsion subgroup of H_k(K_t; Z), every prime and exponent,
//   torsion of the coordinates younger than s mod the core  =  the torsion of H_k(K_t, K_s; Z).
// int64 first (eliminating the youngest coordinate); on overflow integers of any size and freer pivots, with `ghosts` for the
// eliminated coordinates that relative torsion still needs, and F_2 / F_3 persistence to settle most of its questions beforehand.
// k-simplices whose own class was eliminated by a unit one degree below have annotation 0 (they carry no cycle).
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <climits>
#include <map>
#include <new>
#include <string>
#include <system_error>
#include <thread>
#include <vector>
namespace ztor {
using std::vector; using std::pair;
typedef long long ll; typedef unsigned __int128 u128;
struct Overflow {}; struct TooBig {}; struct Timeout {};

// Integers of any size: |x| < 2^62 in place, larger ones as a magnitude on the heap (as in FLINT's fmpz).
static thread_local long long rel_limit = 40000000;  // work for one hard question about relative torsion, 0: no limit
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
  bool small() const { return !m; } ll value() const { return v; } size_t words() const { return m ? m->n : 1; }
  uint32_t mod(uint32_t p) const { u128 c = 0; if (m) for (uint32_t i = m->n; i-- > 0;) c = (c << 64 | m->d()[i]) % p; else c = (W)(v < 0 ? -v : v) % p; return v < 0 && c ? p - (uint32_t)c : (uint32_t)c; }
};
static inline ll add_(ll a, ll b) { ll r; if (__builtin_add_overflow(a, b, &r)) throw Overflow(); return r; }
static inline ll mul_(ll a, ll b) { ll r; if (__builtin_mul_overflow(a, b, &r)) throw Overflow(); return r; }
static inline Big add_(const Big& a, const Big& b) { return a + b; }
static inline Big mul_(const Big& a, const Big& b) { return a * b; }
static inline uint32_t mod_(ll a, uint32_t p) { const ll r = a % (ll)p; return (uint32_t)(r < 0 ? r + p : r); }
static inline uint32_t mod_(const Big& a, uint32_t p) { return a.mod(p); }
static inline void addmul_(ll& a, ll x, ll y) { a = add_(a, mul_(x, y)); }
static inline void addmul_(Big& a, const Big& x, const Big& y) { a.addmul(x, y); }
static inline void conv(ll a, ll& o) { o = a; }
static inline void conv(ll a, Big& o) { o = Big(a); }
static inline void conv(const Big& a, Big& o) { o = a; }
static inline void conv(const Big& a, ll& o) { if (!a.small()) throw Overflow(); o = a.value(); }
static inline size_t words_(ll) { return 1; }
static inline size_t words_(const Big& a) { return a.words(); }
static inline std::string str_(ll a) { return std::to_string(a); }
static inline std::string str_(const Big& a) { return a.str(); }
// from t on: H_dim(K_t; Z) has torsion Z/tor[0] + Z/tor[1] + ... ; map: the previous group -> this one (rows: these summands, columns: the previous ones)
struct Event { int dim; double t; int rel; vector<std::string> tor, map; };
struct Bar { int dim; double b, d; };

struct Result { double reached = 0; vector<Event> ev; vector<Bar> bars; vector<long long> cnt; long long simplices = 0; vector<long long> upd, elim, ncore; };
struct Hash {  // dimension-specific injective simplex key -> index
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

// the field with P elements (P < 2^31)
struct Zp {
  uint32_t v = 0; static thread_local uint32_t P; static thread_local uint64_t B;  // B = floor(2^64 / P) (for P = 2: 2^63)
  static void field(uint32_t p) { P = p; B = (uint64_t)(((u128)1 << 64) / p); }
  static uint32_t red(uint64_t x) { const uint64_t r = x - (uint64_t)((u128)x * B >> 64) * P; return (uint32_t)(r >= P ? r - P : r); }
  Zp() {} Zp(int x) : v(x < 0 ? P - (uint32_t)-x : (uint32_t)x) {}
  explicit operator bool() const { return v; }
  friend bool operator==(Zp a, Zp b) { return a.v == b.v; } friend bool operator!=(Zp a, Zp b) { return a.v != b.v; } friend bool operator<(Zp a, Zp b) { return a.v < b.v; } friend bool operator>(Zp a, Zp b) { return a.v > b.v; } friend bool operator<=(Zp a, Zp b) { return a.v <= b.v; }
  friend Zp operator+(Zp a, Zp b) { Zp r; r.v = a.v + b.v; if (r.v >= P) r.v -= P; return r; }
  friend Zp operator-(Zp a, Zp b) { Zp r; r.v = a.v >= b.v ? a.v - b.v : a.v + P - b.v; return r; }
  friend Zp operator*(Zp a, Zp b) { Zp r; r.v = red((uint64_t)a.v * b.v); return r; }
  friend Zp operator/(Zp a, Zp b) { uint32_t e = P - 2; Zp r = a; for (; e; e >>= 1, b = b * b) if (e & 1) r = r * b; return r; }
  friend Zp operator%(Zp, Zp) { return Zp(); } Zp operator-() const { return Zp() - *this; }
};
thread_local uint32_t Zp::P = 2; thread_local uint64_t Zp::B = 1ull << 63;
static inline void addmul_(Zp& a, Zp x, Zp y) { a.v = Zp::red(a.v + (uint64_t)x.v * y.v); }
struct Pair { double b, d; };  // of the boundary matrix (birth, death), zero length included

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
struct T { int i; I c; T() {} T(int a, I b) : i(a), c(std::move(b)) {} };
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
  bool dirty = false; vector<std::string> last;   // dirty: the torsion may have changed
  // any_unit: images of the eliminated coordinates that were not the youngest of their relation (birth, vector on the younger
  // coordinates).  With the alive coordinates they span the image of the older complexes, which relative torsion needs
  struct Ghost { double b; Vec v; }; vector<Ghost> ghosts; bool gdirty = false; int rel = 0;  // 2: not settled
  // witness of relative torsion: x (mod wp, on the coordinates younger than cut) is a torsion class, nonzero mod wp because the functional
  // phi (mod wp) kills every relation but not x.  Both are carried along; a relation with phi != 0 makes phi due for renewal
  double cut = 0; uint32_t wp = 0; bool phi_ok = false; std::map<int, uint32_t> wx, phi;
  void trim(Ghost& g) { size_t z = 0; for (auto& t : g.v) if (val[t.i] > g.b) { if (&g.v[z] != &t) g.v[z] = std::move(t); ++z; } g.v.resize(z); }
  vector<Vec> gens;            // generators of the torsion as of the last value, carried along
  long long n_elim = 0, n_core = 0;
  Vec t0, t1, t2, t3, y0; vector<int> sup; int silent = 0;
  vector<Vec*> flight;  // relations waiting to be inserted: eliminations reach them too
  bool any_unit = false;  // any unit coefficient is eliminated, not only the youngest (smaller numbers; no bars, and ghosts to keep)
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
  void shrink(Vec& a, int below) { shrink(a, below, t3); }
  void shrink(Vec& a, int below, Vec& t3) const {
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
    if (wp) { auto it = wx.find(i); if (it != wx.end()) { const uint64_t q = (uint64_t)it->second * (u < I(0) ? 1 : wp - 1) % wp; for (auto& t : r) if (val[t.i] > cut) { uint32_t& z = wx[t.i]; z = (uint32_t)((z + q * mod_(t.c, wp)) % wp); if (!z) wx.erase(t.i); } } phi.erase(i); }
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
    if (any_unit) {
      size_t z = 0;
      for (auto& g : ghosts) { const I q = coef(g.v, i); if (q) { addto(g.v, neg(mul(q, u)), r, t2); trim(g); gdirty = true; } if (!g.v.empty()) { if (&ghosts[z] != &g) ghosts[z] = std::move(g); ++z; } }
      ghosts.resize(z); Ghost g{val[i], {}}; for (auto& t : r) if (val[t.i] > val[i]) g.v.push_back({t.i, neg(mul(t.c, u))});
      if (!g.v.empty()) { ghosts.push_back(std::move(g)); gdirty = true; }
    }
    for (Vec& z : gens) { const I q = coef(z, i); if (q) { addto(z, neg(mul(q, u)), r, t2); dirty = true; } }
    for (Vec* f : flight) { const I q = coef(*f, i); if (q) addto(*f, neg(mul(q, u)), r, t2); }
    vector<int> os; os.swap(occ[i]);
    auto update = [&](int s, Vec& t2, Vec& t3, vector<int>& sup, vector<pair<int, int>>* later) {
      Vec& A = ann[s]; const I q = coef(A, i); if (!q) return;
      if (r.size() == 1) { A.erase(std::find_if(A.begin(), A.end(), [&](const T& t) { return t.i == i; })); return; }
      sup.clear(); for (auto& t : A) sup.push_back(t.i);
      addto(A, neg(mul(q, u)), r, t2); if (!core.empty()) shrink(A, 1 << 30, t3);
      size_t z = 0; for (auto& t : A) { while (z < sup.size() && sup[z] < t.i) ++z; if (z == sup.size() || sup[z] != t.i) { if (later) later->push_back({t.i, s}); else occ[t.i].push_back(s); } }
      A.shrink_to_fit();
    };
    size_t words = 0; if (std::is_same<I, Big>::value && os.size() > 64) for (auto& t : r) words += words_(t.c);
    if (words * os.size() < 400000) { for (int s : os) update(s, t2, t3, sup, nullptr); }
    else {  // big numbers, many simplices: share them out
      std::sort(os.begin(), os.end()); os.erase(std::unique(os.begin(), os.end()), os.end());
      const int nt = std::max(1, std::min(16, (int)std::thread::hardware_concurrency())); vector<vector<pair<int, int>>> later(nt); vector<long long> work(nt, 0); std::atomic<size_t> nx(0); std::atomic<bool> bad(false);
      auto job = [&](int k) { const long long w0 = big_work, l0 = big_limit; big_limit = 1LL << 62; Vec a, b; vector<int> c;
        try { for (size_t x; (x = nx.fetch_add(16)) < os.size();) for (size_t y = x; y < std::min(x + 16, os.size()); ++y) update(os[y], a, b, c, &later[k]); } catch (...) { bad = true; }
        work[k] = big_work - w0; big_work = w0; big_limit = l0; };
      vector<std::thread> th; for (int k = 1; k < nt; ++k) try { th.emplace_back(job, k); } catch (std::system_error&) { break; }
      job(0); for (auto& t : th) t.join();
      if (bad) throw std::bad_alloc();
      long long w = 0; for (auto x : work) w += x;
      for (auto& l : later) for (auto& x : l) occ[x.first].push_back(x.second);
      big_tick(w);
    }
    if (hit) {
      ++silent; const size_t f0 = flight.size(); for (auto& c : redo) flight.push_back(&c);
      for (auto& c : redo) { Vec z; z.swap(c); insert(z, w, bars, dim); }
      flight.resize(f0); --silent;
    }
    return !hit;
  }
  // 0: no new rank, 1: new rank, eliminated directly by a unit (its simplex can be dropped one degree up), 2: new rank otherwise.
  // 'directly': not after a merge with a core relation.  There the unit belongs to a multiple of y (mod core), and y itself may be
  // divisible: core 2x5 + x3, 2x3 + x1 and y = 3x3 + x1 = -2x5
  int insert(Vec y, double w, vector<Bar>* bars, int dim) {
    if (wp && phi_ok && !silent) { uint64_t z = 0; for (auto& t : y) { auto it = phi.find(t.i); if (it != phi.end()) z = (z + (uint64_t)it->second * mod_(t.c, wp)) % wp; } if (z) phi_ok = false; }
    bool merged = false; auto code = [&](bool direct) { return direct && !merged ? 1 : 2; };
    while (!y.empty()) {
      if (any_unit) {
        if (!core.empty()) shrink(y, 1 << 30);
        if (y.empty()) return 0;
        int bq = -1; for (int q = 0; q < (int)y.size(); ++q) if ((y[q].c == 1 || y[q].c == -1) && !core.count(y[q].i) && (bq < 0 || occ[y[q].i].size() < occ[y[bq].i].size())) bq = q;
        if (bq >= 0) {  // a younger one that is not much more work: fewer ghosts
          const size_t mo = std::max<size_t>(3 * occ[y[bq].i].size(), 2000); for (int q = (int)y.size() - 1; q > bq; --q) if ((y[q].c == 1 || y[q].c == -1) && !core.count(y[q].i) && occ[y[q].i].size() <= mo) { bq = q; break; }
        }
        if (bq >= 0) return code(eliminate(y[bq].i, y, w, bars, dim));
      }
      const int i = y.back().i; const I c = y.back().c;
      auto it = core.find(i);
      if (it == core.end()) {
        if (c == 1 || c == -1) return code(eliminate(i, y, w, bars, dim));
        for (int q = (int)y.size() - 2; q >= 0 && val[y[q].i] == val[i]; --q)  // same value: the order is ours to choose
          if ((y[q].c == 1 || y[q].c == -1) && !core.count(y[q].i)) return code(eliminate(y[q].i, y, w, bars, dim));
        if (c < 0) for (auto& t : y) t.c = neg(t.c);
        die(i, y, w, bars, dim); shrink(y, i); core.emplace(i, y); ++n_core; dirty = true; return 2;
      }
      dirty = true;
      Vec& b = it->second; const I a = b.back().c;
      if (!(c % a)) { addto(y, neg(c / a), b, t1); continue; }
      I x, z; const I g = egcd(a, c, x, z); Vec nb, ny;
      axpy(b, x, y, z, nb); axpy(y, a / g, b, neg(c / g), ny);
      core.erase(it); merged = true;
      if (g == 1) { flight.push_back(&ny); eliminate(i, nb, w, bars, dim); flight.pop_back(); y.swap(ny); }  // ny has no i
      else { shrink(nb, i); core.emplace(i, nb); y.swap(ny); }
    }
    return 0;
  }
  // Is there an s < now with torsion in H_k(K_now, K_s; Z)?  That group's torsion is the torsion of Z^(coordinates younger than s) modulo
  // the core and the ghosts born by s.  Rows: core (birth -inf) and ghosts.
  template <class J> struct Row { double b; std::map<int, J> v; };
  template <class J> static void sub(std::map<int, J>& a, const J& q, const std::map<int, J>& b) {  // a -= q b
    big_tick((long long)b.size()); const J m = mul_(q, J(-1)); for (auto& t : b) { auto it = a.find(t.first); if (it == a.end()) a.emplace(t.first, mul_(m, t.second)); else { addmul_(it->second, m, t.second); if (!it->second) a.erase(it); } }
  }
  template <class J> static bool unit(const J& x) { return x == J(1) || x == J(-1); }
  template <class J> bool has_torsion(vector<std::map<int, J>> R) {  // of Z^m / rows; sets the witness
    std::map<int, std::map<int, J>> F;  // generators changed by column operations, in the old ones
    for (;;) {
      size_t z = 0; for (auto& x : R) if (!x.empty()) { if (&R[z] != &x) R[z].swap(x); ++z; } R.resize(z); if (!z) return false;
      int pr = -1, pc = -1; J best(0); bool un = false;
      for (size_t i = 0; i < z; ++i) for (auto& t : R[i]) { const J v = t.second < J(0) ? mul_(t.second, J(-1)) : t.second; const bool u = v == J(1); if (pr < 0 || (u && (!un || R[i].size() < R[pr].size())) || (!un && v < best)) { pr = (int)i; pc = t.first; best = v; un |= u; } }
      const std::map<int, J> P = R[pr]; const J p = P.at(pc); bool clean = true;
      for (size_t i = 0; i < z; ++i) if ((int)i != pr) { auto it = R[i].find(pc); if (it == R[i].end()) continue; const J q = it->second / p; if (q) sub(R[i], q, P); clean &= !R[i].count(pc); }
      if (un) { R[pr].clear(); continue; }
      if (!clean) continue;
      std::map<int, J> n; auto gen = [&](int c) { auto it = F.find(c); if (it != F.end()) return it->second; std::map<int, J> e; e.emplace(c, J(1)); return e; };
      if (P.size() > 1) { std::map<int, J> f = gen(pc); for (auto& t : P) if (t.first != pc) { const J q = t.second / p; if (q) sub(f, mul_(q, J(-1)), gen(t.first)); } F[pc] = f; }
      for (auto& t : P) { const J x = t.first == pc ? t.second : t.second % p; if (x) n.emplace(t.first, x); }  // column operations: the pivot column is empty elsewhere
      if (n.size() == 1) {
        wp = 0; wx.clear(); for (uint32_t q = 2; q < 65536 && !wp; q += 1 + (q > 2)) if (!mod_(p, q)) wp = q;
        if (wp) { for (auto& t : gen(pc)) { const uint32_t z = mod_(t.second, wp); if (z) wx.emplace(t.first, z); } phi_ok = false; }
        return true;
      }
      R[pr].swap(n);
    }
  }
  template <class J> bool relative_() {
    vector<Row<J>> R; std::map<int, vector<int>> col;
    auto put = [&](double b, const Vec& a) { Row<J> r; r.b = b; for (auto& t : a) { J x; conv(t.c, x); r.v.emplace(t.i, x); } R.push_back(std::move(r)); };
    for (auto& c : core) put(-1.0 / 0.0, c.second);
    for (auto& g : ghosts) put(g.b, g.v);
    auto at = [&](double s) { vector<std::map<int, J>> A; for (auto& r : R) if (r.b <= s) { std::map<int, J> m; for (auto it = r.v.rbegin(); it != r.v.rend() && val[it->first] > s; ++it) m.insert(*it); if (!m.empty()) A.push_back(std::move(m)); } return !A.empty() && has_torsion<J>(std::move(A)); };
    // Youngest column first: if the oldest row with that column has a unit there and nothing younger, it clears the column from all other rows (all of them
    // younger, so this is allowed for every s) and leaves the picture together with the column.  What remains is tested cut by cut
    vector<char> gone(R.size(), 0); for (size_t i = 0; i < R.size(); ++i) for (auto& t : R[i].v) col[t.first].push_back((int)i);
    for (auto it = col.rbegin(); it != col.rend(); ++it) {
      const int j = it->first; int o = -1; double b = 1.0 / 0.0; vector<int> in; std::sort(it->second.begin(), it->second.end()); it->second.erase(std::unique(it->second.begin(), it->second.end()), it->second.end());
      for (int i : it->second) if (!gone[i] && R[i].v.count(j)) { in.push_back(i); b = std::min(b, R[i].b); }
      for (int i : in) if (R[i].b == b && R[i].v.rbegin()->first == j && unit(R[i].v[j]) && (o < 0 || R[i].v.size() < R[o].v.size())) o = i;
      if (o < 0) continue;
      for (int i : in) if (i != o) { const J q = mul_(R[i].v[j], R[o].v[j]); sub(R[i].v, q, R[o].v); for (auto& t : R[o].v) if (t.first != j) col[t.first].push_back(i); }
      gone[o] = 1;
    }
    size_t z = 0; for (size_t i = 0; i < R.size(); ++i) if (!gone[i] && !R[i].v.empty()) { if (z != i) R[z] = std::move(R[i]); ++z; } R.resize(z);
    vector<double> cuts; for (auto& r : R) { cuts.push_back(r.b); for (auto& t : r.v) cuts.push_back(val[t.first]); }
    std::sort(cuts.begin(), cuts.end()); cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    // from the last witness outwards
    size_t hi = std::lower_bound(cuts.begin(), cuts.end(), cut) - cuts.begin(), lo = hi;
    while (lo > 0 || hi < cuts.size()) {
      if (hi < cuts.size()) { const double s = cuts[hi++]; if (at(s)) { cut = s; return true; } }
      if (lo > 0) { const double s = cuts[--lo]; if (at(s)) { cut = s; return true; } }
    }
    return false;
  }
  // The ranks of all the matrices {rows born by s} x {columns younger than s} mod p, at once: rows oldest first, each reduced by the
  // earlier ones, leading column = youngest; the rank for s is the number of leads with birth <= s < value of the column
  vector<pair<double, int>> steps(uint32_t p, const vector<pair<double, const Vec*>>& rows, const vector<int>& cols) {
    Zp::field(p); const size_t m = cols.size(); vector<vector<Zp>> piv; vector<int> lead(m, -1); std::map<double, int> c; vector<Zp> a(m);
    for (auto& r : rows) {
      std::fill(a.begin(), a.end(), Zp()); int top = -1;
      for (auto& t : *r.second) if (val[t.i] > r.first) { const int j = (int)(std::lower_bound(cols.begin(), cols.end(), t.i) - cols.begin()); a[j].v = mod_(t.c, p); top = j; }
      for (int j = top; j >= 0 && val[cols[j]] > r.first; --j) { if (!a[j]) continue; if (lead[j] < 0) { const Zp u = Zp(1) / a[j]; vector<Zp> b(a.begin(), a.begin() + j + 1); for (auto& x : b) x = x * u; lead[j] = (int)piv.size(); piv.push_back(std::move(b)); ++c[r.first]; --c[val[cols[j]]]; break; }
        const Zp q = -a[j]; const vector<Zp>& b = piv[lead[j]]; for (int i = 0; i <= j; ++i) addmul_(a[i], q, b[i]); }
    }
    vector<pair<double, int>> o; int z = 0; for (auto& x : c) if (x.second) o.push_back({x.first, z += x.second}); return o;
  }
  uint32_t sticky = 0;  // a small prime that showed torsion at the last value
  // With big numbers: try many small primes and the exact elimination in turns, with growing shares of work.  Torsion usually shows at
  // some small prime long before the exact way gets there; without torsion the numbers stay small and the exact way is quick
  int relative_big() {  // 0, 1, 2: not settled within the share of work (rel_limit)
    vector<pair<double, const Vec*>> rows; vector<int> cols; for (auto& c : core) rows.push_back({-1.0 / 0.0, &c.second}); for (auto& g : ghosts) rows.push_back({g.b, &g.v});
    std::stable_sort(rows.begin(), rows.end(), [](const pair<double, const Vec*>& a, const pair<double, const Vec*>& b) { return a.first < b.first; });
    for (auto& r : rows) for (auto& t : *r.second) cols.push_back(t.i); std::sort(cols.begin(), cols.end()); cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
    const auto ref = steps(2147483629u, rows, cols); if (sticky && steps(sticky, rows, cols) != ref) return true;
    sticky = 0; uint32_t q = 2; const int nt = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
    const long long limit = big_limit, start = big_work; long long share = 3000000;
    for (int batch = 24;; batch *= 4, share *= 8) {
      vector<uint32_t> ps; for (; (int)ps.size() < batch && q < 60000; q += 1 + (q > 2)) { bool ok = true; for (uint32_t d = 3; d * d <= q && ok; d += 2) ok = q % d; if (ok && (q == 2 || q % 2)) ps.push_back(q); }
      std::atomic<size_t> nx(0); std::atomic<uint32_t> hit(0);
      auto job = [&] { for (size_t i; !hit && (i = nx++) < ps.size();) if (steps(ps[i], rows, cols) != ref) hit = ps[i]; };
      vector<std::thread> th; if (batch > 24) for (int i = 1; i < nt; ++i) try { th.emplace_back(job); } catch (std::system_error&) { break; }
      job(); for (auto& t : th) t.join();
      if (hit) { sticky = hit; return 1; }
      const bool all = big_work + share >= limit || (rel_limit && big_work + share >= start + rel_limit); big_limit = std::min(limit, rel_limit ? std::min(big_work + share, start + rel_limit) : big_work + share);
      try { int z; try { z = relative_<ll>(); } catch (Overflow&) { z = relative_<Big>(); } big_limit = limit; return z; } catch (Timeout&) { big_limit = limit; if (big_work > limit) throw; if (all) return 2; }
    }
  }
  // phi for the witness: a functional mod wp that kills the relations and not x; none: x has become 0 (or divisible)
  bool renew() {
    const uint64_t p = wp; phi.clear(); vector<std::map<int, uint32_t>> piv; std::map<int, int> lead;  // rows reduced, leading column -> row, coefficient 1 there
    auto red = [&](std::map<int, uint32_t>& a) { for (auto it = a.end(); it != a.begin();) { --it; auto l = lead.find(it->first); if (l == lead.end()) return it->first; const uint64_t q = p - it->second; const int c = it->first;
      for (auto& t : piv[l->second]) { auto z = a.find(t.first); if (z == a.end()) a.emplace(t.first, (uint32_t)(q * t.second % p)); else z->second = (uint32_t)((z->second + q * t.second) % p); }
      for (auto z = a.begin(); z != a.end();) z = z->second ? std::next(z) : a.erase(z);
      it = a.upper_bound(c); } return -1; };
    auto put = [&](const Vec& v) { std::map<int, uint32_t> a; for (auto& t : v) if (val[t.i] > cut) { const uint32_t z = mod_(t.c, wp); if (z) a.emplace(t.i, z); } const int l = red(a); if (l < 0) return;
      uint64_t x = a[l], inv = 1, e = p - 2; for (; e; e >>= 1, x = x * x % p) if (e & 1) inv = inv * x % p;
      for (auto& t : a) t.second = (uint32_t)(t.second * inv % p); lead[l] = (int)piv.size(); piv.push_back(std::move(a)); };
    for (auto& c : core) put(c.second);
    for (auto& g : ghosts) if (g.b <= cut) put(g.v);
    std::map<int, uint32_t> x = wx; const int l = red(x); if (l < 0) { wp = 0; return false; }
    // phi = 1 at column l, 0 at the other free columns; pivots from the oldest lead up: phi(lead) = -sum of the rest
    phi[l] = 1; for (auto& q : lead) { uint64_t z = 0; for (auto& t : piv[q.second]) if (t.first != q.first) { auto it = phi.find(t.first); if (it != phi.end()) z = (z + (uint64_t)t.second * it->second) % p; } if (z) phi[q.first] = (uint32_t)(p - z); }
    return phi_ok = true;
  }
  void relative(bool sure) {
    if (sure) { rel = 1; return; }
    if (core.empty() && ghosts.empty()) { wp = 0; rel = 0; return; }
    if (wp && (phi_ok || renew())) { rel = 1; return; }
    size_t nz = 0; for (auto& g : ghosts) nz += g.v.size();
    if (nz < 300) try { rel = relative_<ll>(); return; } catch (Overflow&) {}
    rel = relative_big();
  }
  // the torsion now, and where the previous generators went
  // class of a (k+1)-simplex: faces in order, signs + - + ...
  int cell(const int* face, int cnt, double w, vector<Bar>* bars, int k) {
    int nz = 0; for (int i = 0; i < cnt; ++i) nz += !ann[face[i]].empty();
    if (!nz) return 0;
    if (nz == 2) {  // very common: two equal annotations that cancel
      int p1 = -1, p2 = -1; for (int i = 0; i < cnt; ++i) if (!ann[face[i]].empty()) { if (p1 < 0) p1 = i; else p2 = i; }
      const Vec &A = ann[face[p1]], &B = ann[face[p2]];
      if (A.size() == B.size()) { const I s = ((p1 ^ p2) & 1) ? 1 : -1; size_t q = 0; while (q < A.size() && A[q].i == B[q].i && A[q].c == s * B[q].c) ++q; if (q == A.size()) return 0; }
    }
    y0.clear(); bool first = true;
    for (int i = 0; i < cnt; ++i) { const Vec& A = ann[face[i]]; if (A.empty()) continue; if (first) { y0 = A; if (i & 1) for (auto& q : y0) q.c = -q.c; first = false; } else addto(y0, i & 1 ? I(-1) : I(1), A, t0); }
    return y0.empty() ? 0 : insert(y0, w, bars, k);
  }
  void leftover(int k, Result& R) { for (size_t i = 0; i < val.size(); ++i) if (!dead[i]) R.bars.push_back({k, val[i], 1.0 / 0.0}); }
  template <class S> void finish(int k, double w, S& sure, Result& R) {  // all simplices of value w are in
    if (!dirty && !gdirty) return;
    const int was = rel; vector<std::string> ds, mp; bool same = !dirty;
    if (dirty) { torsion(ds, mp); same = ds == last; }
    dirty = gdirty = false;
    if (same) for (size_t i = 0, r = ds.size(); i < r * r && same; ++i) same = mp[i] == (i % (r + 1) ? "0" : "1");
    if (!same) last = ds;
    relative(!last.empty() || sure(k, w));
    if (same && was == rel) return;
    if (same) { ds = last; mp.clear(); for (size_t i = 0, r = ds.size(); i < r * r; ++i) mp.push_back(i % (r + 1) ? "0" : "1"); }
    R.ev.push_back({k, w, rel, ds, mp});
  }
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
};
// edges must be sorted by value; degrees 1..p
template <class Level> static void sweep(int n, int M, const int* U, const int* V, const double* W, int p, long long max_simplices, bool want_bars, Result& R, vector<Level>& L, const vector<vector<pair<double, double>>>* known) {
  if (p > 6 || n >= (1 << 21) || M > max_simplices) throw TooBig();  // limits of the supported face encodings
  // known[k]: disjoint intervals, in order, on which relative torsion in degree k is already certain
  R = Result();
  vector<size_t> kn(p + 1, 0); auto sure = [&](int k, double w) { if (!known) return false; auto& K = (*known)[k]; while (kn[k] < K.size() && K[kn[k]].second <= w) ++kn[k]; return kn[k] < K.size() && K[kn[k]].first <= w; }; vector<Hash> H(p + 1);  // H[k]: k-simplices, k >= 2 (edges: through the adjacency lists)
  vector<vector<pair<int, int>>> adj(n);           // (neighbour, edge), sorted by neighbour
  vector<int> uf(n); for (int i = 0; i < n; ++i) uf[i] = i;
  auto find = [&](int x) { while (uf[x] != x) x = uf[x] = uf[uf[x]]; return x; };
  vector<int> lk, ea, eb; vector<vector<int>> ladj;
  struct Cl { int v[8]; }; vector<Cl> cur, nxt;
  auto short_key = [](const int* v, int m, int skip) { u128 k = 0; for (int i = 0; i < m; ++i) if (i != skip) k = (k << 21) | (u128)(v[i] + 1); return k; };
  auto key = [&](const int* v, int m, int skip) -> u128 {
    if (m - (skip >= 0) <= 6) return short_key(v, m, skip);
    // A 6-simplex has SEVEN vertices. 7 * 21 would discard 19 high bits.
    // For small labels use zero-based 18-bit fields (126 bits total).
    if (n <= (1 << 18)) {
      u128 bits = 0;
      for (int i = 0; i < m; ++i) if (i != skip) bits = (bits << 18) | (u128)v[i];
      return bits;
    }
    // The first and last six vertices identify two already indexed 5-faces.
    // Their union determines the 6-simplex, and face indices are nonnegative ints.
    int w[7], j = 0;
    for (int i = 0; i < m; ++i) if (i != skip) w[j++] = v[i];
    const int a = H[5].get(short_key(w,     6, -1));
    const int b = H[5].get(short_key(w + 1, 6, -1));
    return ((u128)(uint32_t)a << 32) | (uint32_t)b;
  };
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
    // Enforce the cap before allocating a whole layer, including the edges
    // that remain to be visited. Both Z and Q reject a partial barcode.
    const long long left = max_simplices - R.simplices - (M - e - 1);
    if (m > left) throw TooBig();
    vector<Bar>* bars = want_bars ? &R.bars : nullptr;
    // triangles
    cur.clear();
    for (int i = 0; i < m; ++i) {
      int v[3] = {a, b, lk[i]}; int f[3];  // boundary of the sorted triangle: d0 = (v1 v2), d1 = (v0 v2), d2 = (v0 v1)
      const int c = lk[i];
      if (c > b) { f[0] = eb[i]; f[1] = ea[i]; f[2] = e; } else if (c > a) { f[0] = eb[i]; f[1] = e; f[2] = ea[i]; v[1] = c; v[2] = b; } else { f[0] = e; f[1] = eb[i]; f[2] = ea[i]; v[0] = c; v[1] = a; v[2] = b; }
      const int dir = L[1].cell(f, 3, w, bars, 1); ++R.simplices;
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
        const long long remaining = max_simplices - R.simplices - (M - e - 1);
        for (const auto& c : cur) for (int j : ladj[c.v[sz - 2]]) {
          bool ok = true;
          for (int q = 0; q + 2 < sz && ok; ++q)
            ok = std::binary_search(ladj[c.v[q]].begin(), ladj[c.v[q]].end(), j);
          if (!ok) continue;
          if (static_cast<long long>(nxt.size()) >= remaining) throw TooBig();
          Cl d = c;
          d.v[sz - 1] = j;
          nxt.push_back(d);
        }
        for (auto& c : nxt) {
          int v[10], f[10], cnt = 0; bool ia = false, ib = false;
          for (int q = 0; q < sz; ++q) { const int x = lk[c.v[q]]; if (!ia && a < x) { v[cnt++] = a; ia = true; } if (!ib && b < x) { v[cnt++] = b; ib = true; } v[cnt++] = x; }
          if (!ia) v[cnt++] = a;
          if (!ib) v[cnt++] = b;
          for (int q = 0; q < cnt; ++q) f[q] = H[sz].get(key(v, cnt, q));
          const int dir = L[sz].cell(f, cnt, w, bars, sz); ++R.simplices;
          if (sz < p) { const int id = L[sz + 1].add(dir, w); H[sz + 1].put(key(v, cnt, -1), id); }
        }
        if (R.simplices > max_simplices) throw TooBig();
        cur.swap(nxt); if (cur.empty()) break;
      }
    }
    auto ins = [&](int x, int z) { auto& A = adj[x]; A.insert(std::lower_bound(A.begin(), A.end(), std::make_pair(z, -1)), {z, e}); };
    ins(a, b); ins(b, a);
    if (e + 1 == M || W[e + 1] > w)
      for (int k = 1; k <= p; ++k) L[k].finish(k, w, sure, R);
  }
  if (want_bars) for (int k = 1; k <= p; ++k) L[k].leftover(k, R);
}
// Ordinary persistence over F_2 or F_3, for the pairs only: annotations as bit planes (value 1 in the first, 2 in the second), kept both
// by simplex (rows) and by coordinate (columns).  Coordinates stay in order of age; the eliminated ones are squeezed out now and then
template <int P> struct Bits {
  typedef uint64_t W; static const int K = P - 1; static_assert(P == 2 || P == 3, "");
  vector<Pair> pairs; vector<double> val; vector<vector<W>> col; vector<char> dead; vector<W> row, y; size_t w = 4, n = 0, gone = 0;  // w: words of a plane of a row
  static void addv(W* a, const W* b, size_t m, bool neg) {  // a += b or a -= b; planes m apart
    if (P == 2) { for (size_t i = 0; i < m; ++i) a[i] ^= b[i]; return; }
    const W *b0 = neg ? b + m : b, *b1 = neg ? b : b + m; W* a1 = a + m;
    for (size_t i = 0; i < m; ++i) { const W t = (a[i] | b1[i]) ^ (a1[i] | b0[i]), z = (a1[i] | b1[i]) ^ t; a1[i] = (a[i] | b0[i]) ^ t; a[i] = z; }
  }
  void pack() {  // make room for more coordinates
    size_t m = 0; for (size_t c = 0; c < val.size(); ++c) if (!dead[c]) { if (m != c) { val[m] = val[c]; col[m].swap(col[c]); } ++m; }
    val.resize(m); col.resize(m); dead.assign(m, 0); gone = 0; while (w * 64 < 2 * m) w *= 2;
    if ((double)n * w * K * 8 > 1.5e9) throw TooBig();
    row.assign((n + n / 2 + 64) * w * K, 0);
    for (size_t c = 0; c < m; ++c) { const size_t h = col[c].size() / K; for (int k = 0; k < K; ++k) for (size_t i = 0; i < h; ++i) for (W x = col[c][k * h + i]; x; x &= x - 1) row[((i * 64 + __builtin_ctzll(x)) * K + k) * w + c / 64] |= (W)1 << (c % 64); }
  }
  static void grow(vector<W>& c, size_t h) { const size_t o = c.size() / K; if (h <= o) return; c.resize(h * K, 0); if (K == 2) for (size_t i = o; i-- > 0;) { c[h + i] = c[o + i]; c[o + i] = 0; } }
  int add(int rank, double v) {
    const size_t s = n++; if (n * w * K > row.size()) { if ((double)n * w * K * 8 > 1.5e9) throw TooBig(); row.resize((n + n / 2 + 64) * w * K, 0); }
    if (rank != 1) {
      if (val.size() == w * 64) pack();
      const size_t c = val.size(); val.push_back(v); dead.push_back(0); col.emplace_back(); grow(col[c], s / 64 + 1 + s / 512); col[c][s / 64] |= (W)1 << (s % 64); row[s * w * K + c / 64] |= (W)1 << (c % 64);
    }
    return (int)s;
  }
  int cell(const int* face, int cnt, double d, vector<Bar>*, int) {
    y.assign(w * K, 0); for (int i = 0; i < cnt; ++i) addv(y.data(), &row[(size_t)face[i] * w * K], w, i & 1);
    size_t t = w; while (t > 0 && !(y[t - 1] | y[(K - 1) * w + t - 1])) --t;
    if (!t) return 0;
    const size_t i = (t - 1) * 64 + 63 - __builtin_clzll(y[t - 1] | y[(K - 1) * w + t - 1]); const bool two = !(y[i / 64] >> (i % 64) & 1);  // y_i = 2
    pairs.push_back({val[i], d}); vector<W> ci; ci.swap(col[i]); dead[i] = 1; ++gone; const size_t h = ci.size() / K;
    // e_i = -y_i^-1 (y - y_i e_i): a row with q at i gets -q / y_i times y, a column j gets -y_j / y_i times column i
    for (int k = 0; k < K; ++k) for (size_t b = 0; b < h; ++b) for (W x = ci[k * h + b]; x; x &= x - 1) addv(&row[(b * 64 + __builtin_ctzll(x)) * w * K], y.data(), w, (k == 1) == two);
    for (int k = 0; k < K; ++k) for (size_t b = 0; b < t; ++b) for (W x = y[k * w + b]; x; x &= x - 1) { const size_t j = b * 64 + __builtin_ctzll(x); if (j == i) continue; vector<W>& c = col[j]; grow(c, h); add_col(c, ci, h, (k == 1) == two); }
    return 1;
  }
  static void add_col(vector<W>& c, const vector<W>& b, size_t h, bool neg) {  // c may be longer than b
    if (P == 2) { for (size_t i = 0; i < h; ++i) c[i] ^= b[i]; return; }
    const size_t m = c.size() / 2; const W *b0 = neg ? &b[h] : &b[0], *b1 = neg ? &b[0] : &b[h]; W *a = &c[0], *a1 = &c[m];
    for (size_t i = 0; i < h; ++i) { const W t = (a[i] | b1[i]) ^ (a1[i] | b0[i]), z = (a1[i] | b1[i]) ^ t; a1[i] = (a[i] | b0[i]) ^ t; a[i] = z; }
  }
  void leftover(int, Result&) {}
  template <class S> void finish(int, double, S&, Result&) {}
};
// Where the persistence pairs over two fields differ, some H_k(K_t, K_s; Z) has torsion: its rank is the number of pairs with b > s, d <= t.
// Small primes find nearly all of relative torsion this way, at the price of ordinary persistence
static void differ(vector<Pair> a, vector<Pair> b, vector<pair<double, double>>& out) {
  auto lt = [](const Pair& x, const Pair& y) { return x.d < y.d; }; std::sort(a.begin(), a.end(), lt); std::sort(b.begin(), b.end(), lt);
  std::map<double, int> c; size_t i = 0, j = 0; double from = 0; bool on = false;
  while (i < a.size() || j < b.size()) {
    const double d = std::min(i < a.size() ? a[i].d : 1.0 / 0.0, j < b.size() ? b[j].d : 1.0 / 0.0);
    for (; i < a.size() && a[i].d == d; ++i) if (!++c[a[i].b]) c.erase(a[i].b);
    for (; j < b.size() && b[j].d == d; ++j) if (!--c[b[j].b]) c.erase(b[j].b);
    if (!c.empty() && !on) { on = true; from = d; } else if (c.empty() && on) { on = false; out.push_back({from, d}); }
  }
  if (on) out.push_back({from, 1.0 / 0.0});
}
static void unite(vector<pair<double, double>>& v) { std::sort(v.begin(), v.end()); size_t z = 0; for (auto& x : v) if (z && x.first <= v[z - 1].second) v[z - 1].second = std::max(v[z - 1].second, x.second); else v[z++] = x; v.resize(z); }
// Returns 0: done, 2: stopped at R.reached (budget spent).  Attempts: 0 relations in filtration order with int64; 1 the same with Big;
// 2, 3: any unit pivot with int64 / Big.  1 is only for bars and tests: numbers grow faster there.  budget: word operations on big
// numbers, 0: no limit.  only: a single attempt (tests); nofield: without the fields (tests)
static int run(int n, int M, const int* U, const int* V, const double* W, int p, long long mx, bool bars, long long budget, Result& R, int only = -1, bool nofield = false) {
  vector<vector<pair<double, double>>> known(p + 1); bool have = nofield;
  for (int a = 0; a < 4; ++a) {
    if (only >= 0 ? a != only : a == 1 && !bars) continue;
    if (a >= 2 && !have) {
      have = true; vector<Bits<2>> x(p + 1); vector<Bits<3>> y(p + 1); bool ok[2] = {false, false};  // too big for bit planes: do without
      auto two = [&] { try { Result X; sweep(n, M, U, V, W, p, mx, false, X, x, nullptr); ok[0] = true; } catch (...) {} };
      auto three = [&] { try { Result X; sweep(n, M, U, V, W, p, mx, false, X, y, nullptr); ok[1] = true; } catch (...) {} };
      try { std::thread t(two); three(); t.join(); } catch (std::system_error&) { two(); three(); }
      if (ok[0] && ok[1]) for (int k = 1; k <= p; ++k) differ(x[k].pairs, y[k].pairs, known[k]);
      for (auto& v : known) unite(v);
    }
    big_work = 0; big_limit = budget > 0 ? budget : 1LL << 62;
    try {
      if (a & 1) { vector<Core<Big>::Level> L(p + 1); for (auto& X : L) X.any_unit = a >= 2; sweep(n, M, U, V, W, p, mx, bars && a < 2, R, L, &known); }
      else { vector<Core<ll>::Level> L(p + 1); for (auto& X : L) X.any_unit = a >= 2; sweep(n, M, U, V, W, p, mx, bars && a < 2, R, L, &known); }
      return 0;
    } catch (Overflow&) {} catch (Timeout&) { return 2; }
  }
  return 2;
}
// The wrapper has already checked for duplicate unordered edges.
static bool valid_edges(int n, int m, const int* u, const int* v, const double* w, int k, ll cap) {
  if (n < 0 || n >= (1 << 21) || m < 0 || (m && (!u || !v || !w)) ||
      k < 1 || k > 6 || cap < 0 || cap > INT_MAX) return false;
  for (int i = 0; i < m; ++i) {
    if (u[i] < 0 || u[i] >= n || v[i] < 0 || v[i] >= n || u[i] == v[i] ||
        !std::isfinite(w[i]) || w[i] < 0 || (i && w[i] < w[i-1])) return false;
  }
  return true;
}
}  // namespace ztor


extern "C" {
// edges sorted by value.  Returns a text (free it with het_ztor_free), one line each:
// budget: work on big numbers in all, hard: for one question about relative torsion (0: no limit).
//   "M mode reached simplices" (mode 0 done, 2 stopped at reached, 3: more than max_simplices simplices, 4: out of memory)
//   "E dim t rel r d1 ... dr m11 m12 ..."   from the value t on the torsion of H_dim is Z/d1 + ... + Z/dr (invariant factors); the matrix
//        (r rows, one column for each summand of the previous E line of this dim) is the map from the previous group;
//        rel 1: some H_dim(K_t, K_s; Z), s < t, has torsion; 2: could not tell
char* het_ztor(int n, int M, const int* u, const int* v, const double* w, int p, long long max_simplices, long long budget, long long hard) noexcept try {
  if (!ztor::valid_edges(n, M, u, v, w, p, max_simplices) || budget < 0 || hard < 0)
    return nullptr;
  std::string o; ztor::Result R; int mode; ztor::rel_limit = hard;
  for (int e = 1; e < M; ++e) if (!(w[e - 1] <= w[e])) return nullptr;  // not sorted
  try { mode = ztor::run(n, M, u, v, w, p, max_simplices, false, budget, R); } catch (ztor::TooBig&) { mode = 3; } catch (std::bad_alloc&) { mode = 4; }
  char b[96];
  snprintf(b, sizeof b, "M %d %.17g %lld\n", mode, R.reached, R.simplices); o += b;
  if (mode < 3) for (auto& e : R.ev) { snprintf(b, sizeof b, "E %d %.17g %d %d", e.dim, e.t, (int)e.rel, (int)e.tor.size()); o += b; for (auto* q : {&e.tor, &e.map}) for (auto& d : *q) { o += ' '; o += d; } o += '\n'; }
  char* r = (char*)malloc(o.size() + 1); if (r) memcpy(r, o.c_str(), o.size() + 1);
  return r;
} catch (...) { return nullptr; }
void het_ztor_free(char* p) { free(p); }
}
// Rational persistence shares the birth-ordered annotation sweep. It does not
// need the Smith forms at the end of a level. Never fall back to arbitrary
// unit pivots here; those are valid for torsion but may lose rational bar ages.
namespace ztor {
template<class I> struct RationalLevel : Core<I>::Level {
  template<class S> void finish(int, double, S&, Result&) { this->dirty = this->gdirty = false; }
};
template<class I> static void rational(int n, int m, const int* u, const int* v, const double* w,
                                      int k, ll limit, Result& r) {
  big_work = 0;
  big_limit = 1LL << 62;
  vector<RationalLevel<I>> levels(k + 1);
  sweep(n, m, u, v, w, k, limit, true, r, levels, nullptr);
}
} // namespace ztor

// Release the returned buffer with het_ztor_free, just like het_ztor.
extern "C" char* het_rational(int n, int m, const int* u, const int* v, const double* w,
                              int k, long long limit) noexcept {
  if (!ztor::valid_edges(n, m, u, v, w, k, limit))
    return nullptr;
  try {
    ztor::Result r;
    int mode = 0;
    try {
      try { ztor::rational<ztor::ll>(n, m, u, v, w, k, limit, r); }
      catch (ztor::Overflow&) { ztor::rational<ztor::Big>(n, m, u, v, w, k, limit, r); }
    } catch (ztor::TooBig&) { mode = 3; }
      catch (ztor::Timeout&) { mode = 2; }
      catch (ztor::Overflow&) { mode = 5; }
    char line[128];
    snprintf(line, sizeof line, "M %d %lld\n", mode, r.simplices);
    std::string text(line);
    if (!mode) for (const auto& b : r.bars) {
      snprintf(line, sizeof line, "B %d %.17g %.17g\n", b.dim, b.b, b.d);
      text += line;
    }
    char* out = static_cast<char*>(malloc(text.size() + 1));
    if (out) memcpy(out, text.c_str(), text.size() + 1);
    return out;
  } catch (...) { return nullptr; }
}

#ifdef ZTOR_MAIN  // stdin: n M p, then u v w.  argv: b (bars), only, budget
int main(int argc, char** argv) {
  int n, M, p; if (scanf("%d %d %d", &n, &M, &p) != 3) return 1;
  std::vector<int> u(M), v(M); std::vector<double> w(M); for (int i = 0; i < M; ++i) if (scanf("%d %d %lf", &u[i], &v[i], &w[i]) != 3) return 1;
  std::vector<int> o(M); for (int i = 0; i < M; ++i) o[i] = i; std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return w[a] < w[b]; });
  std::vector<int> U(M), V(M); std::vector<double> W(M); for (int i = 0; i < M; ++i) { U[i] = u[o[i]]; V[i] = v[o[i]]; W[i] = w[o[i]]; }
  ztor::Result R; int mode = 3;
  try { mode = ztor::run(n, M, U.data(), V.data(), W.data(), p, 1LL << 60, argc > 1 && argv[1][0] == 'b', argc > 3 ? atoll(argv[3]) : 0, R, argc > 2 ? atoi(argv[2]) : -1, argc > 4); } catch (ztor::TooBig&) {}
  for (auto& e : R.ev) { printf("E %d %.17g %d %d", e.dim, e.t, (int)e.rel, (int)e.tor.size()); for (auto* q : {&e.tor, &e.map}) for (auto& d : *q) printf(" %s", d.c_str()); puts(""); }
  for (auto& b : R.bars) printf("B%d %.17g %.17g\n", b.dim, b.b, b.d);
  printf("M %d %.17g %lld work %lld\n", mode, R.reached, R.simplices, ztor::big_work);
}
#endif
