// H1 대표 사이클: (다듬은) flag 필트레이션에서 삼각형 경계 행렬을 표준 방식으로 축약한다 (F2).
// 막대 (b, d)의 죽음 삼각형의 축약된 열은 b에서 태어나 d에서 죽는 사이클이다 (정확한 대표).  그보다 보기 좋은
// 후보(birth 변을 지나는 가장 짧은 닫힌 길)가 같은 조건(b에서 태어나 d에서 죽음)을 만족하면 그쪽을 돌려준다.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <vector>

using std::vector;

namespace {
struct UF {
  vector<int> p;
  explicit UF(int n) : p(n) { std::iota(p.begin(), p.end(), 0); }
  int find(int x) { while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; } return x; }
  bool unite(int a, int b) { a = find(a); b = find(b); if (a == b) return false; p[a] = b; return true; }
};

// a ^= b (정렬된 변 번호 목록)
void xor_into(vector<int>& a, const vector<int>& b, vector<int>& tmp) {
  tmp.clear();
  size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    if (a[i] < b[j]) tmp.push_back(a[i++]);
    else if (a[i] > b[j]) tmp.push_back(b[j++]);
    else { ++i; ++j; }
  }
  while (i < a.size()) tmp.push_back(a[i++]);
  while (j < b.size()) tmp.push_back(b[j++]);
  a.swap(tmp);
}
}  // namespace

extern "C" {

// n 꼭짓점, M 변 (u[k], v[k], w[k]); 막대 (b, d) (d = inf: 죽지 않는 막대).
// out_edges: 사이클의 변 (입력 번호), out_path: status 1일 때 닫힌 길의 꼭짓점 순서 (길이 *out_n).
// 반환 status: 1 = 가장 짧은 닫힌 길 (b에서 태어나 d에서 죽음이 확인됨), 2 = 축약된 열 (정확하지만 길 하나가 아닐 수 있음),
//              0 = 막대를 찾지 못함, -1 = 너무 큼 (max_entries 초과)
int het_h1_rep(int n, int M, const int* u, const int* v, const double* w, double b, double d, long long max_entries,
               int* out_edges, int* out_path, int* out_n) {
  *out_n = 0;
  vector<int> ord(M);
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return w[x] < w[y]; });
  // 변의 순위 = 필트레이션 순서
  vector<int> eu(M), ev(M);
  vector<double> ew(M);
  for (int r = 0; r < M; ++r) { eu[r] = u[ord[r]]; ev[r] = v[ord[r]]; ew[r] = w[ord[r]]; }
  // 인접 목록 (이웃, 변 순위), 이웃 번호순
  vector<int> off(n + 1, 0);
  for (int r = 0; r < M; ++r) { ++off[eu[r] + 1]; ++off[ev[r] + 1]; }
  for (int i = 0; i < n; ++i) off[i + 1] += off[i];
  vector<int> nb(2 * (size_t)M), ne(2 * (size_t)M), fill(off.begin(), off.end() - 1);
  for (int r = 0; r < M; ++r) {
    nb[fill[eu[r]]] = ev[r]; ne[fill[eu[r]]++] = r;
    nb[fill[ev[r]]] = eu[r]; ne[fill[ev[r]]++] = r;
  }
  for (int x = 0; x < n; ++x) {
    const int lo = off[x], hi = off[x + 1];
    vector<std::pair<int, int>> t(hi - lo);
    for (int k = lo; k < hi; ++k) t[k - lo] = {nb[k], ne[k]};
    std::sort(t.begin(), t.end());
    for (int k = lo; k < hi; ++k) { nb[k] = t[k - lo].first; ne[k] = t[k - lo].second; }
  }
  // 양의 변 (닫힌 길을 만드는 변)
  vector<uint8_t> pos(M, 0);
  {
    UF uf(n);
    for (int r = 0; r < M; ++r) pos[r] = !uf.unite(eu[r], ev[r]);
  }
  const bool ess = std::isinf(d);
  // 삼각형을 가장 늦은 변의 순서로 축약
  vector<int> piv(M, -1);            // 변 순위 -> 열 번호
  vector<vector<int>> cols;          // 축약된 열 (0이 아닌 것만)
  vector<int> col_edge;              // 그 열의 삼각형의 가장 늦은 변
  vector<int> cur, tmp;
  long long entries = 0;
  for (int r = 0; r < M; ++r) {
    if (!ess && ew[r] > d) break;
    const int a = eu[r], c = ev[r];
    int i = off[a], j = off[c];
    const int ie = off[a + 1], je = off[c + 1];
    while (i < ie && j < je) {
      if (nb[i] < nb[j]) ++i;
      else if (nb[i] > nb[j]) ++j;
      else {
        const int e1 = ne[i], e2 = ne[j];
        ++i; ++j;
        if (e1 > r || e2 > r) continue;  // 이 삼각형의 가장 늦은 변이 r이 아님
        cur.clear();
        cur.push_back(std::min(e1, e2)); cur.push_back(std::max(e1, e2)); cur.push_back(r);
        while (!cur.empty() && piv[cur.back()] >= 0) xor_into(cur, cols[piv[cur.back()]], tmp);
        if (cur.empty()) continue;
        piv[cur.back()] = (int)cols.size();
        entries += (long long)cur.size();
        cols.push_back(cur);
        col_edge.push_back(r);
        if (entries > max_entries) return -1;
      }
    }
  }
  // 목표 변
  int target = -1, tcol = -1;
  if (ess) {
    for (int r = 0; r < M && target < 0; ++r)
      if (ew[r] == b && pos[r] && piv[r] < 0) target = r;
  } else {
    for (int r = 0; r < M && target < 0; ++r)
      if (ew[r] == b && piv[r] >= 0 && ew[col_edge[piv[r]]] == d) { target = r; tcol = piv[r]; }
  }
  if (target < 0) return 0;
  // target을 지나는 가장 짧은 닫힌 길: 더 이른 변들만으로 두 끝을 잇는 최단 경로 (길이 기준)
  vector<double> dist(n, std::numeric_limits<double>::infinity());
  vector<int> pe(n, -1);
  {
    typedef std::pair<double, int> Q;
    std::priority_queue<Q, vector<Q>, std::greater<Q>> pq;
    const int s = eu[target], t = ev[target];
    dist[s] = 0;
    pq.push({0.0, s});
    while (!pq.empty()) {
      const Q q = pq.top();
      pq.pop();
      const int x = q.second;
      if (q.first > dist[x]) continue;
      if (x == t) break;
      for (int k = off[x]; k < off[x + 1]; ++k) {
        if (ne[k] >= target) continue;
        const double nd = q.first + ew[ne[k]];
        if (nd < dist[nb[k]]) { dist[nb[k]] = nd; pe[nb[k]] = ne[k]; pq.push({nd, nb[k]}); }
      }
    }
  }
  vector<int> loop_e, loop_v;
  {
    int x = ev[target];
    loop_v.push_back(x);
    while (x != eu[target] && pe[x] >= 0) {
      const int e = pe[x];
      loop_e.push_back(e);
      x = eu[e] == x ? ev[e] : eu[e];
      loop_v.push_back(x);
    }
    loop_e.push_back(target);
  }
  bool loop_ok = loop_v.back() == eu[target];
  if (loop_ok && !ess) {
    // 닫힌 길이 d에서 죽는가: 죽음 열까지의 열들로 0으로 줄어드는가 (target의 피벗 열이 죽음 열이므로 그 전에는 죽지 않음)
    cur = loop_e;
    std::sort(cur.begin(), cur.end());
    while (!cur.empty() && piv[cur.back()] >= 0 && piv[cur.back()] <= tcol) xor_into(cur, cols[piv[cur.back()]], tmp);
    loop_ok = cur.empty();
  }
  if (loop_ok) {
    for (size_t k = 0; k < loop_e.size(); ++k) out_edges[k] = ord[loop_e[k]];
    for (size_t k = 0; k < loop_v.size(); ++k) out_path[k] = loop_v[k];
    *out_n = (int)loop_e.size();
    return 1;
  }
  if (ess) return 0;
  const vector<int>& R = cols[tcol];
  for (size_t k = 0; k < R.size(); ++k) out_edges[k] = ord[R[k]];
  *out_n = (int)R.size();
  return 2;
}

}  // extern "C"
