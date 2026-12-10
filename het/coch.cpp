// 코체인 엔진의 열 축약 (F2): cupbar.flagk.persistent_cohomology_k 의 차수 d 축약을 C++로.
// 열 = d-단체 (마지막부터), 행 = (d+1)-단체, 열의 내용 = 그 단체의 코면들 (정렬), pivot = 가장 이른 코면.
// 다른 열이 아직 갖지 않은 pivot으로 도착한 열은 그대로 두고 (기록 {k}), 겹치는 열만 힙으로 축약한다 (Ripser식:
// 같은 항은 힙 꼭대기에서 짝지어 지워진다). 결과: 열마다 pivot (-1: 0이 된 열, -2: 지운 열), pivot 열의 축약된 열,
// 지우지 않은 열마다 기록 V (축약에 쓴 열들, 정렬).
#include <algorithm>
#include <cstdint>
#include <functional>
#include <queue>
#include <unordered_map>
#include <vector>

using std::vector;
typedef long long i64;

namespace {
struct Coch {
  vector<i64> pivot;
  vector<i64> Rptr, Ridx;
  vector<i64> Vptr, Vidx;
};

void xor_sorted(vector<i64>& a, const i64* b, size_t nb, vector<i64>& tmp) {
  tmp.clear();
  size_t i = 0, j = 0;
  while (i < a.size() && j < nb) {
    if (a[i] < b[j]) tmp.push_back(a[i++]);
    else if (a[i] > b[j]) tmp.push_back(b[j++]);
    else { ++i; ++j; }
  }
  while (i < a.size()) tmp.push_back(a[i++]);
  while (j < nb) tmp.push_back(b[j++]);
  a.swap(tmp);
}

typedef std::priority_queue<i64, vector<i64>, std::greater<i64>> MinHeap;

// the smallest entry of odd multiplicity (removed), or -1
i64 pop_pivot(MinHeap& h) {
  while (!h.empty()) {
    i64 p = h.top();
    h.pop();
    if (!h.empty() && h.top() == p) { h.pop(); continue; }
    return p;
  }
  return -1;
}
}  // namespace

extern "C" {

// ncols d-단체, nrows (d+1)-단체; 열 k의 코면 = idx[ptr[k] .. ptr[k+1]) (정렬); cleared[k] != 0 이면 건너뜀.
void* coch_reduce(i64 ncols, i64 nrows, const i64* ptr, const i64* idx, const unsigned char* cleared) {
  Coch* c = new Coch();
  c->pivot.assign(ncols, -2);
  vector<i64> owner(nrows, -1);
  // reduced columns and records of the columns that needed work (few); the others: the input column and {k}
  std::unordered_map<i64, vector<i64>> Rcol, Vcol;
  vector<i64> tmp, rec;
  for (i64 k = ncols - 1; k >= 0; --k) {
    if (cleared && cleared[k]) continue;
    const i64* col = idx + ptr[k];
    i64 len = ptr[k + 1] - ptr[k];
    if (len && owner[col[0]] < 0) {        // free pivot on arrival
      owner[col[0]] = k;
      c->pivot[k] = col[0];
      continue;
    }
    MinHeap h;
    for (i64 i = 0; i < len; ++i) h.push(col[i]);
    rec.assign(1, k);
    i64 p = pop_pivot(h);
    while (p >= 0) {
      i64 o = owner[p];
      if (o < 0) break;
      auto ro = Rcol.find(o);
      if (ro != Rcol.end()) {
        const vector<i64>& r = ro->second;
        for (size_t i = 1; i < r.size(); ++i) h.push(r[i]);
      } else {
        const i64* r = idx + ptr[o];
        i64 rl = ptr[o + 1] - ptr[o];
        for (i64 i = 1; i < rl; ++i) h.push(r[i]);
      }
      auto vo = Vcol.find(o);
      if (vo != Vcol.end()) xor_sorted(rec, vo->second.data(), vo->second.size(), tmp);
      else { i64 one = o; xor_sorted(rec, &one, 1, tmp); }
      p = pop_pivot(h);
    }
    Vcol[k] = rec;
    if (p >= 0) {
      vector<i64> rest;
      rest.push_back(p);
      i64 q = pop_pivot(h);
      while (q >= 0) { rest.push_back(q); q = pop_pivot(h); }
      Rcol[k].swap(rest);
      owner[p] = k;
      c->pivot[k] = p;
    } else {
      c->pivot[k] = -1;
    }
  }
  // flatten
  c->Rptr.assign(ncols + 1, 0);
  c->Vptr.assign(ncols + 1, 0);
  for (i64 k = 0; k < ncols; ++k) {
    i64 rl = 0, vl = 0;
    auto rk = Rcol.find(k);
    auto vk = Vcol.find(k);
    if (c->pivot[k] >= 0) rl = rk != Rcol.end() ? (i64)rk->second.size() : (ptr[k + 1] - ptr[k]);
    if (c->pivot[k] != -2) vl = vk != Vcol.end() ? (i64)vk->second.size() : 1;
    c->Rptr[k + 1] = c->Rptr[k] + rl;
    c->Vptr[k + 1] = c->Vptr[k] + vl;
  }
  c->Ridx.resize(c->Rptr[ncols]);
  c->Vidx.resize(c->Vptr[ncols]);
  for (i64 k = 0; k < ncols; ++k) {
    if (c->pivot[k] >= 0) {
      auto rk = Rcol.find(k);
      if (rk != Rcol.end()) std::copy(rk->second.begin(), rk->second.end(), c->Ridx.begin() + c->Rptr[k]);
      else std::copy(idx + ptr[k], idx + ptr[k + 1], c->Ridx.begin() + c->Rptr[k]);
    }
    if (c->pivot[k] != -2) {
      auto vk = Vcol.find(k);
      if (vk != Vcol.end()) std::copy(vk->second.begin(), vk->second.end(), c->Vidx.begin() + c->Vptr[k]);
      else c->Vidx[c->Vptr[k]] = k;
    }
  }
  return c;
}

i64 coch_nnz(void* h, int which) {
  Coch* c = static_cast<Coch*>(h);
  return which == 0 ? (i64)c->Ridx.size() : (i64)c->Vidx.size();
}

void coch_fetch(void* h, i64* pivot, i64* Rptr, i64* Ridx, i64* Vptr, i64* Vidx) {
  Coch* c = static_cast<Coch*>(h);
  std::copy(c->pivot.begin(), c->pivot.end(), pivot);
  std::copy(c->Rptr.begin(), c->Rptr.end(), Rptr);
  std::copy(c->Ridx.begin(), c->Ridx.end(), Ridx);
  std::copy(c->Vptr.begin(), c->Vptr.end(), Vptr);
  std::copy(c->Vidx.begin(), c->Vidx.end(), Vidx);
}

void coch_free(void* h) { delete static_cast<Coch*>(h); }

}  // extern "C"
