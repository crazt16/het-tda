// Optional pre-enumeration stop for a validated simple filtered graph (all vertices at 0).
// No eigenvalues are required. All tests apply to every coefficient ring.
// Build: g++ -std=c++17 -O3 -shared -fPIC stop_fast.cpp -o libhetcyc.so
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <limits>
#include <vector>
#include <numeric>

namespace {
using Word = uint64_t;
using std::vector;
constexpr double infinity=std::numeric_limits<double>::infinity();
struct Verdict {
    double radius;
    int kind;        // 0 none, 1 cone, 2 degree, 3 star cluster
    int size;
    int anchors[64];
    int probes;
};
struct Planner {
    int n,M,m,effort,B;
    const int *u,*v;
    const double *w;
    vector<Word> C;
    vector<int> d,order;
    Verdict &out;
    int budget=0;

    Planner(int nn,int e,const int *x,const int *y,const double *a,int k,int tries,Verdict &o):
        n(nn),M(e),m(k+1),effort(tries),B((n+63)/64),u(x),v(y),w(a),d(n),out(o) {}

    Word* row(int x) { return C.data()+size_t(x)*B; }
    bool clash(int x,int y) {
        Word *a=row(x),*b=row(y);
        for (int i=0;i<B;i++) if (a[i]&b[i]) return true;
        return false;
    }
    bool pack(const vector<int> &a,int need,int space,int *chosen) {
        if ((int)a.size()<need || budget<=0) return false;
        int smallest=0;
        for (int i=0;i<need;i++) smallest+=d[a[i]]+1;
        if (smallest>space) return false;
        if (need==1) { *chosen=a.front(); return true; }
        vector<int> child;
        for (int j=0;j+need<=(int)a.size();j++) {
            int x=a[j];
            if (--budget<0 || (d[x]+1)*need>space) break;
            child.clear();
            for (int h=j+1;h<(int)a.size();h++) if (!clash(x,a[h])) child.push_back(a[h]);
            if (pack(child,need-1,space-d[x]-1,chosen+1)) {
                *chosen=x;
                return true;
            }
        }
        return false;
    }
    // Larger cliques: each vertex may miss floor((size-1)/(k+1)) anchors.
    bool larger(int *ans,int &count) {
        if (n<2*m+1) return false;
        vector<int> missed(n);
        vector<Word> ban(B);
        for (int j=0;j<effort && j<n;j++) {
            std::fill(missed.begin(),missed.end(),0);
            std::fill(ban.begin(),ban.end(),0);
            count=0;
            int worst=0;
            for (int h=-1;h<n;h++) {
                int x=order[h<0?j:h];
                if ((ban[x/64]>>(x%64))&1) continue;
                ans[count++]=x;
                Word *r=row(x);
                for (int b=0;b<B;b++) {
                    Word mask=r[b];
                    ban[b]|=mask;
                    if (b==x/64) mask&=~(Word(1)<<(x%64));
                    for (;mask;mask&=mask-1) {
                        const int y=b*64+__builtin_ctzll(mask);
                        worst=std::max(worst,++missed[y]);
                    }
                }
                if (worst*m<count) return true;
                if (count==8*m+1) break;
            }
        }
        return false;
    }
    bool probe(double t) {
        ++out.probes;
        // C[x] is the closed neighborhood of x in the complement at t.
        C.assign(size_t(n)*B,~Word(0));
        if (n%64) for (int i=0;i<n;i++) row(i)[B-1]=(Word(1)<<(n%64))-1;
        for (int j=0;j<M;j++) if (w[j]<=t) {
            int x=u[j],y=v[j];
            row(x)[y/64]&=~(Word(1)<<(y%64));
            row(y)[x/64]&=~(Word(1)<<(x%64));
        }
        int low=n;
        for (int x=0;x<n;x++) {
            Word *r=row(x);
            int deg=-1;
            for (int j=0;j<B;j++) deg+=__builtin_popcountll(r[j]);
            low=std::min(low,d[x]=deg);
        }
        if (low*m>=n) return false;
        order.resize(n);
        std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int a,int b){ return d[a]!=d[b]?d[a]<d[b]:a<b; });
        int mass=0;
        for (int i=0;i<2*m && i<n;i++) mass+=d[order[n-1-i]];
        if (mass<n) {
            out.radius=t; out.kind=2; out.size=0;
            return true;
        }
        int picked[64],len=m+1;
        budget=64*effort;
        if (!pack(order,len,n,picked) && !larger(picked,len)) return false;
        std::copy_n(picked,len,out.anchors);
        out.size=len; out.kind=3; out.radius=t;
        return true;
    }
    void search(int dense_limit) {
        vector<double> last(n,0.);
        for (int j=0;j<M;j++) {
            int x=u[j],y=v[j];
            d[x]++; d[y]++;
            last[x]=std::max(last[x],w[j]);
            last[y]=std::max(last[y],w[j]);
        }
        for (int x=0;x<n;x++) if (d[x]==n-1 && last[x]<out.radius) {
            out.radius=last[x]; out.kind=1; out.size=1; out.anchors[0]=x;
        }
        if (n>dense_limit || n<m+1 || out.radius==0) return;
        if ((n-1-*std::max_element(d.begin(),d.end()))*m>=n) return;
        // The last group below the cone is the most promising time. A miss may
        // forgo an earlier opportunity; a successful witness is always sound.
        double top=-1.;
        for (int i=0;i<M;i++) if (w[i]<out.radius) top=std::max(top,w[i]);
        if (top<0 || !probe(top)) return;
        vector<double> times;
        times.reserve(M);
        for (int i=0;i<M;i++) if (w[i]<out.radius) times.push_back(w[i]);
        // Median selection, discarding a full group of tied weights each time.
        // Limit the expensive dense probes. This never weakens a certificate.
        auto left=times.begin(),right=times.end();
        int tries=n>1024?8:n>256?12:24;
        while (left<right && tries-->0) {
            auto mid=left+(right-left)/2;
            std::nth_element(left,mid,right);
            double time=*mid;
            if (probe(time))
                right=std::partition(left,mid,[&](double a){return a<time;});
            else
                left=std::partition(mid+1,right,[&](double a){return a<=time;});
        }
    }
};
} // namespace

// Preconditions checked by Python: unordered edge uniqueness, endpoints, finite times.
extern "C" int het_stop(int n,int M,const int *u,const int *v,const double *w,
                        int k,int dense_limit,int effort,Verdict *out) noexcept {
    if (!out || k<1 || k>6 || n<2 || n>=(1<<21) || M<0 || (M && (!u || !v || !w))
        || dense_limit<0 || dense_limit>8192 || effort<1 || effort>64) return 1;
    *out={};
    out->radius=infinity;
    try {
        Planner p(n,M,u,v,w,k,effort,*out);
        p.search(dense_limit);
        return 0;
    } catch (...) { return 2; }
}
