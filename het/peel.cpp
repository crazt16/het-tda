// A single sequence of dominated-vertex deletions valid for every later threshold.
// D is a validated symmetric row-major distance matrix; missing edges are +infinity.
// This file is part of libhetcyc and does not call the homology engines.
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace {
using std::vector;
constexpr double infinity=std::numeric_limits<double>::infinity();

// For each ordered pair (u,v), u can absorb v at every s >= t precisely when
// D[u,x] <= max(t,D[v,x]) on all remaining coordinates. Watch the largest
// remaining obstruction D[u,x] > D[v,x]. A witness changes only if x is removed.
struct Sweep {
    int n,alive;
    const double *d;
    int *out_v,*out_u;
    double *out_t;
    vector<int> edges,first,next,head,link,ready;
    vector<unsigned char> live;
    double t=0;
    Sweep(int N,const double *D,int *V,int *U,double *T):
        n(N),alive(N),d(D),out_v(V),out_u(U),out_t(T),
        first(n,-1),next(n*n,-1),head(n*n,-1),link(n*n,-1),live(n,1) {}

    void attach(int u,int v,int x) {
        int i=u*n, j=v*n;
        for (;x!=-1;x=next[i+x]) {
            if (d[i+x]<=t) break;
            if (live[x] && d[i+x]>d[j+x]) {
                link[i+v]=head[i+x];
                head[i+x]=v;
                return;
            }
        }
        ready.push_back(i+v);
    }
    void release(int u,int x,bool deleted) {
        int i=u*n;
        int v=head[i+x];
        head[i+x]=-1;
        while (v!=-1) {
            int y=link[i+v];
            if (live[v]) {
                if (deleted) attach(u,v,next[i+x]);
                else ready.push_back(i+v);
            }
            v=y;
        }
    }
    void drain() {
        while (alive>1 && !ready.empty()) {
            int p=ready.back();
            ready.pop_back();
            int u=p/n,v=p%n;
            if (!live[u] || !live[v]) continue;
            int i=n-alive;
            out_v[i]=v;
            out_u[i]=u;
            out_t[i]=t;
            live[v]=0;
            --alive;
            // All witnesses involving a removed row can be discarded lazily.
            for (int j=0;j<n;j++) if (live[j]) release(j,v,true);
        }
    }
    void solve() {
        edges.reserve(n*(n-1)/2);
        for (int u=0;u<n;u++) for (int v=0;v<u;v++) edges.push_back(u*n+v);
        std::sort(edges.begin(),edges.end(),[&](int a,int b) {
            return d[a]==d[b]?a<b:d[a]<d[b];
        });
        // The same sort gives every row in descending order and the global
        // list of possible values of t. Include infinity only as an obstruction.
        for (int e:edges) {
            int a=e/n,b=e%n;
            next[e]=first[a]; first[a]=b;
            next[b*n+a]=first[b]; first[b]=a;
        }
        for (int u=0;u<n;u++) for (int v=0;v<n;v++)
            if (u!=v && std::isfinite(d[u*n+v])) attach(u,v,first[u]);
        drain();
        for (int e:edges) {
            if (alive==1 || !std::isfinite(d[e])) break;
            int a=e/n,b=e%n;
            if (!live[a] || !live[b]) continue;
            t=d[e];
            release(a,b,false);
            release(b,a,false);
            drain();
        }
    }
};

// A cheap upper bound. Peel outward points first, using a fixed central
// vertex or one of a few nearest surviving neighbors as a dominator.
int radial(int n,const double *d,int tries,int *V,int *U,double *T) {
    int center=-1;
    double best=infinity;
    for (int x=0;x<n;x++) {
        const double *a=d+x*n;
        double r=*std::max_element(a,a+n);
        if (r<best) { best=r; center=x; }
    }
    if (center<0) return 0;
    const double *row=d+center*n;
    vector<int> order,near;
    for (int x=0;x<n;x++) if (x!=center) order.push_back(x);
    std::sort(order.begin(),order.end(),[&](int x,int y) {
        return row[x]==row[y]?x<y:row[x]>row[y];
    });
    order.push_back(center);
    double t=0.;
    for (int i=0;i<n-1;i++) {
        int v=order[i],u=center;
        double bound=row[v]; // The center sees every remaining vertex by this time.
        if (bound>t) {
            const double *a=d+v*n;
            near.assign(order.begin()+i+1,order.end()-1);
            auto end=near.begin()+std::min(tries,int(near.size()));
            std::partial_sort(near.begin(),end,near.end(),[&](int x,int y) {
                return a[x]==a[y]?x<y:a[x]<a[y];
            });
            for (auto it=near.begin();it!=end;it++) {
                int y=*it;
                const double *b=d+y*n;
                double cost=a[y];
                if (cost>=bound) break;
                for (int j=i+1;j<n;j++) {
                    int x=order[j];
                    if (b[x]>a[x] && b[x]>cost) {
                        cost=b[x];
                        if (cost>=bound) break;
                    }
                }
                if (cost<bound) { bound=cost; u=y; }
                if (bound<=t) break;
            }
        }
        t=std::max(t,bound);
        V[i]=v; U[i]=u; T[i]=t;
    }
    return n-1;
}
} // namespace

// mode 0 exact sweep, mode 1 fixed-order heuristic. Returns the length of
// the sequence. Only length n-1 alone proves contractibility.
extern "C" int het_peel(int n,const double *D,int mode,int tries,
                         int *V,int *U,double *T) noexcept {
    if (n<2 || n>4096 || !D || !V || !U || !T || mode<0 || mode>1 ||
        tries<1 || tries>128) return -1;
    try {
        if (mode==1) return radial(n,D,tries,V,U,T);
        Sweep worker(n,D,V,U,T);
        worker.solve();
        return n-worker.alive;
    } catch (...) { return -2; }
}
