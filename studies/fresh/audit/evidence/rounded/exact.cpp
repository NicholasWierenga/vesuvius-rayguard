// Exact orientation on rounded global coordinates. Scale each axis by a
// positive power of two first. This changes magnitudes, never signs.
// GNU C++17, including __int128 for exact determinant products.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using I = int64_t;
using W = __int128;
struct Point { I x,y,z; };
inline Point operator-(Point a,Point b) {return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline W triple(Point a, Point b, Point c){
    return W(c.x)*(a.y*b.z-a.z*b.y) + W(c.y)*(a.z*b.x-a.x*b.z)
           + W(c.z)*(a.x*b.y-a.y*b.x);
}
// J(s)=(1-s)*c+s*d-a*s*(1-s), 0<=s<=1.
// Reject an interior minimum at or below zero including exact tangencies.
inline int bad(W c,W d,W a) {
    if(c<=0 || d<=0) return 1;
    if(a<=d-c || a<=c-d) return 0;
    const W bound=W(1)<<61;
    if (a>=bound || c>=bound || d>=bound) return -1;
    const W b=d-c-a;
    return b*b>=4*a*c;
}
API int step_flags(int h,int w,int layers,const Point* points,const uint8_t* valid,
                   uint8_t* endpoint,uint8_t* flagged,uint8_t* halves) {
    // Python verifies the input coordinate spans are < 2^29. All edge
    // components and differences of edges are then < 2^30.
    const int n=h*w;
    const int off[4]={0,1,w+1,w};
    for(int z=0;z<layers-1;z++) {
        auto* p=points+z*n;
        auto* q=p+n;
        for(int y=0;y<h-1;y++) for(int x=0;x<w-1;x++) {
            int cell=y*w+x;
            for(int m=0;m<4;m++) {
                int i=cell+off[m],j=cell+off[(m+1)%4],k=cell+off[(m+3)%4];
                if(!valid[i] || !valid[j] || !valid[k]) continue;
                Point u=p[j]-p[i],v=p[k]-p[i], U=q[j]-q[i],V=q[k]-q[i];
                W a=triple(U-u,V-v,q[i]-p[i]);
                uint8_t bit=uint8_t(1<<m);
                for(int s : {i,j,k}) {
                    Point r=q[s]-p[s];
                    W c=triple(u,v,r),d=triple(U,V,r);
                    if(c<=0) endpoint[2*z*n+cell]|=bit;
                    if(d<=0) endpoint[(2*z+1)*n+cell]|=bit;
                    int test=bad(c,d,a);
                    if(test<0) return -1;
                    if(test) flagged[z*n+cell]|=bit;
                    if(2*z+2==layers) {
                        W mid=2*(c+d)-a;
                        int l=bad(4*c,mid,a),rside=bad(mid,4*d,a);
                        if(l<0 || rside<0) return -1;
                        if(l) halves[cell]|=bit;
                        if(rside) halves[n+cell]|=bit;
                    }
                }
            }
        }
    }
    return 0;
}
