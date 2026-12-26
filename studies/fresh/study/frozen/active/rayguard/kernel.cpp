// Local orientation of triangular prisms swept along a field of unit rays.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
struct Vec { double x,y,z; };
inline Vec get(const float* a, int k) {
    a += 3*k;
    return {a[0],a[1],a[2]};
}
inline void put(float* a, int k, Vec v) {
    a += 3*k;
    a[0]=float(v.x); a[1]=float(v.y); a[2]=float(v.z);
}
inline Vec operator-(Vec u, Vec v) { return {u.x-v.x,u.y-v.y,u.z-v.z}; }
inline Vec operator+(Vec u, Vec v) { return {u.x+v.x,u.y+v.y,u.z+v.z}; }
inline Vec operator*(Vec u, double s) { return {u.x*s,u.y*s,u.z*s}; }
inline Vec cross(Vec u, Vec v) {
    return {u.y*v.z-u.z*v.y,u.z*v.x-u.x*v.z,u.x*v.y-u.y*v.x};
}
inline double dot(Vec u, Vec v) { return u.x*v.x+u.y*v.y+u.z*v.z; }
inline double length(Vec u) { return std::sqrt(dot(u,u)); }
inline Vec unit(Vec u) { return u*(1.0/std::max(1e-30,length(u))); }

// Four positively oriented triangles, covering BOTH choices of diagonal.
struct Tri {
    int i,j,k;
    Tri() = default;
    Tri(int x,int w,int m) {
        const int offsets[] = {0,1,w+1,w};
        i=x+offsets[m]; j=x+offsets[(m+1)%4]; k=x+offsets[(m+3)%4];
    }
    bool valid(const uint8_t* v) const { return v[i] && v[j] && v[k]; }
};

// Re-evaluate a near-double root directly from the displaced edges.
// J(-b/2a) = -disc/(4a). Retain a clear near miss when its positive
// minimum exceeds the local roundoff estimate. Count ambiguity as contact.
#if defined(__GNUC__)
__attribute__((cold,noinline))
#endif
double refine_disc(Tri f,const float* p,const float* d,Vec ray,double a,double b) {
    constexpr double tol=64*std::numeric_limits<double>::epsilon();
    const double t=-.5*b/a;
    const Vec u=get(p,f.j)-get(p,f.i), v=get(p,f.k)-get(p,f.i);
    const Vec s=get(d,f.j)-get(d,f.i), r=get(d,f.k)-get(d,f.i);
    const Vec w=u+s*t, q=v+r*t;
    const double ew=tol*(length(u)+std::abs(t)*length(s));
    const double eq=tol*(length(v)+std::abs(t)*length(r));
    const double error=(ew*length(q)+eq*length(w)+ew*eq)*length(ray);
    const double value=dot(cross(w,q),ray);
    if (value>error) return -1;
    return std::max(0.,-4*a*value);
}

// At fixed depth the determinant is affine over each triangle. Its three
// vertex values are quadratics. Return the open component containing zero.
struct Interval {
    double minus,plus;
    Interval() = default;
    explicit Interval(double t) : minus(t),plus(t) {}
    void clip(double a,double b,double c,Tri f,const float* p,const float* d,Vec ray) {
        if (c<=0) { minus=plus=0; return; }
        constexpr double tol=64*std::numeric_limits<double>::epsilon();
        const double bb=b*b, ac=4*a*c;
        double disc=bb-ac;
        if (std::abs(disc)<=2*tol*bb && a>0) {
            disc=refine_disc(f,p,d,ray,a,b);
        }
        if (disc<0) return;
        // Compute the closer root without subtracting nearly equal
        // values and derive a distant root from the product c/a.
        const double root=std::sqrt(disc), denom=root+std::abs(b);
        if (denom==0) return;
        // Small inward bias keeps rounded closed endpoints conservative.
        constexpr double inward=1-8*tol;
        const double first=(2*inward*c)/denom;
        if (b<0) {
            plus=std::min(plus, first);
            if (a<0) minus=std::min(minus, (-.5*inward*denom)/a);
        } else {
            minus=std::min(minus, first);
            if (a<0) plus=std::min(plus, (-.5*inward*denom)/a);
        }
    }
    bool unsafe(double t) const { return plus<=t || minus<=t; }
};
inline Interval window(Tri f,const float* p,const float* d,double outer) {
    const Vec u=get(p,f.j)-get(p,f.i), v=get(p,f.k)-get(p,f.i);
    const Vec n=get(d,f.i), m=get(d,f.j), l=get(d,f.k);
    const Vec a=cross(m-n,l-n), b=cross(m-n,v)+cross(u,l-n), c=cross(u,v);
    Interval s(outer);
    const double leading=dot(a,n);
    for (Vec ray : {n,m,l}) s.clip(leading,dot(b,ray),dot(c,ray),f,p,d,ray);
    return s;
}

inline void adjust(int id,Vec move,const float* original,float* out,double tangent) {
    const Vec axis=unit(get(original,id));
    const Vec target=get(out,id)+move;
    // Project onto the circular cone and restore physical unit length.
    Vec side=target-axis*dot(axis,target);
    double along=std::max(dot(axis,target),length(side)/tangent);
    put(out,id,unit(axis*std::max(along,1e-10)+side));
}

// Limit the largest absolute eigenvalue of the symmetric in-plane
// derivative of the TIP DISPLACEMENT. The constraints are local. The
// exact determinant check below decides acceptance after normalization.
inline void project(Tri f,const float* p,const float* d0,float* d,
                    double bound,double tangent) {
    const Vec u=get(p,f.j)-get(p,f.i), v=get(p,f.k)-get(p,f.i);
    const Vec normal=cross(u,v);
    const double area=length(normal);
    if (area<1e-7) return;
    const Vec z=normal*(1/area);
    const Vec s=get(d,f.j)-get(d,f.i), t=get(d,f.k)-get(d,f.i);
    // Cheap Frobenius upper bound avoids eigensolves far from bends.
    if (length(s)*length(v)+length(t)*length(u) < bound*area) return;
    const Vec x=unit(u), y=cross(z,x);
    const double inv=1/length(u), height=length(u)/area;
    const Vec sx=s*inv, sy=(t-sx*dot(v,x))*height;
    const double a=dot(x,sx), b=.5*(dot(y,sx)+dot(x,sy)), c=dot(y,sy);
    const double mid=.5*(a+c), gap=std::sqrt(.25*(a-c)*(a-c)+b*b);
    if (std::abs(mid)+gap <= bound) return;
    const double lambda=mid+std::copysign(gap,mid);
    Vec q;
    if (std::abs(b)<1e-14) q=std::abs(a)>=std::abs(c) ? x:y;
    else if (std::abs(lambda-a)>std::abs(lambda-c)) q=unit(x*b+y*(lambda-a));
    else q=unit(x*(lambda-c)+y*b);
    // q = r*u + h*v, so the directional derivative weights are
    // (-(r+h),r,h). This is a relaxed least-squares correction.
    const double h=dot(q,y)*height, r=(dot(q,x)-h*dot(v,x))*inv;
    const double g=-r-h;
    const Vec move=q*((std::copysign(bound,lambda)-lambda)*1.35/(g*g+r*r+h*h));
    adjust(f.i,move*g,d0,d,tangent);
    adjust(f.j,move*r,d0,d,tangent);
    adjust(f.k,move*h,d0,d,tangent);
}
} // namespace

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

API void check(int h,int w,const float* p,const float* d,const uint8_t* valid,
               double depth,uint8_t* risks,double* safe) {
    for (int y=0;y<h-1;y++) for (int x=0;x<w-1;x++) {
        const int at=y*w+x;
        for (int m=0;m<4;m++) {
            Tri f(at,w,m);
            if (!f.valid(valid)) continue;
            Interval s=window(f,p,d,depth+1);
            if (s.unsafe(depth)) risks[at]|=uint8_t(1<<m);
            if (safe) for (int k : {f.i,f.j,f.k}) {
                for (int j : {0,1}) {
                    double& a=safe[2*k+j];
                    const double b=j ? s.plus:s.minus;
                    a=a<0 ? b:std::min(a,b);
                }
            }
        }
    }
}

API void relax(int h,int w,const float* p,const float* original,float* d,
               const uint8_t* valid,const uint8_t* active,const uint8_t* before,
               double depth,double target,double angle,int iterations,int lock_border) {
    const double tangent=std::tan(angle), bound=target/depth;
    for (int step=0;step<iterations;step++) {
        const bool rev=step%2;
        for (int y=0;y<h-1;y++) for (int x=0;x<w-1;x++) {
            int at=rev ? (h-2-y)*w+w-2-x : y*w+x;
            if (!active[at]) continue;
            for (int m=0;m<4;m++) {
                Tri f(at,w,rev ? 3-m:m);
                if (f.valid(valid)) project(f,p,original,d,bound,tangent);
            }
        }
    }
    // Reconcile changes at the margin, prioritizing triangles that were sound.
    for (int step=0;step<12;step++) {
        bool changed=false;
        for (int y=0;y<h-1;y++) for (int x=0;x<w-1;x++) {
            const int at=(step%2) ? (h-2-y)*w+w-2-x : y*w+x;
            if (!active[at]) continue;
            for (int m=0;m<4;m++) {
                if (before[at]&(1<<m)) continue;
                Tri f(at,w,m);
                if (f.valid(valid) && window(f,p,d,depth+1).unsafe(depth*1.025)) {
                    project(f,p,original,d,.86/depth,tangent);
                    changed=true;
                }
            }
        }
        if (!changed) break;
    }
    // Tiled runs can share one fixed row/column, including all seam triangles.
    if (lock_border) {
        for (int x=0;x<w;x++) {
            put(d,x,get(original,x));
            int k=(h-1)*w+x;
            put(d,k,get(original,k));
        }
        for (int y=0;y<h;y++) {
            int k=y*w;
            put(d,k,get(original,k));
            put(d,k+w-1,get(original,k+w-1));
        }
    }
    // Monotone rollback. Re-test across every transition until no formerly
    // positive triangle fails anywhere. At least one vertex resets per change.
    bool again=true;
    while (again) {
        again=false;
        for (int y=0;y<h-1;y++) for (int x=0;x<w-1;x++) {
            const int at=y*w+x;
            for (int m=0;m<4;m++) {
                if (before[at]&(1<<m)) continue;
                Tri f(at,w,m);
                if (!f.valid(valid)) continue;
                bool changed=false;
                for (int k : {f.i,f.j,f.k}) {
                    Vec e=get(d,k)-get(original,k);
                    if (dot(e,e)>0) changed=true;
                }
                if (changed && window(f,p,d,depth+1).unsafe(depth)) {
                    for (int k : {f.i,f.j,f.k}) put(d,k,get(original,k));
                    again=true;
                }
            }
        }
    }
}
#include "conserve.inc"
#include "adaptive_refine.hpp"
#include "polish.inc"
#include "gap_check.inc"
#include "spacing.inc"
