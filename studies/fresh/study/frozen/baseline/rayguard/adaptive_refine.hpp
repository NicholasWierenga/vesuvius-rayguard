// Include once at the end of kernel.cpp. Uses its Vec, Tri, Interval,
// window(), adjust() and API definitions. This is a PROPOSAL stage.
// The caller must enforce the old depth limits and reject new failing
// triangles on the final float32 field, including any tile transitions.
#pragma once

namespace rayguard_refinement {

// Minimum of a vertex Jacobian over a closed signed-depth interval.
// A common positive quadratic term can put the minimum in the interior.
struct Minimum {
    double value = 1e100;
    double t = 0;
    int vertex = 0;

    void consider(double a, double b, double c, int id, double lo, double hi) {
        double t0;
        if (a > 0) t0 = std::clamp(-0.5*b/a, lo, hi);
        else t0 = b+a*(hi+lo) > 0 ? lo : hi;
        const double x = (a*t0+b)*t0+c;
        if (x < value) { value=x; t=t0; vertex=id; }
    }
};

// Each new interval is the intersection over its vertex's incident
// triangles. A triangle must cover the largest old obligation among
// its three vertices, on each side separately.
inline double required(const double* limits, Tri f, int side) {
    return std::max({limits[2*f.i+side], limits[2*f.j+side], limits[2*f.k+side]});
}

struct Projector {
    const float *p, *original;
    float *d;
    const uint8_t *fixed;
    double cosine, tangent;

    bool project(Tri f, double minus, double plus, double margin, double relaxation) {
        const Vec u=get(p,f.j)-get(p,f.i), v=get(p,f.k)-get(p,f.i);
        const Vec n=get(d,f.i), m=get(d,f.j), l=get(d,f.k);
        const Vec a=cross(m-n,l-n), b=cross(m-n,v)+cross(u,l-n), c=cross(u,v);
        const double leading=dot(a,n);
        Minimum worst;
        for (int k : {f.i,f.j,f.k}) {
            const Vec r=get(d,k);
            worst.consider(leading,dot(b,r),dot(c,r),k,-minus,plus);
        }
        const double area=length(c);
        if (area < 1e-8 || worst.value >= margin*area) return false;
        const double deficit=margin*area-worst.value;

        // Differentiate J=(X cross Y) dot R at the limiting vertex
        // and depth. The two displaced edges depend on D_i,D_j,D_k.
        // R is itself one of those three directions. Add its derivative
        // explicitly. A tie uses the first limiting vertex.
        const Vec r=get(d,worst.vertex);
        const Vec x=u+(m-n)*worst.t, y=v+(l-n)*worst.t;
        const Vec gx=cross(y,r)*worst.t, gy=cross(r,x)*worst.t;
        const Vec gn=cross(x,y);
        const int ids[3]={f.i,f.j,f.k};
        Vec g[3]={(gx+gy)*(-1),gx,gy};
        double gg=0;
        for (int h=0;h<3;h++) {
            const int id=ids[h];
            if (fixed[id]) { g[h]={0,0,0}; continue; }
            const Vec z=unit(get(d,id));
            if (worst.vertex==id) g[h]=g[h]+gn;
            // Restrict to the unit sphere and drop outward motion
            // at an already saturated cone boundary.
            g[h]=g[h]-z*dot(g[h],z);
            const Vec axis=unit(get(original,id));
            const double alignment=dot(z,axis);
            if (alignment<=cosine+2e-6 && dot(g[h],axis)<0) {
                const Vec inward=unit(axis-z*alignment);
                g[h]=g[h]-inward*dot(g[h],inward);
            }
            gg+=dot(g[h],g[h]);
        }
        if (gg>1e-15) {
            // Least-norm linearized step with an absolute step cap.
            const double alpha=std::min(relaxation*deficit/gg,0.05/std::sqrt(gg));
            for (int h=0;h<3;h++) if (dot(g[h],g[h])>0)
                adjust(ids[h],g[h]*alpha,original,d,tangent);
        }
        return true;
    }
};

struct Settings {
    int passes;
    double gap, target, fraction, soft;
    bool narrow;
};

inline Settings settings(int profile) {
    // Profile 0 is the default. Profiles 1 and 2 are ablations.
    if (profile==1) return {9,.25,.05,.30,.02,false};
    if (profile==2) return {9,.40,.06,.70,.001,false};
    return {10,.50,.05,.55,.01,true};
}

} // namespace rayguard_refinement

// safe and warm are H*W*2 contiguous doubles in (-,+) order, clipped at
// depth. safe contains the old per-ray obligations. warm contains the
// per-ray limits of the input proposal, used as soft targets only.
// fixed includes invalid rays and any locked boundary. angle is in radians.
API void refine_jacobian(int h, int w, const float* p, const float* original,
                         float* d, const uint8_t* valid, const uint8_t* active,
                         const uint8_t* fixed, const uint8_t* before,
                         const double* safe, const double* warm,
                         double depth, double angle, int profile, int repair_only) {
    using namespace rayguard_refinement;
    const Settings cfg=settings(profile);
    Projector solver{p,original,d,fixed,std::cos(angle),std::tan(angle)};
    const int passes=repair_only ? 0 : cfg.passes;
    for (int step=0;step<passes+24;step++) {
        const bool rev=step%2;
        const bool repair=step>=passes;
        const double phase=passes>1 ? std::min(1.,double(step)/(passes-1)) : 1;
        const double gap=cfg.narrow ? cfg.gap*(1.-.7*phase) : cfg.gap;
        const double margin=std::max(.0001,.04*std::exp(-.18*(step-passes)));
        bool violated=false;
        for (int y=0;y<h-1;y++) for (int x=0;x<w-1;x++) {
            const int at=rev ? (h-2-y)*w+w-2-x : y*w+x;
            if (!active[at]) continue;

            // Select whole cells for a full-depth target. A single
            // remaining bad triangle would still leave the cell affected.
            double shortest=depth;
            if (!repair && before[at]) {
                for (int m=0;m<4;m++) {
                    Tri f(at,w,m);
                    if (!f.valid(valid)) continue;
                    const Interval q=window(f,p,d,depth+1);
                    shortest=std::min({shortest,q.minus,q.plus});
                }
            }
            const bool full=shortest>=depth*(1.-gap);
            for (int z=0;z<4;z++) {
                const int m=rev ? 3-z : z;
                Tri f(at,w,m);
                if (!f.valid(valid)) continue;
                const bool bad=(before[at]&(1<<m))!=0;
                double u=bad ? std::max(0.,required(safe,f,0)) : depth;
                double v=bad ? std::max(0.,required(safe,f,1)) : depth;
                if (repair) {
                    violated|=solver.project(f,u,v,margin,1.25);
                } else if (!bad || full) {
                    solver.project(f,depth,depth,cfg.target,1.15);
                } else {
                    u+=std::max(0.,required(warm,f,0)-u)*cfg.fraction;
                    v+=std::max(0.,required(warm,f,1)-v)*cfg.fraction;
                    solver.project(f,u,v,cfg.soft,1.15);
                }
            }
        }
        if (repair && !violated) break;
    }
}

