// Continuous depth preservation relative to the original lattice.  We require
// each triangle's interval to contain the original per-ray interval of EACH
// incident pixel. This still permits triangular repairs where a different
// incident triangle is limiting. Full-range passing triangles stay protected.
namespace {
struct Prior {
    const float* p;
    const double* limits;
    const uint8_t* flags;
    double T;
    bool allows(Tri f,int at,int bit,const float* d) const {
        const Interval v=window(f,p,d,T+1);
        if (!v.unsafe(T)) return true;
        if ((flags[at] & bit)==0) return false;
        for (int k : {f.i,f.j,f.k}) {
            if (v.minus<limits[k*2] || v.plus<limits[k*2+1]) return false;
        }
        return true;
    }
    bool at_pixel(int h,int w,int x,int y,const uint8_t* valid,const float* d) const {
        for(int row=std::max(0,y-1);row<=std::min(y,h-2);row++)
        for(int col=std::max(0,x-1);col<=std::min(x,w-2);col++) {
            const int at=row*w+col;
            for(int m=0;m<4;++m) {
                Tri f(at,w,m);
                if ((f.i==y*w+x || f.j==y*w+x || f.k==y*w+x) && f.valid(valid)
                    && !allows(f,at,1<<m,d)) return false;
            }
        }
        return true;
    }
};
}

API void conserve(int h,int w,const float* p,const float* original,const float* proposal,float* d,
                  const uint8_t* valid,const uint8_t* flags,const double* limits,double depth,
                  int iterations) {
    const Prior prior{p,limits,flags,depth};
    // Start feasible by finite reversion. Here d is initialized to proposal.
    bool again=true;
    while (again) {
        again=false;
        for(int y=0;y<h-1;y++) for(int x=0;x<w-1;x++) {
            const int at=y*w+x;
            for(int m=0;m<4;m++) {
                Tri f(at,w,m);
                if (!f.valid(valid)) continue;
                bool changed=false;
                for (int k : {f.i,f.j,f.k}) {
                    Vec e=get(d,k)-get(original,k);
                    if (dot(e,e)>0) changed=true;
                }
                if (changed && !prior.allows(f,at,1<<m,d)) {
                    for(int k : {f.i,f.j,f.k}) put(d,k,get(original,k));
                    again=true;
                }
            }
        }
    }
    // Approach rejected proposal directions while testing only incident
    // triangles. Partial moves remain within the angular cone by convexity.
    for(int sweep=0;sweep<iterations;sweep++) {
        int moved=0;
        bool rev=sweep%2;
        for(int r=0;r<h;r++) for(int c=0;c<w;c++) {
            const int y=rev ? h-1-r : r, x=(sweep%4<2) ? c:w-1-c;
            const int k=y*w+x;
            if(!valid[k]) continue;
            const Vec a=get(d,k), b=get(proposal,k), e=b-a;
            if(dot(e,e)<1e-10) continue;
            put(d,k,b);
            if(prior.at_pixel(h,w,x,y,valid,d)) {moved++;continue;}
            put(d,k,a);
            // Only accept a point that was explicitly checked.
            double lo=0, hi=1;
            Vec keep=a;
            for(int j=0;j<7;j++) {
                const double s=(lo+hi)/2;
                put(d,k,unit(a+e*s));
                if(prior.at_pixel(h,w,x,y,valid,d)) {
                    keep=get(d,k);
                    lo=s;
                } else hi=s;
            }
            put(d,k,keep);
            if(lo>0) moved++;
        }
        if(!moved) break;
    }
}
