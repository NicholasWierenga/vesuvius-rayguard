// Include once after gap_check.inc and adaptive_refine.hpp, with -ffp-contract=off.
namespace spacing {
// Revisit only cells whose vertex rays were changed by a prior reset.
// Mark up to four incident upper-left addresses. This includes H/V pairs
// at the outer border, even where the full cell does not exist.
inline int reset_dirty(const Work &s,uint8_t* dirty) {
    int total=0;
    std::fill(dirty,dirty+s.h*s.w,uint8_t(1));
    auto restore=[&](int i) {
        if(same(s.d,s.n,i)) return;
        s.revert(i);
        dirty[i]=1;
        if(i%s.w) dirty[i-1]=1;
        if(i>=s.w){
            dirty[i-s.w]=1;
            if(i%s.w) dirty[i-s.w-1]=1;
        }
        ++total;
    };
    for(;;){
        int prev=total;
        for(int i=0;i<s.h*s.w;i++) {
            if(!dirty[i]) continue;
            dirty[i]=0;
            const int x=i%s.w,y=i/s.w;
            if(s.valid[i]){
                if(x+1<s.w && !s.check_pair(i,i+1)){restore(i);restore(i+1);}
                if(y+1<s.h && !s.check_pair(i,i+s.w)){restore(i);restore(i+s.w);}
            }
            if(x+1==s.w || y+1==s.h) continue;
            for(int m=0;m<4;m++){
                Tri f(i,s.w,m);
                if(f.valid(s.valid) && !s.triangle_ok(f,i,m)){
                    restore(f.i);restore(f.j);restore(f.k);
                }
            }
        }
        if(total==prev) return total;
    }
}
} // namespace spacing

API int spaced(int h,int w,int count,const float* p,const float* n,float* d,
               const uint8_t* valid,const uint8_t* fixed,const uint8_t* before,const uint8_t* active,
               const float* offsets,uint8_t* failed,
               double depth,double radius,double angle,double padding,int finish) {
    const int steps=finish ? 3:6;
    const int soft=finish ? 0:3;
    spacing::Work s{h,w,count,p,n,offsets,d,valid,fixed,before,depth,radius,std::tan(angle),padding,true};
    rayguard_refinement::Projector jac{p,n,d,fixed,std::cos(angle),std::tan(angle)};
    for(int step=0;step<steps;step++) {
        const bool reverse=step&1;
        const double buffer=std::max(.0006,.035*std::exp(-.35*step));
        bool changed=false;
        for(int id=0;id<h*w;id++){
            const int i=reverse ? h*w-1-id:id;
            if(!active[i]) continue;
            const int x=i%w,y=i/w;
            if(valid[i]){
                if(x+1<w) changed |= s.project_pair(i,i+1,buffer,1.16,step<soft);
                if(y+1<h) changed |= s.project_pair(i,i+w,buffer,1.16,step<soft);
            }
            if(x+1==w || y+1==h) continue;
            for(int m=0;m<4;m++){
                const int b=reverse?3-m:m;
                const bool bad=before[i]&(1<<b);
                Tri f(i,w,b);
                if(!f.valid(valid)) continue;
                if (bad) {
                    if(step<soft) {
                        const auto q=window(f,p,d,depth+1);
                        if(std::min(q.plus,q.minus)>=.69*depth)
                            changed |= jac.project(f,depth,depth,.035,1.2);
                    }
                    if(step>=soft && step%2==0){
                        for(int side:{0,1}){
                            if(s.endpoint_sign(f,d,side)<=0 && s.endpoint_sign(f,n,side)>=0)
                                changed |= jac.project(f,side?0:depth,side?depth:0,.012,1.1);
                        }
                    }
                } else {
                    changed |= jac.project(f,depth,depth,2.0*buffer,1.2);
                }
            }
        }
        if(!changed) break;
    }
    if(!finish) return s.reconcile(false,failed);
    return spacing::reset_dirty(s,failed);
}

