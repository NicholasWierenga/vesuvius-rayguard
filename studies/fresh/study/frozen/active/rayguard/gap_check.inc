// Directly constrain same-layer H/V neighbor spacing at the actual
// float32 query addresses. Include after kernel.cpp in a -ffp-contract=off build.
#pragma once
namespace spacing {
inline Vec query(const float *p, const float *d, int i, float t) {
    const int k=3*i;
    return {p[k]+t*d[k],p[k+1]+t*d[k+1],p[k+2]+t*d[k+2]};
}
inline bool same(const float* a,const float* b,int i) {
    auto delta=get(a,i)-get(b,i);
    return dot(delta,delta)==0;
}
struct Work {
    int h,w,count;
    const float *p,*n,*offsets;
    float *d;
    const uint8_t *valid,*fixed,*before;
    double depth, radius, tangent, padding;
    bool guard_tips;
    bool possible(int i,int j,double threshold) const {
        const Vec u=get(p,j)-get(p,i),b=get(d,j)-get(d,i);
        const double closest=std::clamp(-dot(b,u)/std::max(dot(b,b),1e-60),-depth,depth);
        const Vec separation=u+b*closest;
        return dot(separation,separation)<threshold*threshold;
    }
    // float32 output makes a gap check on ideal positions insufficient.
    bool check_pair(int i,int j) const {
        if (!valid[j] || (same(d,n,i) && same(d,n,j))) return true;
        if (!possible(i,j,radius+padding)) return true;
        for (int z=0;z<count;z++) {
            const float t=offsets[z];
            const Vec e=query(p,d,j,t)-query(p,d,i,t);
            const double r=dot(e,e);
            if(r>=radius*radius) continue;
            const Vec old=query(p,n,j,t)-query(p,n,i,t);
            if(r<dot(old,old)) return false;
        }
        return true;
    }
    // Which side of zero is robust to determinant-evaluation roundoff?
    // A small ambiguous value is never a reason to accept a new contact.
    int endpoint_sign(Tri f,const float* rays,int side) const {
        float t=side ? offsets[count-1]:offsets[0];
        float b=side ? offsets[count-2]:offsets[1];
        const Vec a=query(p,rays,f.i,t);
        const Vec u=query(p,rays,f.j,t)-a,v=query(p,rays,f.k,t)-a;
        const Vec c=cross(u,v);
        const double tol=128*std::numeric_limits<double>::epsilon()*length(u)*length(v);
        int result=1;
        for(int k:{f.i,f.j,f.k}){
            const Vec g=(query(p,rays,k,t)-query(p,rays,k,b))*(side ? 1. : -1.);
            const double val=dot(c,g),err=tol*length(g);
            if(val < -err) return -1;
            if(val <= err) result=0;
        }
        return result;
    }
    bool triangle_ok(Tri f,int at,int m) const {
        if(same(d,n,f.i) && same(d,n,f.j) && same(d,n,f.k)) return true;
        if(!(before[at]&(1<<m)) && window(f,p,d,depth+1).unsafe(depth)) return false;
        if(guard_tips) {
            for(int side:{0,1}) {
                if(endpoint_sign(f,d,side)<=0 && endpoint_sign(f,n,side)>=0)
                    return false;
            }
        }
        return true;
    }
    // For a compressed pair the distance derivative w.r.t. the two ray
    // directions is -t*u and +t*u, where u is its current unit edge.
    bool project_pair(int i,int j,double buffer,double relax,bool extend) const {
        if(!valid[j] || (fixed[i] && fixed[j]) || !possible(i,j,radius+buffer+padding))
            return false;
        double worst=0, t0=0;
        Vec target{};
        for(int z=0;z<count;z++){
            const float t=offsets[z];
            if(!t) continue;
            const Vec e=query(p,d,j,t)-query(p,d,i,t);
            if(dot(e,e)>=(radius+buffer)*(radius+buffer)) continue;
            const Vec old=query(p,n,j,t)-query(p,n,i,t);
            double want=(extend ? radius:std::min(radius,length(old)))+buffer;
            const double gap=length(e);
            if(want-gap>worst){
                worst=want-gap;
                t0=t;
                target=gap>1.e-10 ? unit(e) : unit(old);
                if(gap<1.e-10 && length(old)<1.e-10)
                    target=unit(get(p,j)-get(p,i));
            }
        }
        if(worst<=0) return false;
        const Vec a=get(d,i), b=get(d,j);
        const Vec ga=fixed[i] ? Vec{} : a*dot(target,a)-target;
        const Vec gb=fixed[j] ? Vec{} : target-b*dot(target,b);
        const double norm=dot(ga,ga)+dot(gb,gb);
        if(norm>1e-10){
            const double alpha=std::clamp(relax*worst/(t0*norm),-.03,.03);
            if(!fixed[i]) adjust(i,ga*alpha,n,d,tangent);
            if(!fixed[j]) adjust(j,gb*alpha,n,d,tangent);
        }
        return true;
    }
    bool local(int i) const {
        const int y=i/w,x=i-y*w;
        if((x && !check_pair(i,i-1)) || (x+1<w && !check_pair(i,i+1)) ||
           (y && !check_pair(i,i-w)) || (y+1<h && !check_pair(i,i+w))) return false;
        for(int row=std::max(0,y-1);row<=std::min(y,h-2);row++)
            for(int col=std::max(0,x-1);col<=std::min(x,w-2);col++){
                const int at=row*w+col;
                for(int m=0;m<4;m++){
                    Tri f(at,w,m);
                    if((f.i==i || f.j==i || f.k==i) && f.valid(valid)
                       && !triangle_ok(f,at,m)) return false;
                }
            }
        return true;
    }
    void revert(int i) const { put(d,i,get(n,i)); }
    int reconcile(bool reset,uint8_t* failed) const {
        int failures=0;
        for(int i=0;i<h*w;i++){
            int x=i%w, y=i/w;
            if(valid[i]){
                for(int j:{x+1<w?i+1:-1,y+1<h?i+w:-1}){
                    if(j<0 || check_pair(i,j)) continue;
                    failures++;
                    if(reset) { revert(i); revert(j); }
                    else failed[i]=failed[j]=1;
                }
            }
            if(x+1==w || y+1==h) continue;
            for(int m=0;m<4;m++){
                Tri f(i,w,m);
                if(!f.valid(valid)) continue;
                if(!triangle_ok(f,i,m)){
                    failures++;
                    if(reset){for(int k:{f.i,f.j,f.k}) revert(k);}
                    else {for(int k:{f.i,f.j,f.k}) failed[k]=1;}
                }
            }
        }
        return failures;
    }
    void approach(const float* target,int steps) const {
        for(int z=0;z<steps;z++){
            for(int id=0;id<h*w;id++){
                const int i=(z&1) ? h*w-1-id:id;
                if(fixed[i] || same(target,d,i)) continue;
                const Vec a=get(d,i),b=get(target,i);
                const Vec e=b-a;
                if(dot(e,e)<1e-10) continue;
                put(d,i,b);
                if(local(i)) continue;
                Vec keep=a;
                double lo=0,hi=1;
                for(int k=0;k<6;k++){
                    double t=(lo+hi)/2;
                    put(d,i,unit(a+e*t));
                    if(local(i)){lo=t;keep=get(d,i);}
                    else hi=t;
                }
                put(d,i,keep);
            }
        }
    }
};
} // namespace spacing


// Sequential rollback baseline. Caller supplies a capped proposal d,
// with all locked vertices already identical to n. Inputs are float32,
// offsets ascending, both endpoints included and depth=max(abs(offsets)).
// This is a two-tip check only, never an inter-layer trajectory guarantee.
API int spacing_rollback(int h,int w,int count,const float* p,const float* n,float* d,
        const uint8_t* valid,const uint8_t* before,const float* offsets,
        double depth,double radius,int guard_tips) {
    double bound=0;
    for(int k=0;k<h*w;k++) {
        const Vec a=get(p,k);
        bound=std::max({bound,std::abs(a.x),std::abs(a.y),std::abs(a.z)});
    }
    const double padding=8*std::numeric_limits<float>::epsilon()*(bound+depth+1);
    spacing::Work s{h,w,count,p,n,offsets,d,valid,nullptr,before,depth,radius,0,padding,guard_tips!=0};
    int total=0;
    for(;;){
        const int conflicts=s.reconcile(true,nullptr);
        if(!conflicts) return total;
        total+=conflicts;
    }
}
