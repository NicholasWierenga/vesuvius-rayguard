// Experimental postprocess for exactly 28 unit-spaced samples.
// Build against the tested RayGuard source with -ffp-contract=off.
// The included kernel supplies the original analytic interval predicate.
#include "kernel.cpp"
#include <vector>
#include <deque>
#include <array>
#include <stdexcept>

namespace rounded {
using i64 = int64_t;
using wide = __int128;
struct I3 {i64 x,y,z;};
inline I3 operator-(I3 a,I3 b) {return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline wide det(I3 u,I3 v,I3 w) {
    return wide(w.x)*(u.y*v.z-u.z*v.y)+wide(w.y)*(u.z*v.x-u.x*v.z)+wide(w.z)*(u.x*v.y-u.y*v.x);
}
inline bool bad(wide c,wide d,wide a) {
    // Bernstein form c*(1-s)^2 + (c+d-a)*s*(1-s) + d*s^2.
    // An interior contact occurs iff a-c-d >= 2*sqrt(c*d).
    if (c<=0 || d<=0) return true;
    wide b=a-c-d;
    if (b<=0) return false;
    if (std::max({c,d,b})>=(wide(1)<<61)) throw std::overflow_error("large interior test");
    return b*b>=4*c*d;
}
struct Reach {
    int8_t low=14, high=14;
    bool clear() const {return low==14 && high==14;}
    void take(Reach r){low=std::min(low,r.low);high=std::min(high,r.high);}
};
constexpr double T=13.5;
inline bool same(const float* a,const float* b,int k) {
    return a[3*k]==b[3*k] && a[3*k+1]==b[3*k+1] && a[3*k+2]==b[3*k+2];
}
inline bool small(I3 v) {
    constexpr i64 bound=i64(1)<<29;
    return std::abs(v.x)<bound && std::abs(v.y)<bound && std::abs(v.z)<bound;
}
struct Gate {
    int h,w,N;
    const float *p,*n;
    float *d;
    const uint8_t *valid,*baseflags;
    const double *prior;
    bool strict,fast,lock;
    i64 *log;
    double scale[3];
    std::vector<Reach> native,obligation;
    std::vector<uint8_t> debt;
    Gate(int h_,int w_,const float* pp,const float* nn,float* dd,const uint8_t* vv,const uint8_t* ff,
        const double* ll,bool s,bool f,bool l,i64* stats):
        h(h_),w(w_),N(h*w),p(pp),n(nn),d(dd),valid(vv),baseflags(ff),prior(ll),strict(s),fast(f),lock(l),
        log(stats),native(4*N,{-1,-1}),obligation(N,{-1,-1}),debt(4*N) {
        for(int axis=0;axis<3;axis++) {
            double lo=1e20;
            for(int k=0;k<N;k++) if(valid[k]) lo=std::min(lo,std::abs(double(p[3*k+axis]))-14.);
            int e=0;
            if(lo>0) std::frexp(lo,&e);
            // Exact conversion is verified again for every address sent to the integer test.
            scale[axis]=std::ldexp(1.,std::min(27,24-e));
        }
    }
    I3 point(const float* r,int k,float t) const {
        double q[3];
        for(int a=0;a<3;a++) {
            const float tmp=t*r[3*k+a], x=p[3*k+a]+tmp;
            const double y=double(x)*scale[a];
            if (!(std::abs(y)<0x1p50) || y!=double(i64(y))) throw std::overflow_error("unrepresentable site");
            q[a]=y;
        }
        return {i64(q[0]),i64(q[1]),i64(q[2])};
    }
    bool certain(Tri f,const float* r) const {
        // A global error bound on each float32 address and the one-step
        // secant. Reject the shortcut if the determinant could reach zero.
        Vec x=get(p,f.i),y=get(p,f.j),z=get(p,f.k);
        Vec n0=get(r,f.i),n1=get(r,f.j),n2=get(r,f.k);
        Vec u=y-x,v=z-x,s=n1-n0,t=n2-n0;
        Vec a=cross(s,t), b=cross(s,v)+cross(u,t), c=cross(u,v);
        double A=dot(a,n0);
        double U=std::max(length(u+s*T),length(u-s*T));
        double V=std::max(length(v+t*T),length(v-t*T));
        // Norm of the multiplication and addition errors combined:
        // 2^-24*(|P| + 2*T*|D| + 2^-24*T*|D|) per query.
        double err=0x1p-24*(std::max({length(x),length(y),length(z)})+28.);
        double e=2*err;
        // Perturbation of determinant under the two edge errors and the
        // step-vector error. Inputs have |D| < 1.00001; unit step.
        double margin=e*((U+V+e)*1.00001+(U+e)*(V+e)) + 1.e-11*(1+U*V+U+V);
        for (Vec dir : {n0,n1,n2}) {
            double B=dot(b,dir), C=dot(c,dir);
            double vmin=(A>0 && std::abs(B)<2*T*A)? C-.25*B*B/A : C+T*(T*A-std::abs(B));
            if (!(vmin>margin)) return false;
        }
        return true;
    }
    Reach rounded(Tri f,const float* r) {
        log[0]++;
        if(fast && certain(f,r)) {log[1]++;return {};}
        log[2]++;
        Reach span;
        I3 a=point(r,f.i,-13.5f),b=point(r,f.j,-13.5f),c=point(r,f.k,-13.5f);
        I3 u=b-a,v=c-a;
        if(!small(u)||!small(v)) throw std::overflow_error("long edge");
        for(int j=0;j<27;j++) {
            float slab=j-12.5f;
            I3 A=point(r,f.i,slab),B=point(r,f.j,slab),C=point(r,f.k,slab);
            I3 U=B-A,V=C-A;
            if(!small(U)||!small(V)||!small(A-a)||!small(B-b)||!small(C-c))
                throw std::overflow_error("long edge");
            wide aa=det(U-u,V-v,A-a);
            for(I3 dir:{A-a,B-b,C-c}) {
                wide c0=det(u,v,dir),d0=det(U,V,dir);
                if(j==13) {
                    wide mid=2*(c0+d0)-aa;
                    if(bad(4*c0,mid,aa)) span.low=0;
                    if(bad(mid,4*d0,aa)) span.high=0;
                } else if(bad(c0,d0,aa)) {
                    if(j<13) span.low=int8_t(13-j);
                    else {span.high=std::min(span.high,int8_t(j-13));return span;}
                    break;
                }
            }
            if(j==13 && span.high==0) return span;
            a=A;b=B;c=C;u=U;v=V;
        }
        return span;
    }
    template<class Fun> bool star(int k,Fun callback) {
        int y=k/w,x=k%w;
        for(int r=std::max(0,y-1);r<=std::min(h-2,y);r++)
        for(int c=std::max(0,x-1);c<=std::min(w-2,x);c++)
        for(int m=0;m<4;m++) {
            int cell=r*w+c;
            Tri f(cell,w,m);
            if((f.i==k || f.j==k || f.k==k) && f.valid(valid) && !callback(4*cell+m,f))return false;
        }
        return true;
    }
    Reach baseline(int id,Tri f) {
        if(native[id].low<0)native[id]=rounded(f,n);
        return native[id];
    }
    Reach original_reach(int k) {
        if(obligation[k].low<0) {
            Reach m;
            star(k,[&](int id,Tri f){m.take(baseline(id,f));return true;});
            obligation[k]=m;
        }
        return obligation[k];
    }
    bool changed(Tri f) const {
        return !same(n,d,f.i)||!same(n,d,f.j)||!same(n,d,f.k);
    }
    bool model(int id,Tri f) const {
        auto g=window(f,p,d,T+1);
        if(!g.unsafe(T)) return true;
        if(!(baseflags[id>>2] & (1<<(id&3)))) return false;
        if(strict) for(int k:{f.i,f.j,f.k}) {
            if((g.minus<=T && g.minus<prior[2*k]) || (g.plus<=T && g.plus<prior[2*k+1]))return false;
        }
        return true;
    }
    int rounded_loss(int id,Tri f) {
        if(!changed(f))return 0;
        Reach cur=rounded(f,d);
        if(cur.clear())return 0;
        Reach base=baseline(id,f);
        if(base.clear())return 32+(28-cur.low-cur.high);
        if(!strict)return 0;
        Reach req={0,0};
        for(int k:{f.i,f.j,f.k}) {
            auto need=original_reach(k);
            req.low=std::max(req.low,need.low);req.high=std::max(req.high,need.high);
        }
        return std::max(0,int(req.low-cur.low))+std::max(0,int(req.high-cur.high));
    }
    bool trial(int target,Tri focus,int k,Vec proposal) {
        const Vec was=get(d,k);
        put(d,k,proposal);
        log[5]++;
        int ids[12],loss[12],count=0;
        bool allowed=model(target,focus) && rounded_loss(target,focus)==0;
        if(allowed) allowed=star(k,[&](int id,Tri f) {
            if(id==target) return true;
            if(!model(id,f))return false;
            int penalty=rounded_loss(id,f);
            if(penalty>debt[id])return false;
            ids[count]=id;loss[count++]=penalty;return true;
        });
        if(!allowed) {put(d,k,was);return false;}
        debt[target]=0;
        for(int j=0;j<count;j++)debt[ids[j]]=uint8_t(loss[j]);
        log[6]++;
        return true;
    }
    bool nudge(int id) {
        Tri f(id>>2,w,id&3);
        for(double step:{0x1p-17,0x1p-15,0x1p-13,0x1p-11,0x1p-9,0x1p-7}) {
            for(int k:{f.i,f.j,f.k}) {
                if(same(d,n,k))continue;
                if(lock && (k/w==0 || k%w==0 || k/w==h-1 || k%w==w-1))continue;
                Vec ray=get(d,k),axis=get(n,k);
                Vec e=unit(cross(ray,std::abs(ray.x)<.75?Vec{1,0,0}:Vec{0,1,0}));
                Vec t=unit(cross(ray,e));
                for(Vec v:{unit(axis-ray), e,e*(-1.),t,t*(-1.),
                            (e+t)*.7071067811865476,(e-t)*.7071067811865476,
                            (t-e)*.7071067811865476,(e+t)*(-.7071067811865476)}) {
                    Vec move=unit(ray+v*step);
                    if(dot(move,unit(axis))<.984809)continue; // within 10 degrees, allowing float32 storage
                    if(trial(id,f,k,move))return true;
                }
            }
        }
        return false;
    }
    bool dense(int id) {
        Tri f(id>>2,w,id&3);
        for(double step:{0x1p-18,0x1p-17,0x1.8p-17,0x1p-16,0x1.8p-16,0x1p-15,
                         0x1.8p-15,0x1p-14,0x1.8p-14,0x1p-13,0x1.8p-13,0x1p-12}) {
            for(int k:{f.i,f.j,f.k}) {
                if(lock && (k/w==0 || k%w==0 || k/w==h-1 || k%w==w-1))continue;
                Vec ray=get(d,k), axis=unit(get(n,k));
                Vec e=unit(cross(ray,std::abs(ray.x)<.75?Vec{1,0,0}:Vec{0,1,0}));
                Vec t=unit(cross(ray,e));
                for(int j=0;j<40;j++) {
                    double angle=j*(6.283185307179586/40.);
                    Vec move=unit(ray+(e*std::cos(angle)+t*std::sin(angle))*step);
                    if(dot(move,axis)<.984809)continue;
                    if(trial(id,f,k,move)) return true;
                }
            }
        }
        return false;
    }
    void run(bool repair) {
        std::vector<int> pending;
        for(int y=0;y<h-1;y++)for(int x=0;x<w-1;x++)for(int m=0;m<4;m++) {
            int cell=y*w+x,id=4*cell+m;
            Tri f(cell,w,m);
            if(!f.valid(valid)||!changed(f))continue;
            int loss=rounded_loss(id,f);
            if(loss) {pending.push_back(id);debt[id]=uint8_t(loss);}
        }
        log[3]=i64(pending.size());
        if(repair) {
            for(int s=0;s<2;s++) {
                bool changed_any=false;
                for(size_t j=0;j<pending.size();j++) {
                    int id=pending[s?pending.size()-1-j:j];
                    if(debt[id] && nudge(id))changed_any=true;
                }
                if(!changed_any)break;
            }
        }
        if(repair)for(int id:pending)if(debt[id])dense(id);
        // If no tiny move is feasible, only restore. At least one changed
        // point becomes native on every actual intervention. Changes cannot
        // escape the incident triangle queue.
        std::deque<int> q;
        for(int id:pending) if(debt[id])q.push_back(id);
        log[4]=i64(q.size());
        while(!q.empty()) {
            int id=q.front();q.pop_front();
            Tri f(id>>2,w,id&3);
            if(!changed(f)||(model(id,f)&&rounded_loss(id,f)==0))continue;
            int edits[3],num=0;
            for(int k:{f.i,f.j,f.k})if(!same(n,d,k)) {
                put(d,k,get(n,k));edits[num++]=k;log[7]++;
            }
            for(int j=0;j<num;j++)star(edits[j],[&](int i,Tri near) {
                if(changed(near) && (!model(i,near)||rounded_loss(i,near))) q.push_back(i);
                return true;
            });
        }
    }
};
}
API int rounded_gate(int h,int w,const float* xyz,const float* native,float* field,
                     const uint8_t* valid,const uint8_t* flags,const double* limits,
                     int preserve,int repair,int fast,int lock,int64_t* log) {
    try {
        rounded::Gate g(h,w,xyz,native,field,valid,flags,limits,preserve,fast,lock,log);
        g.run(repair);
        return 0;
    } catch(const std::overflow_error&) {return -1;}
      catch(...) {return -2;}
}
