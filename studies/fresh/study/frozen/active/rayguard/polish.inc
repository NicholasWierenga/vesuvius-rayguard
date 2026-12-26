// Coordinate descent on signed local reach. Test the entire incident star
// of a pixel (up to 4 cells, 3 triangles each) before accepting a move.
namespace {
struct Contact {
    Tri f;
    Interval old;
    double minimum_minus,minimum_plus;
};
inline double reward(double reach,double depth,double bonus) {
    return std::min(reach,depth)/depth + (reach>depth ?
        bonus*std::min(1., .5+10.*(reach-depth)/depth) : 0.);
}
}
API void polish(int h,int w,const float* p,const float* original,float* d,
                const uint8_t* valid,const double* limits,double T,
                int steps,int lockborder,double theta,double bonus) {
    const double tangent=std::tan(theta);
    for(int step=0;step<steps;step++) {

        const double radius=std::min(.030, .045*std::pow(.53,step/2));
        for(int idx=0;idx<h*w;idx++) {
            int k=step%2 ? h*w-1-idx:idx, y=k/w,x=k%w;
            if(!valid[k] || (lockborder && (x==0||y==0||x==w-1||y==h-1))) continue;
            if(limits[2*k]>T && limits[2*k+1]>T) continue;
            if(limits[2*k]<0) continue;
            Contact list[12];
            int count=0; bool touched=false;
            double score=0;
            for(int r=std::max(0,y-1);r<=std::min(y,h-2);r++)
            for(int c=std::max(0,x-1);c<=std::min(x,w-2);c++)
            for(int m=0;m<4;m++) {
                const int at=r*w+c; Tri f(at,w,m);
                if(!f.valid(valid) || (f.i!=k && f.j!=k && f.k!=k)) continue;
                auto old=window(f,p,d,T+1);
                double lower=0,upper=0;
                if(old.unsafe(T)) {
                    touched=true;
                    for(int l:{f.i,f.j,f.k}) {
                        lower=std::max(lower,limits[2*l]);
                        upper=std::max(upper,limits[2*l+1]);
                    }
                }
                list[count++]={f,old,lower,upper};
                score+=reward(old.minus,T,bonus)+reward(old.plus,T,bonus);
            }
            if(!touched)continue;
            const Vec here=get(d,k);
            const Vec e=unit(cross(here, std::abs(here.x)<.75?Vec{1,0,0}:Vec{0,1,0}));
            const Vec b=cross(here,e);
            Vec best=here;
            for(int t=0;t<12;t++){
                double a=(step%3*.23)+t*0.5235987755982988;
                put(d,k,here);
                adjust(k, (e*std::cos(a)+b*std::sin(a))*radius,original,d,tangent);
                double s=0.;
                for(int l=0;l<count;l++) {
                    const auto &c=list[l];
                    const auto site=window(c.f,p,d,T+1);
                    if ((site.unsafe(T) && !c.old.unsafe(T))
                        || (site.minus<=T && site.minus<c.minimum_minus)
                        || (site.plus<=T && site.plus<c.minimum_plus)) {s=-1.;break;}
                    s+=reward(site.minus,T,bonus)+reward(site.plus,T,bonus);
                }
                if(s>score+1e-5) {score=s;best=get(d,k);}
            }
            put(d,k,best);

        }
    }
}
