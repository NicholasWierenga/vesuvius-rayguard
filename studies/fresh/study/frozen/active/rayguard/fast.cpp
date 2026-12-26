// Float32 intensity and footprint evaluation in one pass over the supplied rays.
// Corner order is Z fastest, X slowest. Build without contraction or fast math.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

namespace {
using I=std::int64_t;
struct Layout {
    I nz,ny,nx,sz,sy,sx,oz,oy,ox;
    bool valid(I z,I y,I x) const {
        return std::uint64_t(z)<std::uint64_t(nz) && std::uint64_t(y)<std::uint64_t(ny)
            && std::uint64_t(x)<std::uint64_t(nx);
    }
};
template<class T>
inline float interpolate(const T* base,I sz,I sy,I sx,float dx,float dy,float dz){
    const float z0=1-dz,y0=1-dy,x0=1-dx;
    const float w00=z0*y0,w01=dz*y0,w10=z0*dy,w11=dz*dy;
    float r=(w00*x0)*base[0];
    r+=(w01*x0)*base[sz];
    r+=(w10*x0)*base[sy];
    r+=(w11*x0)*base[sy+sz];
    r+=(w00*dx)*base[sx];
    r+=(w01*dx)*base[sx+sz];
    r+=(w10*dx)*base[sx+sy];
    r+=(w11*dx)*base[sx+sy+sz];
    return r;
}

template<class T>
void run(const T* ct, const Layout& a, const float* p, const float* n,
         const std::uint8_t* valid, const float* offsets, int h,int w,int depth,
         float* value, std::uint8_t* inside) {
    const I count=I(h)*w;
    // Keep a small span of neighboring rays in cache across layers.
    for(int row=0;row<h;row+=8) for(int col=0;col<w;col+=64) {
        const int last_row=std::min(row+8,h),last_col=std::min(col+64,w);
        for(int j=0;j<depth;j++) {
            const float t=offsets[j];
            for(int r=row;r<last_row;r++) for(int c=col;c<last_col;c++){
                const I k=I(r)*w+c, at=I(j)*count+k;
                if (!valid[k]) { value[at]=0; inside[at]=0; continue; }
                const float X=p[3*k]+t*n[3*k],Y=p[3*k+1]+t*n[3*k+1],Z=p[3*k+2]+t*n[3*k+2];
                const float bx=std::floor(X),by=std::floor(Y),bz=std::floor(Z);
                const I x=I(bx)-a.ox,y=I(by)-a.oy,z=I(bz)-a.oz;
                const float fx=X-bx,fy=Y-by,fz=Z-bz;
                if (std::uint64_t(x)<std::uint64_t(a.nx-1) &&
                    std::uint64_t(y)<std::uint64_t(a.ny-1) &&
                    std::uint64_t(z)<std::uint64_t(a.nz-1)) {
                    inside[at]=1;
                    value[at]=interpolate(ct+z*a.sz+y*a.sy+x*a.sx,a.sz,a.sy,a.sx,fx,fy,fz);
                } else {
                    inside[at]=a.valid(z,y,x) && a.valid(z+(fz!=0),y+(fy!=0),x+(fx!=0));
                    float v=0;
                    for(int i=0;i<8;i++){
                        const int u=i>>2,b=i>>1&1,e=i&1;
                        if(a.valid(z+e,y+b,x+u)){
                            const float weight=(e?fz:1-fz)*(b?fy:1-fy)*(u?fx:1-fx);
                            v+=weight*ct[(z+e)*a.sz+(y+b)*a.sy+(x+u)*a.sx];
                        }
                    }
                    value[at]=v;
                }
            }
        }
    }
}
}
API void sample_dense(int bytes,const void* ct,const I* layout,
                      const float* p,const float* d,const std::uint8_t* valid,
                      const float* t,int h,int w,int count,float* value,std::uint8_t* inside){
    const Layout a={layout[0],layout[1],layout[2],layout[3],layout[4],layout[5],layout[6],layout[7],layout[8]};
    if(bytes==1)run(static_cast<const std::uint8_t*>(ct),a,p,d,valid,t,h,w,count,value,inside);
    else run(static_cast<const std::uint16_t*>(ct),a,p,d,valid,t,h,w,count,value,inside);
}
