/* Single-thread CPU sampling for global float32 XYZ rays into a uint8 ZYX ROI.
   Reproducibility requires -ffp-contract=off and no fast-math options. */
#include <cstdint>
#include <limits>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
using I = std::int64_t;
using U = std::uint8_t;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "Require IEEE binary32");

inline I lower(float x) {
    const I k = static_cast<I>(x);
    return k - static_cast<I>(x < static_cast<float>(k));
}

inline U nearest(float value) {
    // For nonnegative byte interpolation: nearest integer, ties to even.
    const int k = static_cast<int>(value);
    const float f = value - static_cast<float>(k);
    const int v = k + (f > 0.5f || (f == 0.5f && (k & 1)));
    return static_cast<U>(v > 255 ? 255 : v);
}

inline float inside_sum(const U *a, I plane, I row, float x, float y, float z) {
    const float X = 1.f-x, Y = 1.f-y, Z = 1.f-z;
    // Corner iteration order is X, then Y, then Z, with Z varying fastest.
    // Within each weight multiply the Z and Y factors before the X factor.
    float sum = (Z*Y*X)*a[0];
    sum += (z*Y*X)*a[plane];
    sum += (Z*y*X)*a[row];
    sum += (z*y*X)*a[row+plane];
    sum += (Z*Y*x)*a[1];
    sum += (z*Y*x)*a[plane+1];
    sum += (Z*y*x)*a[row+1];
    sum += (z*y*x)*a[row+plane+1];
    return sum;
}
} // namespace

EXPORT void ray_u8(const U *ct, I nz, I ny, I nx, const I *origin,
                   const float *p, const float *d, const float *depths,
                   const U *valid, I rays, I layers, U *out, U *support) {
    const I plane = ny*nx;
    const I oz = origin[0], oy = origin[1], ox = origin[2];
    for (I k=0; k<layers; ++k) {
        const float t = depths[k];
        for (I i=0; i<rays; ++i) {
            const I j = k*rays+i;
            out[j] = support[j] = 0;
            if (!valid[i]) continue;
            // Round multiply and add separately at the global origin.
            const float qx = p[3*i] + d[3*i]*t;
            const float qy = p[3*i+1] + d[3*i+1]*t;
            const float qz = p[3*i+2] + d[3*i+2]*t;
            // Skip nonfinite/huge coordinates before converting to integers.
            constexpr float bound = 0x1p50f;
            if (!(qx>=-bound && qx<=bound && qy>=-bound && qy<=bound &&
                  qz>=-bound && qz<=bound)) continue;
            const I gx = lower(qx), gy = lower(qy), gz = lower(qz);
            const I x = gx-ox, y = gy-oy, z = gz-oz;
            if (x < -1 || y < -1 || z < -1 || x >= nx || y >= ny || z >= nz)
                continue;
            const float fx = qx-gx, fy = qy-gy, fz = qz-gz;
            if (x>=0 && y>=0 && z>=0 && x<nx-1 && y<ny-1 && z<nz-1) {
                support[j] = 1;
                out[j] = nearest(inside_sum(ct+z*plane+y*nx+x,plane,nx,fx,fy,fz));
                continue;
            }
            support[j] = static_cast<U>(x>=0 && y>=0 && z>=0 &&
                (x<nx-1 || fx==0.f) && (y<ny-1 || fy==0.f) && (z<nz-1 || fz==0.f));
            // Match the reference's partial footprint, including when support is false.
            float sum = 0;
            for (I u=0; u<=1; ++u) for (I v=0; v<=1; ++v) for (I w=0; w<=1; ++w) {
                const I xx=x+u, yy=y+v, zz=z+w;
                if (xx<0 || yy<0 || zz<0 || xx>=nx || yy>=ny || zz>=nz) continue;
                const float weight = (w ? fz : 1.f-fz)*(v ? fy : 1.f-fy)*(u ? fx : 1.f-fx);
                sum += weight*ct[zz*plane+yy*nx+xx];
            }
            out[j] = nearest(sum);
        }
    }
}
