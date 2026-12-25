// Local test adapter. The upstream grid, geometry, sampling and display files are untouched.
#include "vc_reader/grid.hpp"
#include "vc_reader/display.hpp"
#include "array.hpp"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace vcr;
#ifdef _WIN32
#define ORACLE extern "C" __declspec(dllexport)
#else
#define ORACLE extern "C" __attribute__((visibility("default")))
#endif

struct GridInput {
    int rows, cols, linear;
    const float* xyz;
    const uint8_t* valid;
    float sx, sy;
    int x0, y0, width, height;

    grid::Surface surface() const {
        grid::SurfaceOptions options;
        options.patchNormalFallback = true;
        options.vertexNormals = linear;
        options.interpolation = linear ? grid::Interpolation::Linear : grid::Interpolation::Bicubic;
        return grid::Surface({xyz, rows, cols, size_t(cols)*3, nullptr, valid}, options);
    }
    // CLI convention for --scale 1 -g 0, no affine and no output reorientation.
    static double start(int n, float scale, int first) {
        int size = std::max(1, int(std::lround(double(n)*(1.0/double(scale)))));
        auto origin = ((float(size)-1.f)*(-0.5f)) + float(first);
        auto center = float(double(n)/(2.0*double(scale)));
        return (double(center)+double(origin))*double(scale);
    }
    grid::Raster raster() const {
        return {start(cols,sx,x0),start(rows,sy,y0),double(sx),double(sy),width,height};
    }
};

struct VolumeInput {
    int d,h,w,bpp,fill;
    int z0,y0,x0;
    const std::uint8_t* data;
    const float* offsets;
    int layers;

    template <class Compute>
    void read(Compute op, float* raw, uint8_t* out, uint8_t* inside) const {
        Array volume(data,d,h,w,bpp,fill);
        grid::Level level{&volume, ElementType{'u',size_t(bpp),false}};
        level.offset = {-double(z0), -double(y0), -double(x0)};
        grid::Request req;
        req.levels.push_back(level);
        req.offsets.assign(offsets, offsets+layers);
        req.order = 1;
        req.reportInside = true;
        auto result = op(req);
        std::copy(result.values.begin(),result.values.end(),raw);
        std::copy(result.inside.begin(),result.inside.end(),inside);
        if (bpp==1) display::toUint8(raw,result.values.size(),out,nullptr,{1,display::Rounding::NearestEven,true});
        else display::toUint16(raw,result.values.size(),reinterpret_cast<uint16_t*>(out));
    }
};
#define ERRORHANDLER catch(const std::exception& e) { std::fprintf(stderr,"Native oracle: %s\n", e.what()); return -1; }
ORACLE int point_query(const GridInput* grid, const float* uv, int count, float* p, float* n, float* du, float* dv) try {
    grid->surface().pointsAt(uv,count,p,n,du,dv);
    return 0;
} ERRORHANDLER
ORACLE int raster_query(const GridInput* grid, float* p, float* n) try {
    grid->surface().resample(grid->raster(),p,n);
    return 0;
} ERRORHANDLER
ORACLE int surface_sample(const GridInput* geometry, const VolumeInput* volume, float* raw, uint8_t* out, uint8_t* inside) try {
    volume->read([&](auto& req){return grid::sample(geometry->surface(),geometry->raster(),req);},raw,out,inside);
    return 0;
} ERRORHANDLER
ORACLE int prepared_sample(const float* p, const float* n, int w, int h, const VolumeInput* volume, float* raw, uint8_t* out, uint8_t* inside) try {
    volume->read([&](auto& req){return grid::sample(grid::Points{p,n,w,h},req);},raw,out,inside);
    return 0;
} ERRORHANDLER
