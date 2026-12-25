#pragma once
#include "thread_pool.hpp"
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace vcr {
using Index = std::vector<std::int64_t>;
using Cancelled = std::runtime_error;
struct View {
    const std::uint8_t* begin;
    std::size_t length;
    std::size_t size() const {return length;}
    const std::uint8_t* data() const {return begin;}
};
using ChunkPtr = const View*;
struct VolumeSpec {
    Index shape, chunks;
    std::vector<std::uint8_t> fill;
    std::size_t itemsize;
};
// One dense little-endian prefetched ZYX volume as one native chunk.
class Array : public ThreadPool {
    View source;
    VolumeSpec desc;
public:
    Array(const std::uint8_t* bytes, int depth, int height, int width, int itemsize, int fill=0)
        : source{bytes, std::size_t(depth)*height*width*itemsize}, desc{{depth,height,width},{depth,height,width},
            {std::uint8_t(fill),std::uint8_t(fill >> 8)},std::size_t(itemsize)} {}
    int ndim() const { return 3; }
    const VolumeSpec& spec() const { return desc; }
    ChunkPtr chunk(const Index& i) const {
        if (i.size()!=3 || i[0] || i[1] || i[2]) throw std::out_of_range("invalid chunk");
        return &source;
    }
    std::pair<bool,ChunkPtr> cached_chunk(const Index& i) const {return {true,chunk(i)};}
};
}
