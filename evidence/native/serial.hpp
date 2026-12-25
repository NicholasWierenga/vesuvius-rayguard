#pragma once
#include <algorithm>
#include <cstdint>
#include <cstddef>
namespace vcr {
struct ThreadPool {
    template<class F> void parallel_for(std::size_t n, F task) const {
        for (std::size_t i = 0; i < n; ++i)
            task(i);
    }
};
struct StaticPool {
    ThreadPool worker;
    ThreadPool* pool = &worker;
    explicit StaticPool(unsigned) {}
};
}
