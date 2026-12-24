#pragma once

#include <cstdint>

namespace zeuron::biomech {

struct Vec3 {
    double x{0.0};
    double y{0.0};
    double z{0.0};
};

// Computes joint angle ABC (in degrees) at vertex B.
double compute_angle_deg(const Vec3& a, const Vec3& b, const Vec3& c);

// Optional C++17 streaming filter stub for candidates pursuing the C++ bonus track.
class StreamingSmoother {
public:
    virtual ~StreamingSmoother() = default;
    virtual double update(double value, std::int64_t timestamp_ms) = 0;
    virtual void reset() = 0;
};

}  // namespace zeuron::biomech
