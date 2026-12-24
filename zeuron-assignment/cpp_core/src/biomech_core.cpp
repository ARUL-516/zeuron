#include "biomech_core.hpp"

#include <algorithm>
#include <cmath>

namespace zeuron::biomech {

namespace {
constexpr double kPi = 3.14159265358979323846;
}  // namespace

double compute_angle_deg(const Vec3& a, const Vec3& b, const Vec3& c) {
    const double ab_x = a.x - b.x;
    const double ab_y = a.y - b.y;
    const double ab_z = a.z - b.z;

    const double cb_x = c.x - b.x;
    const double cb_y = c.y - b.y;
    const double cb_z = c.z - b.z;

    const double mag_ab = std::sqrt(ab_x * ab_x + ab_y * ab_y + ab_z * ab_z);
    const double mag_cb = std::sqrt(cb_x * cb_x + cb_y * cb_y + cb_z * cb_z);
    const double denom = mag_ab * mag_cb;
    if (denom <= 1e-12) {
        return 0.0;
    }

    const double dot = ab_x * cb_x + ab_y * cb_y + ab_z * cb_z;
    const double cosine = std::clamp(dot / denom, -1.0, 1.0);
    return std::acos(cosine) * (180.0 / kPi);
}

}  // namespace zeuron::biomech
