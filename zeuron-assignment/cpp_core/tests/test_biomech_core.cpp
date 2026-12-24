#include "biomech_core.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

int main() {
    using zeuron::biomech::Vec3;
    using zeuron::biomech::compute_angle_deg;

    const double right_angle = compute_angle_deg(
        Vec3{0.0, 0.0, 0.0},
        Vec3{1.0, 0.0, 0.0},
        Vec3{1.0, 1.0, 0.0}
    );
    assert(std::abs(right_angle - 90.0) < 1e-6);

    const double degenerate = compute_angle_deg(
        Vec3{1.0, 1.0, 0.0},
        Vec3{1.0, 1.0, 0.0},
        Vec3{2.0, 2.0, 0.0}
    );
    assert(std::isfinite(degenerate));

    std::cout << "cpp_core smoke test passed\n";
    return 0;
}
