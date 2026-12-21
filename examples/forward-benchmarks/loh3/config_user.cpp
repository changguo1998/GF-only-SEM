#include "../benchmark.hpp"

namespace gf::benchmark {

constexpr Attenuation attenuation(double depth_m) {
    return {depth_m <= interface_depth_m ? 40.0 : 69.3, 1.0e9, 3, 2.5};
}

constexpr Material material(double depth_m) {
    return layered_material(depth_m);
}

}  // namespace gf::benchmark

gf::Config gf::get_config() {
    return benchmark::layered("loh3_point_force");
}

#include "../point_force.hpp"
