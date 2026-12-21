#include "../benchmark.hpp"

namespace gf::benchmark {

constexpr Material material(double depth_m) {
    return layered_material(depth_m);
}

}  // namespace gf::benchmark

gf::Config gf::get_config() {
    return benchmark::layered("loh1_point_force");
}

#include "../point_force.hpp"
