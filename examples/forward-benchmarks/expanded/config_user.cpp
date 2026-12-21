#include "../benchmark.hpp"

namespace gf::benchmark {

constexpr Material material(double) {
    return uniform;
}

}  // namespace gf::benchmark

gf::Config gf::get_config() {
    return benchmark::grazing("grazing_expanded", 50);
}

#include "../point_force.hpp"
