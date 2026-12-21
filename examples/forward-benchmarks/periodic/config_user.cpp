#include "../benchmark.hpp"

// Design only. The point-force preprocessor cannot initialize periodic waves.
namespace gf::benchmark::periodic {

constexpr Material medium = uniform;
constexpr double side_m = 15000;
constexpr int elements_per_axis[] = {12, 24, 48};
constexpr int polynomial_order = 4;
constexpr double duration_s = 15;
constexpr double solver_steps_s[] = {0.005, 0.0025, 0.00125};
constexpr bool periodic_axes[] = {true, true, true};

struct PlaneWave {
    int signed_x_mode;
    char displacement_axis;
    double amplitude_m;
};

constexpr PlaneWave longitudinal{3, 'x', 1.0e-6};
constexpr PlaneWave transverse{-5, 'y', 1.0e-6};

}  // namespace gf::benchmark::periodic
