// CPU translation of fusion/csf_gpu.py in the bundled elevation_mapping_cupy.
#include <algorithm>
#include <cmath>
#include <vector>
#include <pybind11/numpy.h>

namespace py = pybind11;

py::array_t<float> simulate(py::array_t<float, py::array::c_style> heights,
                            float minimum_z, float time_step, int rigidness, int iterations, bool smooth) {
    if (heights.ndim() != 2 || heights.size() == 0 || heights.size() > 1000000 ||
        !(time_step > 0 && time_step <= 1) || rigidness <= 0 ||
        iterations < 1 || iterations > 1000) {
        throw py::value_error("Invalid CSF grid or simulation parameters");
    }
    const int width = heights.shape(1);
    const int count = heights.size();
    const float* ground = heights.data();
    const float stiffness = 1.0 - std::pow(0.9, rigidness);
    const float ratio = 1.0 - std::pow(0.85, rigidness);
    constexpr float gravity = -0.2f;
    const float initial = -minimum_z + 0.5f;
    if (!std::isfinite(initial)) {
        throw py::value_error("CSF needs at least one finite return");
    }
    py::array_t<float> output({static_cast<int>(heights.shape(0)), width});
    float* cloth = output.mutable_data();
    std::fill_n(cloth, count, initial);
    std::vector<float> previous(count, initial), next(count);
    std::vector<unsigned char> fixed(count), contacts(count);
    auto neighbours = [=](int i, auto visit) {
        if (i % width > 0) visit(i - 1);
        if (i % width + 1 < width) visit(i + 1);
        if (i >= width) visit(i - width);
        if (i + width < count) visit(i + width);
    };
    // Empty cells without occupied neighbours all follow the same free fall.
    // They never contribute to a spring. Materialize them before smoothing.
    std::vector<int> active;
    std::vector<int> empty;
    for (int i = 0; i < count; ++i) {
        bool connected = std::isfinite(ground[i]);
        neighbours(i, [&](int j) { connected |= std::isfinite(ground[j]); });
        if (connected) active.push_back(i);
        else empty.push_back(i);
    }
    float free_z = initial;
    float free_previous = initial;
    const int limit = std::min<double>(iterations, std::round(4.0 / std::abs(gravity * std::pow(time_step, 3))));
    for (int step = 0; step < limit; ++step) {
        const float free_next = free_z + 0.01 * (free_z - free_previous)
                              + gravity * time_step * time_step * time_step;
        free_previous = free_z;
        free_z = free_next;
        for (int i : active) {
            if (fixed[i]) continue;
            float force = 0;
            int adjacent = 0;
            neighbours(i, [&](int j) {
                if (!std::isfinite(ground[j])) return;
                force += (cloth[j] - cloth[i]) * stiffness * (fixed[j] ? 1.f : ratio);
                ++adjacent;
            });
            const float velocity = (gravity + adjacent * force) * time_step * time_step;
            float candidate = cloth[i] + 0.01 * (cloth[i] - previous[i]) + velocity * time_step;
            if (candidate <= -ground[i]) {
                candidate = -ground[i];
                contacts[i] = 1;
            }
            next[i] = candidate < previous[i] ? candidate : cloth[i];
            previous[i] = cloth[i];
        }
        for (int i : active) {
            fixed[i] = contacts[i];
            cloth[i] = next[i];
        }
    }
    for (int i : empty) cloth[i] = free_z;
    // Snapshot each pass to make the hard-scene smoothing deterministic on CPU.
    for (int pass = 0; smooth && pass < 5; ++pass) {
        for (int i = 0; i < count; ++i) {
            if (fixed[i]) continue;
            float sum = cloth[i];
            int n = 1;
            neighbours(i, [&](int j) { sum += cloth[j]; ++n; });
            next[i] = sum / n;
        }
        std::copy(next.begin(), next.end(), cloth);
    }
    for (int i = 0; i < count; ++i) cloth[i] = -cloth[i];
    return output;
}

PYBIND11_MODULE(offroad_cloth, module) {
    module.def("simulate", &simulate);
}
