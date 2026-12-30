// CPU translation of fusion/csf_gpu.py in the bundled elevation_mapping_cupy.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <pybind11/numpy.h>

namespace py = pybind11;

py::array_t<float> simulate(py::array_t<float, py::array::c_style> heights,
                            float minimum_z, float time_step, int rigidness, int iterations, bool smooth,
                            py::object checkpoint) {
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
    // Geometry is immutable. Keep the original accumulation order of springs.
    struct Node {
        int index;
        std::array<int, 4> springs;
        int degree;
    };
    std::vector<Node> active;
    std::vector<int> empty;
    for (int i = 0; i < count; ++i) {
        Node node{i, {}, 0};
        neighbours(i, [&](int j) {
            if (std::isfinite(ground[j])) node.springs[node.degree++] = j;
        });
        if (node.degree || std::isfinite(ground[i])) active.push_back(node);
        else empty.push_back(i);
    }
    float free_z = initial;
    float free_previous = initial;
    const int limit = std::min<double>(iterations, std::round(4.0 / std::abs(gravity * std::pow(time_step, 3))));
    const bool adaptive = !checkpoint.is_none();
    if (adaptive && smooth) throw py::value_error("Adaptive CSF requires unsmoothed cloth");
    for (int step = 0; step < limit; ++step) {
        const float free_next = free_z + 0.01 * (free_z - free_previous)
                              + gravity * time_step * time_step * time_step;
        free_previous = free_z;
        free_z = free_next;
        for (const auto& node : active) {
            const int i = node.index;
            float force = 0;
            const int adjacent = node.degree;
            for (int k = 0; k < adjacent; ++k) {
                const int j = node.springs[k];
                force += (cloth[j] - cloth[i]) * stiffness * (fixed[j] ? 1.f : ratio);
            }
            const float velocity = (gravity + adjacent * force) * time_step * time_step;
            float candidate = cloth[i] + 0.01 * (cloth[i] - previous[i]) + velocity * time_step;
            if (candidate <= -ground[i]) {
                candidate = -ground[i];
                contacts[i] = 1;
            }
            next[i] = candidate < previous[i] ? candidate : cloth[i];
            previous[i] = cloth[i];
        }
        // A contact is permanent. Fixed nodes remain readable by their springs.
        size_t remaining = 0;
        for (size_t k = 0; k < active.size(); ++k) {
            const int i = active[k].index;
            fixed[i] = contacts[i];
            cloth[i] = next[i];
            if (!fixed[i]) {
                if (remaining != k) active[remaining] = active[k];
                ++remaining;
            }
        }
        active.resize(remaining);
        // Supply a separate snapshot in world Z; the integrator stays untouched.
        const int steps = step + 1;
        if (adaptive && (steps == limit || (steps >= 100 && steps % 20 == 0))) {
            for (int i : empty) cloth[i] = free_z;
            py::array_t<float> snapshot({static_cast<int>(heights.shape(0)), width});
            auto* z = snapshot.mutable_data();
            for (int i = 0; i < count; ++i) z[i] = -cloth[i];
            if (checkpoint(steps, snapshot).cast<bool>()) break;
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

// Equivalent to numpy.maximum.at / minimum.at for finite measurements.
// Repeated bins are reduced in scan order, including ties.
using Indices = py::array_t<py::ssize_t, py::array::forcecast>;
using Values = py::array_t<float, py::array::forcecast>;
py::array_t<float> raster(int height, int width, Indices rows, Indices cols,
                          Values values, bool highest) {
    auto y = rows.unchecked<1>();
    auto x = cols.unchecked<1>();
    auto z = values.unchecked<1>();
    if (height <= 0 || width <= 0 || static_cast<long long>(height)*width > 1000000 ||
        y.size() != x.size() || x.size() != z.size())
        throw py::value_error("Invalid raster dimensions");
    py::array_t<float> out({height, width});
    float* data = out.mutable_data();
    std::fill_n(data, out.size(), highest ? -INFINITY : INFINITY);
    for (py::ssize_t i = 0; i < z.size(); ++i) {
        if (x(i) < 0 || y(i) < 0 || x(i) >= width || y(i) >= height)
            throw py::value_error("Raster index out of bounds");
        float& cell = data[y(i)*width + x(i)];
        if (highest ? z(i) >= cell : z(i) <= cell) cell = z(i);
    }
    return out;
}

PYBIND11_MODULE(offroad_cloth, module) {
    module.def("raster", &raster);
    module.def("simulate", &simulate, py::arg("heights"), py::arg("minimum_z"),
               py::arg("time_step"), py::arg("rigidness"), py::arg("iterations"),
               py::arg("smooth"), py::arg("checkpoint") = py::none());
}
