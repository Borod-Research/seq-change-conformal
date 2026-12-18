#include <borod/seq_change_conformal.hpp>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstddef>
#include <vector>

namespace nb = nanobind;

NB_MODULE(_scc_core, m) {
    m.doc() = "C++20 core for Borod Research seq-change-conformal";

    m.def("run_change_aware_aci",
          [](nb::ndarray<const double, nb::ndim<1>, nb::c_contig> y_hat,
             nb::ndarray<const double, nb::ndim<1>, nb::c_contig> y_obs,
             double target_alpha,
             double aci_gamma,
             double cusum_lambda,
             double cusum_alpha,
             double scale_estimate) {
              const std::size_t n = y_hat.shape(0);
              if (y_obs.shape(0) != n) {
                  throw std::invalid_argument("y_hat and y_obs must have the same length");
              }

              auto* radii = new double[n];
              auto* alarms = new bool[n];
              auto* covered = new bool[n];
              auto* log_wealth = new double[n];

              borod::ChangeAwareConformalPredictor<128> model(
                  target_alpha, aci_gamma, cusum_lambda, cusum_alpha, scale_estimate);

              const double* yh_ptr = y_hat.data();
              const double* yo_ptr = y_obs.data();

              for (std::size_t i = 0; i < n; ++i) {
                  const auto res = model.step(yh_ptr[i], yo_ptr[i]);
                  radii[i] = res.radius;
                  alarms[i] = res.change_alarm;
                  covered[i] = res.covered;
                  log_wealth[i] = res.log_wealth;
              }

              nb::capsule del_r(radii, [](void* p) noexcept { delete[] static_cast<double*>(p); });
              nb::capsule del_a(alarms, [](void* p) noexcept { delete[] static_cast<bool*>(p); });
              nb::capsule del_c(covered, [](void* p) noexcept { delete[] static_cast<bool*>(p); });
              nb::capsule del_w(log_wealth, [](void* p) noexcept { delete[] static_cast<double*>(p); });

              nb::dict out;
              out["radius"] = nb::ndarray<nb::numpy, double, nb::ndim<1>>(radii, {n}, del_r);
              out["alarm"] = nb::ndarray<nb::numpy, bool, nb::ndim<1>>(alarms, {n}, del_a);
              out["covered"] = nb::ndarray<nb::numpy, bool, nb::ndim<1>>(covered, {n}, del_c);
              out["log_wealth"] = nb::ndarray<nb::numpy, double, nb::ndim<1>>(log_wealth, {n}, del_w);
              return out;
          },
          nb::arg("y_hat"),
          nb::arg("y_obs"),
          nb::arg("target_alpha") = 0.05,
          nb::arg("aci_gamma") = 0.02,
          nb::arg("cusum_lambda") = 0.5,
          nb::arg("cusum_alpha") = 0.01,
          nb::arg("scale_estimate") = 1.0);
}
