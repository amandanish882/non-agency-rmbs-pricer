/**
 * pybind11 bindings for the RMBS pricing_kernel C++ library.
 *
 * Exposes:
 *   - MCEngine          : Hull-White 1F short-rate MC path generator
 *   - TrancheSpec       : tranche definition struct
 *   - Triggers          : OC/IC trigger thresholds
 *   - WaterfallEngine   : sequential/pro-rata tranche cashflow waterfall
 *
 * Module name: `pricing_kernel` (imported from Python as
 * `import pricing_kernel`).
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "../include/mc_engine.h"
#include "../include/waterfall.h"

namespace py = pybind11;
using namespace pricing_kernel;

PYBIND11_MODULE(pricing_kernel, m) {
    m.doc() = "C++ pricing kernel for the RMBS OAS platform "
              "(Hull-White 1F MC + tranche waterfall).";

    // -----------------------------------------------------------------------
    // MCEngine - Hull-White 1F short-rate path generator
    // -----------------------------------------------------------------------
    py::class_<MCEngine>(m, "MCEngine",
        "Hull-White 1-factor short-rate Monte Carlo engine.\n\n"
        "SDE: dr_t = (theta(t) - a*r_t) dt + sigma dW_t\n"
        "theta(t) is piecewise linear, passed as (theta_times, theta_vals).")
        .def(py::init<double, double,
                      std::vector<double>, std::vector<double>,
                      double>(),
             py::arg("a"),
             py::arg("sigma"),
             py::arg("theta_times"),
             py::arg("theta_vals"),
             py::arg("r0"),
             "Construct an MCEngine.\n\n"
             "  a            : mean-reversion speed\n"
             "  sigma        : short-rate volatility\n"
             "  theta_times  : piecewise-linear theta schedule times\n"
             "  theta_vals   : piecewise-linear theta schedule values\n"
             "  r0           : initial short rate")
        .def("simulate", &MCEngine::simulate,
             py::arg("n_paths"),
             py::arg("n_steps"),
             py::arg("dt"),
             py::arg("seed") = 42,
             py::arg("antithetic") = true,
             "Simulate Hull-White short-rate paths.\n\n"
             "Returns a list of n_paths lists, each of length n_steps+1.\n"
             "Column 0 is r0 on every path. Antithetic variates pair the\n"
             "first n_paths/2 paths with their negated Brownian draws.")
        .def_property_readonly("a",     &MCEngine::a)
        .def_property_readonly("sigma", &MCEngine::sigma)
        .def_property_readonly("r0",    &MCEngine::r0)
        .def("__repr__", [](const MCEngine& e) {
            return "MCEngine(a=" + std::to_string(e.a()) +
                   ", sigma=" + std::to_string(e.sigma()) +
                   ", r0=" + std::to_string(e.r0()) + ")";
        });

    // -----------------------------------------------------------------------
    // TrancheSpec
    // -----------------------------------------------------------------------
    py::class_<TrancheSpec>(m, "TrancheSpec",
        "Specification for a single RMBS tranche.")
        .def(py::init<>(), "Default constructor.")
        .def(py::init<double, double, int>(),
             py::arg("initial_balance"),
             py::arg("coupon"),
             py::arg("seniority"),
             "Construct a TrancheSpec.\n\n"
             "  initial_balance : starting notional\n"
             "  coupon          : per-annum coupon rate (decimal)\n"
             "  seniority       : 0 = most senior; higher = more subordinate")
        .def_readwrite("initial_balance", &TrancheSpec::initial_balance)
        .def_readwrite("coupon",          &TrancheSpec::coupon)
        .def_readwrite("seniority",       &TrancheSpec::seniority)
        .def("__repr__", [](const TrancheSpec& t) {
            return "TrancheSpec(bal=" + std::to_string(t.initial_balance) +
                   ", cpn=" + std::to_string(t.coupon) +
                   ", sen=" + std::to_string(t.seniority) + ")";
        });

    // -----------------------------------------------------------------------
    // Triggers
    // -----------------------------------------------------------------------
    py::class_<Triggers>(m, "Triggers",
        "OC/IC trigger thresholds.")
        .def(py::init<>(), "Default constructor (both targets = 0).")
        .def(py::init<double, double>(),
             py::arg("oc_target"),
             py::arg("ic_target"),
             "Construct Triggers(oc_target, ic_target).")
        .def_readwrite("oc_target", &Triggers::oc_target)
        .def_readwrite("ic_target", &Triggers::ic_target)
        .def("__repr__", [](const Triggers& t) {
            return "Triggers(oc=" + std::to_string(t.oc_target) +
                   ", ic=" + std::to_string(t.ic_target) + ")";
        });

    // -----------------------------------------------------------------------
    // WaterfallEngine
    // -----------------------------------------------------------------------
    py::class_<WaterfallEngine>(m, "WaterfallEngine",
        "Sequential / pro-rata tranche cashflow waterfall with OC/IC triggers.\n\n"
        "Pay rules:\n"
        "  - Losses: bottom-up (most subordinate first)\n"
        "  - Interest: top-down (most senior first)\n"
        "  - Principal: sequential if OC trigger fails; pro-rata if it passes")
        .def(py::init<std::vector<TrancheSpec>, Triggers>(),
             py::arg("tranches"),
             py::arg("triggers"),
             "Construct a WaterfallEngine from a list of TrancheSpecs and "
             "a Triggers object.")
        .def("run", &WaterfallEngine::run,
             py::arg("pool_cfs"),
             py::arg("interest_cfs"),
             "Run the waterfall for the given pool cashflow schedule.\n\n"
             "pool_cfs     : list of [scheduled_prin, prepay_prin, loss] per month\n"
             "interest_cfs : list of gross scheduled interest per month (same length)\n\n"
             "Returns nested list result[m][t] = [int_paid, prin_paid, loss_alloc].")
        .def_property_readonly("tranches", &WaterfallEngine::tranches)
        .def_property_readonly("triggers", &WaterfallEngine::triggers)
        .def("__repr__", [](const WaterfallEngine& w) {
            return "WaterfallEngine(n_tranches=" +
                   std::to_string(w.tranches().size()) + ")";
        });
}
