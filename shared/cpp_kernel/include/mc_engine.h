#pragma once

/**
 * mc_engine.h - Hull-White 1-factor short-rate Monte Carlo path generator.
 *
 * Header-only. Uses only the STL (<random>, <vector>, <cmath>).
 *
 * SDE (under risk-neutral measure):
 *     dr_t = [theta(t) - a * r_t] dt + sigma dW_t
 *
 * Euler-Maruyama discretisation:
 *     r_{k+1} = r_k + (theta(t_k) - a * r_k) * dt + sigma * sqrt(dt) * Z_k
 *
 * theta(t) is passed as a piecewise-linear schedule (theta_times,
 * theta_vals). If a simulation time falls outside the provided range
 * the endpoints are clamped.
 *
 * Antithetic variates: when enabled, the second half of the paths use
 * the negated normal draws of the first half. This requires n_paths to
 * be even; if odd, the last path is simulated with a fresh draw.
 */

#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace pricing_kernel {

class MCEngine {
public:
    MCEngine(double a,
             double sigma,
             std::vector<double> theta_times,
             std::vector<double> theta_vals,
             double r0)
        : a_(a),
          sigma_(sigma),
          r0_(r0),
          theta_t_(std::move(theta_times)),
          theta_v_(std::move(theta_vals))
    {
        if (theta_t_.size() != theta_v_.size()) {
            throw std::invalid_argument(
                "MCEngine: theta_times and theta_vals must have the same length");
        }
        if (theta_t_.empty()) {
            throw std::invalid_argument(
                "MCEngine: theta schedule must have at least one point");
        }
        if (sigma_ < 0.0) {
            throw std::invalid_argument("MCEngine: sigma must be non-negative");
        }
    }

    /**
     * Simulate Hull-White 1F short-rate paths.
     *
     * Returns a (n_paths x (n_steps + 1)) matrix of short-rate values.
     * Column 0 is r0 for every path.
     *
     * @param n_paths    number of Monte Carlo paths
     * @param n_steps    number of Euler time steps
     * @param dt         time step size (years)
     * @param seed       RNG seed
     * @param antithetic use antithetic variates (requires even n_paths; odd
     *                   path counts fall back to fresh draws for the last row)
     */
    std::vector<std::vector<double>> simulate(
        int n_paths,
        int n_steps,
        double dt,
        uint64_t seed = 42,
        bool antithetic = true) const
    {
        if (n_paths <= 0) {
            throw std::invalid_argument("MCEngine::simulate: n_paths must be > 0");
        }
        if (n_steps <= 0) {
            throw std::invalid_argument("MCEngine::simulate: n_steps must be > 0");
        }
        if (dt <= 0.0) {
            throw std::invalid_argument("MCEngine::simulate: dt must be > 0");
        }

        std::vector<std::vector<double>> paths(
            n_paths, std::vector<double>(n_steps + 1, 0.0));
        for (int p = 0; p < n_paths; ++p) {
            paths[p][0] = r0_;
        }

        const double sqrt_dt = std::sqrt(dt);

        std::mt19937_64 rng(seed);
        std::normal_distribution<double> normal(0.0, 1.0);

        if (antithetic) {
            const int half = n_paths / 2;
            // Pre-draw a (half x n_steps) matrix of normals; the second
            // half uses the negation.
            std::vector<std::vector<double>> Z(
                half, std::vector<double>(n_steps, 0.0));
            for (int p = 0; p < half; ++p) {
                for (int k = 0; k < n_steps; ++k) {
                    Z[p][k] = normal(rng);
                }
            }

            // Integrate both halves path by path.
            for (int p = 0; p < half; ++p) {
                double r_pos = r0_;
                double r_neg = r0_;
                for (int k = 0; k < n_steps; ++k) {
                    const double t_k = k * dt;
                    const double drift = (theta(t_k) - a_ * r_pos) * dt;
                    const double drift_n = (theta(t_k) - a_ * r_neg) * dt;
                    const double diffusion = sigma_ * sqrt_dt * Z[p][k];
                    r_pos = r_pos + drift + diffusion;
                    r_neg = r_neg + drift_n - diffusion;
                    paths[p][k + 1] = r_pos;
                    paths[half + p][k + 1] = r_neg;
                }
            }

            // Odd leftover: simulate a fresh path with independent draws.
            if (n_paths % 2 == 1) {
                double r = r0_;
                for (int k = 0; k < n_steps; ++k) {
                    const double t_k = k * dt;
                    const double z = normal(rng);
                    r = r + (theta(t_k) - a_ * r) * dt + sigma_ * sqrt_dt * z;
                    paths[n_paths - 1][k + 1] = r;
                }
            }
        } else {
            for (int p = 0; p < n_paths; ++p) {
                double r = r0_;
                for (int k = 0; k < n_steps; ++k) {
                    const double t_k = k * dt;
                    const double z = normal(rng);
                    r = r + (theta(t_k) - a_ * r) * dt + sigma_ * sqrt_dt * z;
                    paths[p][k + 1] = r;
                }
            }
        }

        return paths;
    }

    // --- accessors (useful for Python bindings / introspection) -----------
    double a() const { return a_; }
    double sigma() const { return sigma_; }
    double r0() const { return r0_; }
    const std::vector<double>& theta_times() const { return theta_t_; }
    const std::vector<double>& theta_values() const { return theta_v_; }

private:
    double a_;
    double sigma_;
    double r0_;
    std::vector<double> theta_t_;
    std::vector<double> theta_v_;

    /** Piecewise-linear interpolation of theta(t) with flat extrapolation. */
    double theta(double t) const {
        const size_t n = theta_t_.size();
        if (t <= theta_t_.front()) return theta_v_.front();
        if (t >= theta_t_.back())  return theta_v_.back();

        // Binary search for the bracketing interval.
        size_t lo = 0;
        size_t hi = n - 1;
        while (hi - lo > 1) {
            const size_t mid = (lo + hi) / 2;
            if (theta_t_[mid] <= t) lo = mid;
            else hi = mid;
        }
        const double t0 = theta_t_[lo];
        const double t1 = theta_t_[hi];
        const double w = (t - t0) / (t1 - t0);
        return theta_v_[lo] * (1.0 - w) + theta_v_[hi] * w;
    }
};

} // namespace pricing_kernel
