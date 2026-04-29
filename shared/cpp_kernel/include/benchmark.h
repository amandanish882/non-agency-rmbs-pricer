#pragma once

/**
 * benchmark.h - Small std::chrono-based timer utility for the RMBS
 * pricing kernel.
 *
 * Header-only; uses only <chrono>, <algorithm>, <numeric>, <vector>.
 *
 * Typical use:
 *
 *     BenchmarkResult bench([]() {
 *         // code under test
 *     }, 1000);
 *
 * The harness runs the supplied callable `iterations` times, measures
 * each iteration with high_resolution_clock, and returns a summary.
 */

#include <algorithm>
#include <chrono>
#include <numeric>
#include <vector>

namespace pricing_kernel {

/**
 * BenchmarkResult: summary statistics from a timed benchmark run.
 *
 * All latencies in microseconds (us).
 */
struct BenchmarkResult {
    double mean_us;
    double p50_us;
    double p99_us;
    double min_us;
    double max_us;
    int    iterations;
};

/**
 * Run a callable `iterations` times and return summary latency stats.
 *
 * The callable is invoked in a tight loop; each call is independently
 * timed via std::chrono::high_resolution_clock. A `volatile` sink is
 * NOT applied - callers should guard against dead-code elimination
 * inside the callable itself if needed.
 */
template <typename Fn>
inline BenchmarkResult run_benchmark(Fn&& fn, int iterations = 1000) {
    using clock = std::chrono::high_resolution_clock;

    std::vector<double> latencies_us;
    latencies_us.reserve(static_cast<size_t>(iterations));

    for (int i = 0; i < iterations; ++i) {
        auto t0 = clock::now();
        fn();
        auto t1 = clock::now();
        const double elapsed_us =
            std::chrono::duration<double, std::micro>(t1 - t0).count();
        latencies_us.push_back(elapsed_us);
    }

    if (latencies_us.empty()) {
        return BenchmarkResult{0.0, 0.0, 0.0, 0.0, 0.0, 0};
    }

    std::sort(latencies_us.begin(), latencies_us.end());

    const double sum =
        std::accumulate(latencies_us.begin(), latencies_us.end(), 0.0);
    const double mean = sum / static_cast<double>(iterations);

    int p50_idx = static_cast<int>(iterations * 0.50);
    int p99_idx = static_cast<int>(iterations * 0.99);
    p50_idx = std::min(p50_idx, iterations - 1);
    p99_idx = std::min(p99_idx, iterations - 1);

    BenchmarkResult result;
    result.mean_us    = mean;
    result.p50_us     = latencies_us[static_cast<size_t>(p50_idx)];
    result.p99_us     = latencies_us[static_cast<size_t>(p99_idx)];
    result.min_us     = latencies_us.front();
    result.max_us     = latencies_us.back();
    result.iterations = iterations;
    return result;
}

} // namespace pricing_kernel
