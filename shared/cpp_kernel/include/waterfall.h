#pragma once

/**
 * waterfall.h - RMBS tranche cashflow waterfall engine.
 *
 * Header-only. Implements a simplified but realistic agency / PLS
 * sequential-pay waterfall with OC/IC triggers:
 *
 *   - Interest is paid top-down (most senior first) at each tranche's
 *     coupon rate on its current outstanding balance.
 *   - Principal:
 *       * If the OC trigger FAILS (overcollateralisation below target),
 *         principal is applied SEQUENTIALLY (senior-first) - this is the
 *         standard failure mode of step-up / turbo structures.
 *       * If the OC trigger PASSES, principal is distributed PRO-RATA
 *         across tranches by current balance.
 *   - Losses are allocated BOTTOM-UP (most subordinate first).
 *
 * Inputs
 *   pool_cfs[m]     = {scheduled principal, prepay principal, loss} for month m
 *   interest_cfs[m] = gross scheduled interest collected in month m
 *
 * Output
 *   result[m][t] = {interest_paid, principal_paid, loss_allocated}
 *                 for tranche t in month m.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace pricing_kernel {

struct TrancheSpec {
    double initial_balance;   ///< starting notional of the tranche
    double coupon;            ///< per-annum coupon rate (decimal, e.g. 0.05)
    int    seniority;         ///< 0 = most senior; higher = more subordinate

    TrancheSpec() = default;
    TrancheSpec(double bal, double cpn, int sen)
        : initial_balance(bal), coupon(cpn), seniority(sen) {}
};

struct Triggers {
    double oc_target;  ///< overcollateralisation target (e.g. 0.05 = 5%)
    double ic_target;  ///< interest-coverage target   (e.g. 1.20 = 1.2x)

    Triggers() : oc_target(0.0), ic_target(0.0) {}
    Triggers(double oc, double ic) : oc_target(oc), ic_target(ic) {}
};

class WaterfallEngine {
public:
    WaterfallEngine(std::vector<TrancheSpec> tranches, Triggers triggers)
        : tranches_(std::move(tranches)), triggers_(triggers)
    {
        if (tranches_.empty()) {
            throw std::invalid_argument(
                "WaterfallEngine: at least one tranche required");
        }
        // Sort by seniority ascending: index 0 is most senior.
        std::sort(tranches_.begin(), tranches_.end(),
                  [](const TrancheSpec& a, const TrancheSpec& b) {
                      return a.seniority < b.seniority;
                  });
    }

    /**
     * Run the waterfall for the supplied pool cashflow schedule.
     *
     * @param pool_cfs     per-month pool cashflows {sched_prin, prepay, loss}
     * @param interest_cfs per-month pool scheduled interest (same length)
     *
     * @return nested vector result[m][t] = {int_paid, prin_paid, loss_alloc}
     */
    std::vector<std::vector<std::vector<double>>> run(
        const std::vector<std::array<double, 3>>& pool_cfs,
        const std::vector<double>& interest_cfs) const
    {
        const size_t n_months = pool_cfs.size();
        if (interest_cfs.size() != n_months) {
            throw std::invalid_argument(
                "WaterfallEngine::run: interest_cfs length must match pool_cfs");
        }

        const size_t n_tr = tranches_.size();

        // Running tranche balances.
        std::vector<double> balances(n_tr, 0.0);
        for (size_t t = 0; t < n_tr; ++t) {
            balances[t] = tranches_[t].initial_balance;
        }

        // Result tensor: [n_months][n_tranches][3].
        std::vector<std::vector<std::vector<double>>> out(
            n_months,
            std::vector<std::vector<double>>(
                n_tr, std::vector<double>(3, 0.0)));

        for (size_t m = 0; m < n_months; ++m) {
            const double sched_prin = pool_cfs[m][0];
            const double prepay     = pool_cfs[m][1];
            const double loss       = pool_cfs[m][2];
            const double interest   = interest_cfs[m];

            // -----------------------------------------------------------
            // 1. Allocate LOSSES bottom-up (most subordinate first).
            //    Writes down balances before interest/principal pays.
            // -----------------------------------------------------------
            double remaining_loss = loss;
            for (size_t i = 0; i < n_tr && remaining_loss > 0.0; ++i) {
                const size_t t = n_tr - 1 - i;  // bottom-up
                const double absorb = std::min(balances[t], remaining_loss);
                balances[t] -= absorb;
                out[m][t][2] = absorb;
                remaining_loss -= absorb;
            }

            // -----------------------------------------------------------
            // 2. Pay INTEREST top-down using collected pool interest.
            //    Any shortfall is simply unpaid (not rolled here; that's
            //    a P&I advance / IIC feature left for a later iteration).
            // -----------------------------------------------------------
            double int_available = interest;
            for (size_t t = 0; t < n_tr && int_available > 0.0; ++t) {
                const double due = balances[t] * tranches_[t].coupon / 12.0;
                const double pay = std::min(due, int_available);
                out[m][t][0] = pay;
                int_available -= pay;
            }

            // -----------------------------------------------------------
            // 3. Evaluate the OC trigger.
            //    OC test: (sum(balances) - senior_balance) / senior_balance
            //    is NOT a great generic measure; we use the common definition
            //    (Pool / Senior balance) - 1 >= oc_target.
            //    For a pass-through style structure we take "pool balance" as
            //    the total of all tranche balances (i.e. collateral still
            //    outstanding after loss allocation).
            //    In simplified form: OC passes iff
            //        sum(balances) >= (1 + oc_target) * balances[0]
            //    and IC passes iff
            //        interest >= ic_target * senior_due
            //    (IC is informational here; OC drives the pay mode.)
            // -----------------------------------------------------------
            double pool_bal = 0.0;
            for (size_t t = 0; t < n_tr; ++t) pool_bal += balances[t];

            const double senior_bal = balances[0];
            const bool oc_pass =
                (senior_bal <= 0.0) ||
                (pool_bal >= (1.0 + triggers_.oc_target) * senior_bal);

            // -----------------------------------------------------------
            // 4. Pay PRINCIPAL.
            // -----------------------------------------------------------
            double prin_available = sched_prin + prepay;

            if (!oc_pass) {
                // Sequential: senior first.
                for (size_t t = 0; t < n_tr && prin_available > 0.0; ++t) {
                    const double pay = std::min(balances[t], prin_available);
                    balances[t] -= pay;
                    out[m][t][1] = pay;
                    prin_available -= pay;
                }
            } else {
                // Pro-rata by current balance.
                double total_bal = 0.0;
                for (size_t t = 0; t < n_tr; ++t) total_bal += balances[t];

                if (total_bal <= 0.0) {
                    // Degenerate case: nothing outstanding.
                    // Principal payments are zero across the stack.
                } else if (prin_available >= total_bal) {
                    // Enough principal to retire everyone; pay everyone off.
                    for (size_t t = 0; t < n_tr; ++t) {
                        out[m][t][1] = balances[t];
                        balances[t] = 0.0;
                    }
                    // Any excess (over-collateralisation release) just sits
                    // unmodelled here - could be distributed to residual.
                } else {
                    for (size_t t = 0; t < n_tr; ++t) {
                        const double share = prin_available * (balances[t] / total_bal);
                        const double pay = std::min(balances[t], share);
                        balances[t] -= pay;
                        out[m][t][1] = pay;
                    }
                }
            }
        }

        return out;
    }

    // --- accessors -------------------------------------------------------
    const std::vector<TrancheSpec>& tranches() const { return tranches_; }
    const Triggers& triggers() const { return triggers_; }

private:
    std::vector<TrancheSpec> tranches_;
    Triggers triggers_;
};

} // namespace pricing_kernel
