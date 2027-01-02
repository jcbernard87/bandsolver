#include "bandsolver/integrate.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <string>
#include <utility>

#include "bandsolver/factor.hpp"

namespace bandsolver {

namespace {

struct Point {
    double t;
    std::vector<double> y;
};

// Lagrange extrapolation through the given points, evaluated at time T.
void extrapolate(const std::deque<Point>& pts, std::size_t count, double T, std::vector<double>& out) {
    const std::size_t N = out.size(), m = pts.size();
    std::fill(out.begin(), out.end(), 0.0);
    for (std::size_t i = m - count; i < m; ++i) {
        double L = 1.0;
        for (std::size_t k = m - count; k < m; ++k)
            if (k != i) L *= (T - pts[k].t) / (pts[i].t - pts[k].t);
        for (std::size_t q = 0; q < N; ++q) out[q] += L * pts[i].y[q];
    }
}

bool valid(int n, int nj, const DaeResidual& residual, double t0, const double* c0, const std::vector<double>& t_out,
           const std::vector<char>& algebraic, const IntegratorOptions& o) {
    if (n < 1 || nj < 3 || !residual || !c0 || t_out.empty()) return false;
    if (!algebraic.empty() && algebraic.size() != static_cast<std::size_t>(n) * nj) return false;
    for (std::size_t k = 0; k < t_out.size(); ++k)
        if (!(t_out[k] > (k ? t_out[k - 1] : t0))) return false;
    // Written so that a NaN option fails.
    const bool tolerances = o.rtol >= 0 && o.atol >= 0 && !(o.rtol == 0 && o.atol == 0);
    const bool steps = o.dt0 >= 0 && o.dt_min >= 0 && o.dt_max >= 0 && !(o.dt_max > 0 && o.dt_min > o.dt_max) &&
                       (o.adaptive || o.dt > 0) && o.max_steps >= 1;
    const bool newton = o.max_newton_iter >= 1 && o.newton_tol > 0 && o.reuse_alpha_change >= 0 &&
                        o.fd.rel_step > 0 && o.fd.typical > 0;
    return (o.max_order == 1 || o.max_order == 2) && tolerances && steps && newton;
}

// The state of one integration. run() repeats: choose the step, predict, solve by Newton, test the
// error, then accept the step or retry with a smaller one.
class Stepper {
public:
    Stepper(int n, int nj, const DaeResidual& residual, const DaeJacobian& jacobian, double t0, const double* c0,
            const double* cdot0, const std::vector<double>& t_out, const std::vector<char>& algebraic,
            const IntegratorOptions& opts, IntegrationResult& result)
        : n_(n), nj_(nj), N_(static_cast<std::size_t>(n) * nj), residual_(residual), jacobian_(jacobian),
          t_out_(t_out), algebraic_(algebraic), o_(opts), res_(result),
          eps_t_(64 * std::numeric_limits<double>::epsilon() * std::max(std::abs(t0), std::abs(t_out.back()))),
          ydot_(N_, 0.0), beta_(N_), pred_(N_), c_(N_), cdot_(N_), F_(N_), dc_(N_), w_(N_), J_(n, nj) {
        hist_.push_back({t0, std::vector<double>(c0, c0 + N_)});
        if (cdot0) std::copy(cdot0, cdot0 + N_, ydot_.begin());
        const double span = t_out.back() - t0;
        h_ = o_.adaptive ? (o_.dt0 > 0 ? o_.dt0 : span * 1e-4) : o_.dt;
        if (o_.dt_max > 0) h_ = std::min(h_, o_.dt_max);
    }

    void run() {
        while (!(hist_.back().t >= t_out_.back() - eps_t_)) {
            if (res_.stats.steps >= o_.max_steps) return stop(Status::not_converged, "max_steps reached");
            choose_step();
            bdf_coefficients();
            const double error_constant = predict();

            const Status st = newton_step();
            if (st != Status::ok) {
                ++res_.stats.rejected_newton;
                have_fac_ = false;
                h_ = hstep_ * 0.25;
                if (too_small(h_) || !o_.adaptive)
                    return stop(st, st == Status::not_converged ? "Newton failed to converge"
                                                                : std::string("iteration matrix: ") + to_string(st));
                continue;
            }

            for (std::size_t i = 0; i < N_; ++i) dc_[i] = error_constant * (c_[i] - pred_[i]);
            const double err = wrms(dc_, true);
            const double expo = 1.0 / (order_ + 1);
            if (o_.adaptive && err > 1.0) {
                ++res_.stats.rejected_error;
                h_ = hstep_ * std::max(0.2, 0.9 * std::pow(err, -expo));
                if (too_small(h_)) return stop(Status::not_converged, "step size underflow");
                continue;
            }
            accept();
            if (o_.adaptive) {
                const double grow = err > 0 ? std::min(2.0, std::max(0.2, 0.9 * std::pow(err, -expo))) : 2.0;
                h_ = (hits_output_ ? std::max(h_, hstep_) : hstep_) * grow;
                if (o_.dt_max > 0) h_ = std::min(h_, o_.dt_max);
            } else {
                h_ = o_.dt;
            }
        }
    }

private:
    void stop(Status status, const std::string& message) {
        res_.status = status;
        res_.message = message;
    }

    bool too_small(double h) const { return (o_.dt_min > 0 && h < o_.dt_min) || h < eps_t_; }

    // Sets hstep_, tn_ and hits_output_: a step of h_, shortened to land exactly on the next output time.
    // A relative slack absorbs round-off in the accumulated time, so fixed steps that divide the interval
    // never leave a sliver.
    void choose_step() {
        const double t = hist_.back().t, target = t_out_[next_out_];
        hstep_ = h_;
        hits_output_ = t + hstep_ * (1 + 1e-9) >= target - eps_t_;
        if (hits_output_) hstep_ = target - t;
        tn_ = t + hstep_;
    }

    // Sets order_, alpha_ and beta_: cdot = alpha c + beta.
    void bdf_coefficients() {
        const std::vector<double>& cur = hist_.back().y;
        order_ = std::min<int>(o_.max_order, static_cast<int>(hist_.size()));
        const double omega = h_prev_ > 0 ? hstep_ / h_prev_ : 1.0;
        if (order_ == 2 && omega > 2.4) order_ = 1;   // variable-step BDF2 zero-stability limit (1 + sqrt 2)
        if (order_ == 1) {
            alpha_ = 1.0 / hstep_;
            for (std::size_t i = 0; i < N_; ++i) beta_[i] = -cur[i] / hstep_;
        } else {
            const std::vector<double>& prev = hist_[hist_.size() - 2].y;
            alpha_ = (1 + 2 * omega) / ((1 + omega) * hstep_);
            for (std::size_t i = 0; i < N_; ++i)
                beta_[i] = (-(1 + omega) * cur[i] + omega * omega / (1 + omega) * prev[i]) / hstep_;
        }
    }

    // Sets pred_ (from order + 1 points when available) and the error weights w_; returns the
    // predictor's error constant.
    double predict() {
        const std::vector<double>& cur = hist_.back().y;
        for (std::size_t i = 0; i < N_; ++i) w_[i] = 1.0 / (o_.atol + o_.rtol * std::abs(cur[i]));
        const std::size_t points = static_cast<std::size_t>(order_) + 1;
        if (hist_.size() >= points) {
            extrapolate(hist_, points, tn_, pred_);
            return order_ == 1 ? 1.0 / 3.0 : 2.0 / 11.0;
        }
        for (std::size_t i = 0; i < N_; ++i) pred_[i] = cur[i] + hstep_ * ydot_[i];
        return 0.5;
    }

    // Solves for c_ at tn_. Returns ok, not_converged, or the status of a failed factorization (a
    // smaller step may help there too).
    //
    // Attempt 0 uses the current factorization if it may be reused, attempt 1 a fresh Jacobian.
    // Fixed-step mode cannot shrink the step, so it gets a final attempt with a fresh Jacobian and
    // 5x the Newton iterations (e.g. an inconsistent algebraic start).
    Status newton_step() {
        if (!o_.jacobian_reuse || !have_fac_ || std::abs(alpha_ / alpha_fac_ - 1) > o_.reuse_alpha_change)
            have_fac_ = false;
        const bool fresh = !have_fac_;
        c_ = pred_;
        Status st = iterate(o_.max_newton_iter);
        if (st != Status::not_converged || (o_.adaptive && fresh)) return st;
        st = retry(o_.max_newton_iter);
        if (st != Status::not_converged || o_.adaptive) return st;
        return retry(5 * o_.max_newton_iter);
    }

    Status retry(int max_iter) {
        have_fac_ = false;
        c_ = pred_;
        return iterate(max_iter);
    }

    Status iterate(int max_iter) {
        double del_prev = 0;
        for (int k = 0; k < max_iter; ++k) {
            for (std::size_t i = 0; i < N_; ++i) cdot_[i] = alpha_ * c_[i] + beta_[i];
            if (!have_fac_ || !o_.jacobian_reuse) {
                const Status st = factor_jacobian();
                if (st != Status::ok) return st;
            }
            residual_(tn_, c_.data(), cdot_.data(), F_.data());
            ++res_.stats.residual_evaluations;
            ++res_.stats.newton_iterations;
            for (auto& v : F_) v = -v;
            if (fac_.solve(F_.data(), dc_.data()).status != Status::ok) return Status::not_converged;
            // A factorization made at alpha_fac_ approximates alpha_: rescale (as in IDA).
            const double scale = 2.0 / (1.0 + alpha_ / alpha_fac_);
            for (std::size_t i = 0; i < N_; ++i) c_[i] += scale * dc_[i];
            for (auto& v : dc_) v *= scale;
            const double del = wrms(dc_, false);
            if (k == 0) {
                if (del <= 0.1 * o_.newton_tol) return Status::ok;
            } else {
                const double rate = del / del_prev;
                if (rate > 0.9) return Status::not_converged;
                if (rate / (1 - rate) * del <= o_.newton_tol) return Status::ok;
            }
            del_prev = del;
            if (!std::isfinite(del)) return Status::not_converged;
        }
        return Status::not_converged;
    }

    // Evaluates and factors dF/dc + alpha dF/dcdot at c_, cdot_.
    Status factor_jacobian() {
        J_.set_zero();
        if (jacobian_) {
            jacobian_(tn_, c_.data(), cdot_.data(), alpha_, J_);
        } else {
            auto r = [&](const double* x, double* Fx) {
                std::vector<double> xd(N_);
                for (std::size_t i = 0; i < N_; ++i) xd[i] = alpha_ * x[i] + beta_[i];
                residual_(tn_, x, xd.data(), Fx);
            };
            res_.stats.residual_evaluations += fd_jacobian(n_, nj_, r, c_.data(), J_, o_.fd);
        }
        ++res_.stats.jacobian_evaluations;
        fac_ = factor(J_.view());
        ++res_.stats.factorizations;
        if (fac_.ok()) {
            have_fac_ = true;
            alpha_fac_ = alpha_;
        }
        return fac_.status();
    }

    void accept() {
        for (std::size_t i = 0; i < N_; ++i) ydot_[i] = alpha_ * c_[i] + beta_[i];
        hist_.push_back({hits_output_ ? t_out_[next_out_] : tn_, c_});
        if (hist_.size() > 3) hist_.pop_front();
        h_prev_ = hstep_;
        ++res_.stats.steps;
        res_.t_reached = hist_.back().t;
        if (hits_output_) {
            res_.t.push_back(res_.t_reached);
            res_.y.push_back(c_);
            ++next_out_;
        }
    }

    // Weighted RMS norm of v, over all variables or only the differential ones (0 if there are none).
    double wrms(const std::vector<double>& v, bool differential_only) const {
        double s = 0;
        std::size_t count = 0;
        for (std::size_t i = 0; i < N_; ++i) {
            if (differential_only && !algebraic_.empty() && algebraic_[i]) continue;
            const double x = v[i] * w_[i];
            s += x * x;
            ++count;
        }
        return count ? std::sqrt(s / static_cast<double>(count)) : 0.0;
    }

    const int n_, nj_;
    const std::size_t N_;
    const DaeResidual& residual_;
    const DaeJacobian& jacobian_;
    const std::vector<double>& t_out_;
    const std::vector<char>& algebraic_;
    const IntegratorOptions& o_;
    IntegrationResult& res_;
    const double eps_t_;                 // times closer than this are equal

    std::deque<Point> hist_;             // the last accepted points, at most 3
    std::vector<double> ydot_;           // cdot at the last accepted point
    std::size_t next_out_ = 0;
    double h_ = 0, h_prev_ = 0;          // proposed step; last accepted step

    // The step being tried.
    double hstep_ = 0, tn_ = 0;
    bool hits_output_ = false;
    int order_ = 1;
    double alpha_ = 0;
    std::vector<double> beta_, pred_, c_, cdot_, F_, dc_, w_;

    BlockSystem J_;
    Factorization fac_;
    bool have_fac_ = false;              // fac_ may be used, made with alpha_fac_
    double alpha_fac_ = 0;
};

}  // namespace

IntegrationResult integrate(int n, int nj, const DaeResidual& residual, const DaeJacobian& jacobian, double t0,
                            const double* c0, const double* cdot0, const std::vector<double>& t_out,
                            const std::vector<char>& algebraic, const IntegratorOptions& o) {
    IntegrationResult res;
    res.t_reached = t0;
    if (!valid(n, nj, residual, t0, c0, t_out, algebraic, o)) {
        res.status = Status::invalid_argument;
        res.message = "invalid arguments or options";
        return res;
    }
    Stepper stepper(n, nj, residual, jacobian, t0, c0, cdot0, t_out, algebraic, o, res);
    try {
        stepper.run();
    } catch (...) {
        res.status = Status::callback_error;
        res.callback_exception = std::current_exception();
        res.message = "exception in a user callback";
    }
    return res;
}

}  // namespace bandsolver
