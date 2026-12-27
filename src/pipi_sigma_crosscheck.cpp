// Independent zero-warning ISO C++17 cross-check engine for PC-015338.
// Uses exact globally analytic BCEGS97 (hep-ph/9707291, Eqs. (4.3)-(4.4) & App. A)
// two-loop SU(2) ChPT representation (Jbar, K_1..K_4) in 80-bit extended precision
// (long double / std::complex<long double>) with 48-pt Gauss-Legendre projection.
// Zero external dependencies.
//
// Compile: g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror -o pipi_sigma_crosscheck src/pipi_sigma_crosscheck.cpp -lm

#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using LD = long double;
using CLD = std::complex<LD>;

static const LD PI_LD = acosl(-1.0L);

struct LecSet {
    std::string name;
    int order;
    LD fpi_phys;
    LD l1, l2, l3, l4;
    LD r1, r2, r3, r4, r5, r6, rF_tilde;
};

struct BCoeffs {
    LD x2;
    LD b1_4, b2_4, b3_4, b4_4;
    LD b1_6, b2_6, b3_6, b4_6, b5_6, b6_6;
};

struct LoopVals {
    CLD J, K1, K2, K3, K4;
};

static LD fpi_from_F(LD F, LD mpi, const LecSet& L, LD mu = 0.770L) {
    LD N = 16.0L * PI_LD * PI_LD;
    LD lm = std::log((mpi * mpi) / (mu * mu));
    LD x = (mpi * mpi) / (N * F * F);
    LD F4 = N * L.l4 - lm;
    if (L.order == 4) return F * (1.0L + F4 * x);
    LD F6 = L.rF_tilde - N * (L.l2 + 0.5L * L.l1 + 32.0L * PI_LD * PI_LD * L.l3 * L.l4)
            - 13.0L / 192.0L
            + (N * (7.0L * L.l1 + 4.0L * L.l2 - L.l4) + 29.0L / 12.0L) * lm
            - 0.75L * lm * lm;
    return F * (1.0L + F4 * x + F6 * x * x);
}

static LD solve_F(const LecSet& L, LD mpi_phys = 0.13957L) {
    LD F = 0.086L;
    for (int i = 0; i < 40; ++i) {
        LD f = fpi_from_F(F, mpi_phys, L) - L.fpi_phys;
        LD h = 1e-10L;
        LD df = (fpi_from_F(F + h, mpi_phys, L) - fpi_from_F(F - h, mpi_phys, L)) / (2.0L * h);
        LD step = f / df;
        F -= step;
        if (std::abs(step) < 1e-18L) break;
    }
    return F;
}

static BCoeffs make_b_coeffs(LD mpi, LD Fpi, const LecSet& ls, LD mu = 0.770L) {
    LD N = 16.0L * PI_LD * PI_LD;
    LD L = std::log((mpi * mpi) / (mu * mu)) / N;
    LD x2 = (mpi / Fpi) * (mpi / Fpi);
    LD k1 = (4.0L * ls.l1 - (1.0L / 3.0L) * L) * L;
    LD k2 = (4.0L * ls.l2 - (2.0L / 3.0L) * L) * L;
    LD k3 = (4.0L * ls.l3 - (-0.5L) * L) * L;
    LD k4 = (4.0L * ls.l4 - 2.0L * L) * L;

    BCoeffs b{};
    b.x2 = x2;
    b.b1_4 = 8.0L * ls.l1 + 2.0L * ls.l3 - 2.0L * ls.l4 + (7.0L / 6.0L) * L + 13.0L / (18.0L * N);
    b.b2_4 = -8.0L * ls.l1 + 2.0L * ls.l4 - (2.0L / 3.0L) * L - 2.0L / (9.0L * N);
    b.b3_4 = 2.0L * ls.l1 + 0.5L * ls.l2 - 0.5L * L - 7.0L / (12.0L * N);
    b.b4_4 = 0.5L * ls.l2 - L / 6.0L - 5.0L / (36.0L * N);

    b.b1_6 = ((56.0L / 9.0L) * ls.l1 + (80.0L / 9.0L) * ls.l2 + 15.0L * ls.l3 + (26.0L / 9.0L) * ls.l4
              + (47.0L / 108.0L) * L - 17.0L / 216.0L + 3509.0L / (1296.0L * N)) / N
             + (4.0L * k1 + 28.0L * k2 - 6.0L * k3 + 13.0L * k4) / 6.0L
             + (32.0L * ls.l1 + 12.0L * ls.l3 - 5.0L * ls.l4) * ls.l4 - 8.0L * ls.l3 * ls.l3 + ls.r1;
    b.b2_6 = (-24.0L * ls.l1 - (166.0L / 9.0L) * ls.l2 - 18.0L * ls.l3 - (8.0L / 9.0L) * ls.l4
              - (203.0L / 54.0L) * L + 317.0L / 3456.0L - 1789.0L / (432.0L * N)) / N
             - (54.0L * k1 + 62.0L * k2 + 15.0L * k3 + 10.0L * k4) / 6.0L
             - (32.0L * ls.l1 + 4.0L * ls.l3 - 5.0L * ls.l4) * ls.l4 + ls.r2;
    b.b3_6 = ((178.0L / 9.0L) * ls.l1 + (38.0L / 3.0L) * ls.l2 - (7.0L / 3.0L) * ls.l4
              - (365.0L / 216.0L) * L - 311.0L / 6912.0L + 7063.0L / (864.0L * N)) / N
             + 2.0L * (4.0L * ls.l1 + ls.l2) * ls.l4 + (38.0L * k1 + 30.0L * k2 - 3.0L * k4) / 6.0L + ls.r3;
    b.b4_6 = ((10.0L / 9.0L) * ls.l1 + (4.0L / 9.0L) * ls.l2 - (5.0L / 9.0L) * ls.l4
              + (47.0L / 216.0L) * L + 17.0L / 3456.0L + 1655.0L / (2592.0L * N)) / N
             + 2.0L * ls.l2 * ls.l4 - (k1 + 4.0L * k2 + k4) / 6.0L + ls.r4;
    b.b5_6 = (-(31.0L / 6.0L) * ls.l1 - (145.0L / 36.0L) * ls.l2 + (625.0L / 288.0L) * L
              + 7.0L / 864.0L - 66029.0L / (20736.0L * N)) / N
             - (21.0L / 16.0L) * k1 - (107.0L / 96.0L) * k2 + ls.r5;
    b.b6_6 = (-(7.0L / 18.0L) * ls.l1 - (35.0L / 36.0L) * ls.l2 + (257.0L / 864.0L) * L
              + 1.0L / 432.0L - 11375.0L / (20736.0L * N)) / N
             - (5.0L / 48.0L) * k1 - (25.0L / 96.0L) * k2 + ls.r6;
    return b;
}

static LoopVals loop_funcs(const CLD& s) {
    LD pi2 = PI_LD * PI_LD;
    LD N = 16.0L * pi2;
    LD N2 = N * N;
    CLD z = CLD(1.0L, 0.0L) - CLD(4.0L, 0.0L) / s;
    CLD h;
    if (std::abs(z.imag()) < 1e-28L && z.real() < 0.0L) {
        LD tau = std::sqrt(-z.real());
        h = CLD(2.0L * std::atan(1.0L / tau) / (N * tau), 0.0L);
    } else if (std::abs(z.imag()) < 1e-28L && z.real() > 1.0L) {
        LD sz = std::sqrt(z.real());
        h = CLD(std::log((sz - 1.0L) / (sz + 1.0L)) / (N * sz), 0.0L);
    } else {
        CLD sz = std::sqrt(z);
        h = std::log((sz - CLD(1.0L, 0.0L)) / (sz + CLD(1.0L, 0.0L))) / (N * sz);
    }
    CLD J = z * h + CLD(2.0L / N, 0.0L);
    CLD h2 = h * h;
    CLD K1 = z * h2;
    CLD K2 = z * z * h2 - CLD(4.0L / N2, 0.0L);
    CLD K3 = (N * z / s) * h2 * h + (pi2 / (N * s)) * h - CLD(pi2 / (2.0L * N2), 0.0L);
    CLD K4 = (0.5L * K1 + K3 / 3.0L + J / N + ((pi2 - 6.0L) * s) / (12.0L * N2)) / (s * z);
    return {J, K1, K2, K3, K4};
}

static CLD A_eval(const CLD& sv, const CLD& tv, const CLD& uv,
                  const LoopVals& ls, const LoopVals& lt, const LoopVals& lu,
                  const BCoeffs& b, int order, CLD& a2_out, CLD& a4_out, CLD& a6_out) {
    LD pi2 = PI_LD * PI_LD;
    LD N = 16.0L * pi2;
    LD x2 = b.x2;
    LD b1 = b.b1_4, b2 = b.b2_4, b3 = b.b3_4, b4 = b.b4_4;
    a2_out = x2 * (sv - 1.0L);
    CLD tmu = tv - uv;
    CLD poly4 = b1 + b2 * sv + b3 * sv * sv + b4 * tmu * tmu;
    CLD F1 = 0.5L * ls.J * (sv * sv - 1.0L);
    CLD G1t = lt.J * (14.0L - 4.0L * sv - 10.0L * tv + sv * tv + 2.0L * tv * tv) / 6.0L;
    CLD G1u = lu.J * (14.0L - 4.0L * sv - 10.0L * uv + sv * uv + 2.0L * uv * uv) / 6.0L;
    a4_out = (x2 * x2) * (poly4 + F1 + G1t + G1u);
    if (order == 4) { a6_out = 0.0L; return a2_out + a4_out; }
    CLD sv2 = sv * sv, sv3 = sv2 * sv;
    CLD poly6 = b.b1_6 + b.b2_6 * sv + b.b3_6 * sv2 + b.b4_6 * tmu * tmu + b.b5_6 * sv3 + b.b6_6 * sv * tmu * tmu;
    CLD F2 = ls.J * ((503.0L / 108.0L * sv3 - 929.0L / 54.0L * sv2 + 887.0L / 27.0L * sv - 140.0L / 9.0L) / N
                     + b1 * (4.0L * sv - 3.0L) + b2 * (sv2 + 4.0L * sv - 4.0L)
                     + b3 * (8.0L * sv3 - 21.0L * sv2 + 48.0L * sv - 32.0L) / 3.0L
                     + b4 * (16.0L * sv3 - 71.0L * sv2 + 112.0L * sv - 48.0L) / 3.0L)
             + ls.K1 * (20.0L * sv3 - 119.0L * sv2 + 210.0L * sv - 135.0L - (9.0L / 16.0L) * pi2 * (sv - 4.0L)) / 18.0L
             + ls.K2 * (sv * pi2 - 24.0L) / 32.0L
             + ls.K3 * (3.0L * sv2 - 17.0L * sv + 9.0L) / 9.0L;
    auto G2 = [&](const CLD& s_, const CLD& t_, const LoopVals& lv) {
        CLD t2 = t_ * t_, t3 = t2 * t_;
        return lv.J * ((412.0L / 27.0L - s_ * (t2 + 5.0L * t_ + 159.0L) / 54.0L
                        - t_ * (267.0L / 216.0L * t2 - 727.0L / 108.0L * t_ + 1571.0L / 108.0L)) / N
                       + b1 * (2.0L - t_) + b2 * (t_ - 4.0L) * (2.0L * t_ + s_ - 5.0L) / 3.0L
                       - b3 * (t_ - 4.0L) * (t_ - 4.0L) * (3.0L * t_ + 2.0L * s_ - 8.0L) / 6.0L
                       + b4 * (2.0L * s_ * (3.0L * t_ - 4.0L) * (t_ - 4.0L) - 32.0L * t_ + 40.0L * t2 - 11.0L * t3) / 6.0L)
               + lv.K1 * (174.0L + 8.0L * s_ - 10.0L * t3 + 72.0L * t2 - 185.0L * t_ - pi2 * (t_ - 4.0L) * (3.0L * s_ - 8.0L) / 16.0L) / 36.0L
               + lv.K2 * (1.0L + 4.0L * s_ + pi2 * t_ * (3.0L * s_ - 8.0L) / 64.0L) / 9.0L
               + lv.K3 * (1.0L + 3.0L * s_ * t_ - s_ + 3.0L * t2 - 9.0L * t_) / 9.0L
               + lv.K4 * (4.0L - 2.0L * s_ - t_) * (5.0L / 3.0L);
    };
    a6_out = (x2 * x2 * x2) * (poly6 + F2 + G2(sv, tv, lt) + G2(sv, uv, lu));
    return a2_out + a4_out + a6_out;
}

static void gl_nodes_weights(int n, std::vector<LD>& x, std::vector<LD>& w) {
    x.resize(n); w.resize(n);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        LD z = std::cos(PI_LD * (i + 0.75L) / (n + 0.5L));
        LD pp = 0.0L;
        for (int it = 0; it < 40; ++it) {
            LD p1 = 1.0L, p2 = 0.0L;
            for (int j = 1; j <= n; ++j) {
                LD p3 = p2; p2 = p1;
                p1 = ((2.0L * j - 1.0L) * z * p2 - (j - 1.0L) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0L);
            LD z1 = z;
            z = z1 - p1 / pp;
            if (std::abs(z - z1) < 1e-19L) break;
        }
        x[i] = -z; x[n - 1 - i] = z;
        w[i] = w[n - 1 - i] = 2.0L / ((1.0L - z * z) * pp * pp);
    }
}

static void pw00(const CLD& sd, const BCoeffs& b, int order,
                 const std::vector<LD>& gx, const std::vector<LD>& gw,
                 CLD& t2, CLD& t4, CLD& t6) {
    t2 = t4 = t6 = 0.0L;
    CLD half = 0.5L * (sd - 4.0L);
    LoopVals ls = loop_funcs(sd);
    for (size_t i = 0; i < gx.size(); ++i) {
        LD zc = 0.5L * (gx[i] + 1.0L);
        LD wt = gw[i];
        CLD t = -half * (1.0L - zc);
        CLD u = -half * (1.0L + zc);
        LoopVals lt = loop_funcs(t);
        LoopVals lu = loop_funcs(u);
        CLD s2, s4, s6, t2_, t4_, t6_, u2_, u4_, u6_;
        A_eval(sd, t, u, ls, lt, lu, b, order, s2, s4, s6);
        A_eval(t, sd, u, lt, ls, lu, b, order, t2_, t4_, t6_);
        A_eval(u, t, sd, lu, lt, ls, b, order, u2_, u4_, u6_);
        t2 += wt * (3.0L * s2 + t2_ + u2_);
        t4 += wt * (3.0L * s4 + t4_ + u4_);
        t6 += wt * (3.0L * s6 + t6_ + u6_);
    }
    LD norm = 1.0L / (64.0L * PI_LD);
    t2 *= norm; t4 *= norm; t6 *= norm;
}

static CLD sig_uhp(const CLD& sd) {
    CLD val = CLD(1.0L, 0.0L) - CLD(4.0L, 0.0L) / sd;
    if (std::abs(val.imag()) < 1e-28L && val.real() < 0.0L) return CLD(0.0L, std::sqrt(-val.real()));
    return std::sqrt(val);
}

struct Miam00 {
    LD mpi, F, Fpi;
    LecSet L;
    BCoeffs b;
    const std::vector<LD>& gx;
    const std::vector<LD>& gw;
    LD s2, t2p, t4s2, t4ps2, t4pps2, t6s2, t6ps2, sA;

    Miam00(LD m, LD f, const LecSet& ls, const std::vector<LD>& x, const std::vector<LD>& w)
        : mpi(m), F(f), L(ls), gx(x), gw(w) {
        Fpi = fpi_from_F(F, mpi, L);
        b = make_b_coeffs(mpi, Fpi, L);
        s2 = 0.5L * mpi / mpi;
        t2p = b.x2 / (16.0L * PI_LD);
        LD h = 1e-5L;
        CLD a2, a4_0, a6_0, a4_p, a6_p, a4_m, a6_m;
        pw00(CLD(s2, 0.0L), b, L.order, gx, gw, a2, a4_0, a6_0);
        pw00(CLD(s2 + h, 0.0L), b, L.order, gx, gw, a2, a4_p, a6_p);
        pw00(CLD(s2 - h, 0.0L), b, L.order, gx, gw, a2, a4_m, a6_m);
        t4s2 = a4_0.real();
        t4ps2 = (a4_p.real() - a4_m.real()) / (2.0L * h);
        if (L.order == 4) {
            t4pps2 = t6s2 = t6ps2 = 0.0L;
            sA = s2 - t4s2 / t2p;
        } else {
            t4pps2 = (a4_p.real() - 2.0L * t4s2 + a4_m.real()) / (h * h);
            t6s2 = a6_0.real();
            t6ps2 = (a6_p.real() - a6_m.real()) / (2.0L * h);
            LD s4v = -t4s2 / t2p;
            LD s6v = (t4s2 * t4ps2 / t2p - t6s2) / t2p;
            sA = s2 + s4v + s6v;
        }
    }

    CLD denom_I(const CLD& sd) const {
        CLD t2, t4, t6;
        pw00(sd, b, L.order, gx, gw, t2, t4, t6);
        CLD ds = sd - s2;
        if (L.order == 4) {
            CLD As = t4s2 - (s2 - sA) * ds * (t2p - t4ps2) / (sd - sA);
            return t2 - t4 + As;
        }
        CLD As = t4s2 - 2.0L * t4s2 * t4ps2 / t2p - (t4s2 * t4s2) / (t2p * ds) + t6s2
                 + (ds * (sA - s2) / (sd - sA)) * (t2p - t4ps2 - t6ps2 + (t4ps2 * t4ps2 + t4pps2 * t4s2) / t2p);
        return t2 - t4 + (t4 * t4) / t2 - t6 + As;
    }

    CLD denom_II(const CLD& sd) const {
        CLD t2 = b.x2 * (2.0L * sd - 1.0L) / (32.0L * PI_LD);
        return denom_I(sd) + CLD(0.0L, 2.0L) * sig_uhp(sd) * t2 * t2;
    }
};

static CLD find_complex_root(const Miam00& amp, CLD z) {
    LD h = 1e-7L;
    for (int it = 0; it < 50; ++it) {
        CLD f = amp.denom_II(z);
        if (std::abs(f) < 1e-15L) break;
        CLD df = (amp.denom_II(z + h) - amp.denom_II(z - h)) / (2.0L * h);
        if (std::abs(df) < 1e-22L) break;
        CLD dz = f / df;
        if (std::abs(dz) > 1.5L) dz *= 1.5L / std::abs(dz);
        z -= dz;
        if (z.imag() < 0.0L) z = CLD(z.real(), -z.imag());
        if (std::abs(dz) < 1e-15L) break;
    }
    return z;
}

static LD find_m_bind(LD F, const LecSet& L, const std::vector<LD>& gx, const std::vector<LD>& gw, LD lo, LD hi) {
    auto dthr = [&](LD m) {
        Miam00 amp(m, F, L, gx, gw);
        return amp.denom_I(CLD(4.0L + 1e-10L, 0.0L)).real();
    };
    LD flo = dthr(lo);
    for (int i = 0; i < 60; ++i) {
        LD mid = 0.5L * (lo + hi);
        LD fmid = dthr(mid);
        if (flo * fmid < 0.0L) hi = mid;
        else { lo = mid; flo = fmid; }
    }
    return 0.5L * (lo + hi);
}

static LD find_dII_min(LD m, LD F, const LecSet& L, const std::vector<LD>& gx, const std::vector<LD>& gw) {
    Miam00 amp(m, F, L, gx, gw);
    // Use inv_t_II = D^II / t_2^2 and s_lo >= 0.70 to exclude the canceled double zero at s_2 = 0.5!
    LD s_lo = std::max(amp.sA + 0.05L, 0.70L);
    LD s_hi = 3.999L;
    LD h = 1e-6L;
    auto inv_t = [&](LD x) {
        LD t2 = amp.b.x2 * (2.0L * x - 1.0L) / (32.0L * PI_LD);
        return amp.denom_II(CLD(x, 0.0L)).real() / (t2 * t2);
    };
    auto d1 = [&](LD x) {
        return (inv_t(x + h) - inv_t(x - h)) / (2.0L * h);
    };
    int N = 60;
    LD best_val = 1e30L;
    for (int i = 0; i < N; ++i) {
        LD x1 = s_lo + (s_hi - s_lo) * i / N;
        LD x2 = s_lo + (s_hi - s_lo) * (i + 1) / N;
        LD v1 = d1(x1), v2 = d1(x2);
        if (std::isfinite(v1) && std::isfinite(v2) && v1 * v2 < 0.0L) {
            LD a = x1, b = x2, fa = v1;
            for (int k = 0; k < 45; ++k) {
                LD mid = 0.5L * (a + b), fm = d1(mid);
                if (fa * fm < 0.0L) b = mid;
                else { a = mid; fa = fm; }
            }
            LD val = inv_t(0.5L * (a + b));
            if (std::abs(val) < std::abs(best_val)) best_val = val;
        }
    }
    return best_val;
}

static LD find_m_coll(LD F, const LecSet& L, const std::vector<LD>& gx, const std::vector<LD>& gw, LD lo, LD hi) {
    LD flo = find_dII_min(lo, F, L, gx, gw);
    for (int i = 0; i < 50; ++i) {
        LD mid = 0.5L * (lo + hi);
        LD fmid = find_dII_min(mid, F, L, gx, gw);
        if (flo * fmid < 0.0L) hi = mid;
        else { lo = mid; flo = fmid; }
    }
    return 0.5L * (lo + hi);
}

template <typename Fn>
static LD gl_int(Fn f, LD a, LD b, const std::vector<LD>& gx, const std::vector<LD>& gw) {
    LD half = 0.5L * (b - a), mid = 0.5L * (b + a), sum = 0.0L;
    for (size_t i = 0; i < gx.size(); ++i) sum += gw[i] * f(mid + half * gx[i]);
    return half * sum;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <output.json>\n";
        return 1;
    }
    std::vector<LD> gx, gw;
    gl_nodes_weights(48, gx, gw);

    std::vector<LecSet> sets = {
        {"HPR08_NLO", 4, 0.0924L, -3.7e-3L, 5.0e-3L, 0.8e-3L, 6.2e-3L, 0, 0, 0, 0, 0, 0, 0},
        {"PR10_FitA", 6, 0.0924L, -5.0e-3L, 1.7e-3L, 0.82e-3L, 6.5e-3L, -0.6e-4L, 1.3e-4L, -1.7e-4L, 2.0e-4L, 2.0e-4L, -0.56e-4L, -3.4L},
        {"PR10_FitB", 6, 0.0924L, -4.7e-3L, 0.95e-3L, 0.82e-3L, 4.96e-3L, -1.0e-4L, 1.3e-4L, -0.29e-4L, 4.2e-4L, 2.3e-4L, -0.98e-4L, -1.8L},
        {"PR10_FitC", 6, 0.0924L, -5.0e-3L, 1.7e-3L, -6.0e-3L, 3.5e-3L, -0.7e-4L, 3.7e-4L, 2.7e-4L, 2.8e-4L, 2.0e-4L, -0.5e-4L, -2.3L},
        {"PR10_FitD", 6, 0.0924L, -4.0e-3L, 1.24e-3L, 0.82e-3L, 6.5e-3L, -0.6e-4L, 1.5e-4L, -3.3e-4L, 0.95e-4L, 1.7e-4L, -0.7e-4L, -4.6L},
        {"CGL01_BE14_NNLO", 6, 0.09207L, -4.03e-3L, 1.87e-3L, 0.8e-3L, 6.2e-3L, -0.6e-4L, 1.3e-4L, -1.7e-4L, -1.0e-4L, 1.1e-4L, 0.3e-4L, 0.0L},
    };

    std::ostringstream out;
    out << std::setprecision(14) << "{\n  \"precision\": \"long_double_80bit_bcegs97_gl48\",\n  \"sets\": {\n";
    LD mpi_phys = 0.13957L;
    for (size_t idx = 0; idx < sets.size(); ++idx) {
        const auto& ls = sets[idx];
        LD F = solve_F(ls, mpi_phys);
        Miam00 amp0(mpi_phys, F, ls, gx, gw);
        CLD g0 = CLD(0.453L / mpi_phys, 0.265L / mpi_phys);
        CLD sp = find_complex_root(amp0, g0 * g0);
        CLD rs = std::conj(std::sqrt(sp)) * mpi_phys;

        LD m_bind = -1.0L, m_coll = -1.0L;
        LD mb_lo = 0.22L, mb_hi = (ls.order == 4 ? 0.52L : 0.44L);
        int nb = 45;
        LD prev = Miam00(mb_lo, F, ls, gx, gw).denom_I(CLD(4.0L + 1e-10L, 0.0L)).real();
        for (int k = 1; k <= nb; ++k) {
            LD mv = mb_lo + (mb_hi - mb_lo) * k / nb;
            LD cur = Miam00(mv, F, ls, gx, gw).denom_I(CLD(4.0L + 1e-10L, 0.0L)).real();
            if (prev * cur < 0.0L) {
                m_bind = find_m_bind(F, ls, gx, gw, mv - (mb_hi - mb_lo) / nb, mv);
                break;
            }
            prev = cur;
        }
        LD mc_lo = 0.22L, mc_hi = (ls.order == 4 ? 0.42L : 0.38L);
        LD p_c = find_dII_min(mc_lo, F, ls, gx, gw);
        for (int k = 1; k <= 32; ++k) {
            LD mv = mc_lo + (mc_hi - mc_lo) * k / 32;
            LD cur = find_dII_min(mv, F, ls, gx, gw);
            if (std::isfinite(p_c) && std::isfinite(cur) && p_c * cur < 0.0L) {
                m_coll = find_m_coll(F, ls, gx, gw, mv - (mc_hi - mc_lo) / 35, mv);
                break;
            }
            p_c = cur;
        }

        out << "    \"" << ls.name << "\": {"
            << "\"F_chiral_MeV\": " << F * 1000.0L
            << ", \"sigma_Re_MeV\": " << rs.real() * 1000.0L
            << ", \"sigma_Im_MeV\": " << rs.imag() * 1000.0L
            << ", \"m_coll_MeV\": " << m_coll * 1000.0L
            << ", \"m_bind_MeV\": " << m_bind * 1000.0L
            << "}" << (idx + 1 < sets.size() ? "," : "") << "\n";
    }
    out << "  },\n";

    // Independent 48-pt Gauss-Legendre check of all 5 BNR moments at r = 0.576 / (4*0.391^2)
    LD mpi391 = 0.391L;
    LD r = 0.576L / (4.0L * mpi391 * mpi391);
    LD c = 1.0L - r;
    auto pv_poly = [&](auto fn) {
        LD pr = fn(r);
        LD sm = gl_int([&](LD x) { return (std::abs(x - r) < 1e-13L) ? 0.0L : (fn(x) - pr) / (r - x); }, 0.0L, 1.0L, gx, gw);
        return pr * std::log(r / (1.0L - r)) + sm;
    };
    auto log_int = [&](auto fn) {
        LD pc = fn(c);
        LD base = (1.0L - c) * std::log(1.0L - c) + c * std::log(c) - 1.0L - std::log(r);
        LD f1 = gl_int([&](LD x) { LD d = std::abs(x - c); return d < 1e-16L ? 0.0L : (fn(x) - pc) * std::log(d / r); }, 0.0L, c, gx, gw);
        LD f2 = gl_int([&](LD x) { LD d = std::abs(x - c); return d < 1e-16L ? 0.0L : (fn(x) - pc) * std::log(d / r); }, c, 1.0L, gx, gw);
        return pc * base + f1 + f2;
    };
    LD bnr1 = 3.0L * pv_poly([](LD x) { return (x - 1.0L) * (3.0L * x - 1.0L); })
              + 6.0L * log_int([](LD x) { return 3.0L * x - 1.0L; });
    auto bnr_k = [&](auto R0, LD c11, auto R1) {
        LD p0 = 6.0L * pv_poly([&](LD x) { return (x - 1.0L) * R0(x); }) - 6.0L * log_int(R0);
        if (c11 == 0.0L) return p0;
        LD p1 = gl_int([&](LD x) { return -2.0L * (x - 1.0L) * R1(x); }, 0.0L, 1.0L, gx, gw)
                + log_int([&](LD x) { return (2.0L * r + x - 1.0L) * R1(x); });
        return p0 + c11 * 2.0L * p1;
    };
    LD bnr2 = bnr_k([](LD) { return 1.0L; }, 0.0L, [](LD) { return 0.0L; });
    LD bnr3 = bnr_k([](LD x) { return 3.0L * x - 1.0L; }, -9.0L, [](LD) { return 1.0L; });
    LD bnr4 = bnr_k([](LD x) { return 10.0L * x * x - 8.0L * x + 1.0L; }, 6.0L, [](LD x) { return 5.0L * x - 1.0L; });
    LD bnr5 = bnr_k([](LD x) { return 35.0L * x * x * x - 45.0L * x * x + 15.0L * x - 1.0L; }, -15.0L,
                    [](LD x) { return 21.0L * x * x - 12.0L * x + 1.0L; });

    out << "  \"bnr_391_abs\": {\"BNR1\": " << std::abs(bnr1) << ", \"BNR2\": " << std::abs(bnr2)
        << ", \"BNR3\": " << std::abs(bnr3) << ", \"BNR4\": " << std::abs(bnr4)
        << ", \"BNR5\": " << std::abs(bnr5) << "},\n";

    CLD sp239 = CLD(0.543L, 0.250L) * CLD(0.543L, 0.250L);
    LD sth239 = 4.0L * 0.239L * 0.239L;
    LD sh239 = 1.34L * 1.34L;
    CLD q239 = CLD(0.0L, 1.0L) * std::sqrt(sp239 / (sth239 - sp239));
    LD qh239 = std::sqrt(sh239 / (sh239 - sth239));
    LD om_lhc_slit = std::arg((q239 - 1.0L) / (q239 + 1.0L)) / PI_LD;
    LD om_high_slit = (std::arg((q239 + 1.0L) / (q239 + qh239)) + std::arg((q239 - qh239) / (q239 - 1.0L))) / PI_LD;
    LD om_data_slit = 1.0L - om_lhc_slit - om_high_slit;
    LD om_disp_slit = om_data_slit + om_lhc_slit;
    LD om_data_uhp = std::arg((sp239 - sh239) / (sp239 - sth239)) / PI_LD;
    LD om_lhc_uhp = std::arg(sp239) / PI_LD;
    out << "  \"hm_239\": {\"omega_data_slit\": " << om_data_slit << ", \"omega_lhc_slit\": " << om_lhc_slit
        << ", \"omega_high_slit\": " << om_high_slit << ", \"omega_disp_slit\": " << om_disp_slit
        << ", \"omega_data_uhp\": " << om_data_uhp << ", \"omega_lhc_uhp\": " << om_lhc_uhp << "}\n}\n";

    std::ofstream f(argv[1]);
    f << out.str();
    std::cout << "CPP17_CROSSCHECK_OK bnr_max="
              << std::max({std::abs(bnr1), std::abs(bnr2), std::abs(bnr3), std::abs(bnr4), std::abs(bnr5)})
              << " hm239_data_slit=" << om_data_slit << " hm239_disp_slit=" << om_disp_slit << "\n";
    return 0;
}
