/*
 * Cartesian quadrupole FMM kernels
 *
 * Copyright (c) 2026 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief Third-order Cartesian local expansions for Fast Multipole Methods
 *
 * @author Timo Schwab <tischwab@ethz.ch>
 * 
 * In this order-3 FMM implementation, we reuse the quadrupole moment kernels from BH and extend
 * the existing implementation by local expansions for the use in Fast Multipole Methods.
 *
 * A local expansion stores the Taylor coefficients of phi(x) = sum_j m_j / |x - x_j| around the
 * local expansion center c:
 *
 *     phi(c + d) ~ L0 + L_i d_i + 1/2 L_ij d_i d_j + 1/6 L_ijk d_i d_j d_k
 *
 * Sign convention matches ryoanji::P2P and ryoanji::M2P: potential = -phi, acceleration = +grad(phi),
 * both still to be multiplied by G.
 *
 * Sources are ryoanji::CartesianQuadrupole (monopole + trace-free quadrupole in the factor-3 convention)
 * or ryoanji::CartesianMDQpole (additionally the dipole). The trace element of the source moments is not used.
 *
 * This is the p = 3 Cartesian FMM of Dehnen (2002), Sec. 2: a source moment of order n only contributes to local
 * coefficients of order k <= 3 - n (eq. 4). Octupole moments are not used, as in Dehnen (2002), Sec. 2.1, and GADGET-4
 * (Springel et al. 2021, Sec. 2.4): they would only contribute to the potential, not to the force. The force error is
 * bounded by 4 theta^3 / (1 - theta)^2 M_B / R^2 (Dehnen 2002, eq. 11 with p = 3). The second and third derivatives
 * are trace-free and only their 5 + 7 independent components are stored, as in Coles & Bieri (2020), Sec. 3 and App. B.
 *
 * References
 *  - W. Dehnen, A hierarchical O(N) force calculation algorithm, J. Comput. Phys. 179 (2002), arXiv:astro-ph/0202512
 *  - V. Springel et al., Simulating cosmic structure formation with the GADGET-4 code (2021), arXiv:2010.03567
 *  - J. P. Coles, R. Bieri, An optimizing symbolic algebra approach for generating fast multipole method operators,
 *    Comput. Phys. Commun. 251 (2020), arXiv:1811.06332
 */

#pragma once

#include <type_traits>

#include "cstone/util/array.hpp"
#include "ryoanji/nbody/cartesian_qpole.hpp"
#include "ryoanji/nbody/kernel.hpp"

namespace ryoanji
{

//! @brief Third-order Cartesian local expansion, only the independent components of the trace-free L_ij and L_ijk
template<class T>
using CartesianLocal = util::array<T, 16>;

/*! @brief CartesianLocal index names
 *
 * Components with two or more z indices are not stored, they follow from the trace conditions:
 * Lzz = -Lxx - Lyy, Lxzz = -Lxxx - Lxyy, Lyzz = -Lxxy - Lyyy, Lzzz = -Lxxz - Lyyz
 */
struct Cli
{
    enum IndexNames
    {
        pot  = 0,
        gx   = 1,
        gy   = 2,
        gz   = 3,
        txx  = 4,
        txy  = 5,
        txz  = 6,
        tyy  = 7,
        tyz  = 8,
        txxx = 9,
        txxy = 10,
        txxz = 11,
        txyy = 12,
        txyz = 13,
        tyyy = 14,
        tyyz = 15,
    };
};

template<class MType>
struct HasDipole : std::false_type
{
};

template<class T>
struct HasDipole<CartesianMDQpole<T>> : std::true_type
{
};

template<class MType>
struct IsCartesianQpoleFmmSource : std::false_type
{
};

template<class T>
struct IsCartesianQpoleFmmSource<CartesianQuadrupole<T>> : std::true_type
{
};

template<class T>
struct IsCartesianQpoleFmmSource<CartesianMDQpole<T>> : std::true_type
{
};

/*! @brief add the contribution of a source multipole to a target local expansion
 *
 * @tparam       MType      CartesianQuadrupole or CartesianMDQpole
 * @param[in]    R          target local expansion center minus source multipole center
 * @param[in]    multipole  source moments, expanded around the source center
 * @param[inout] local      target local expansion to add to
 *
 * Expansion order p = 3 with the truncation of Dehnen (2002), eq. (4): moments of order n only contribute to local
 * coefficients of order k <= 3 - n. For expansions around the center of mass this reduces to eq. (6) of that paper;
 * the dipole terms below are the n = 1 terms of eq. (4). With S = R^T Q R and P = p.R, where Q is the stored
 * (trace-free, factor 3) quadrupole and p the dipole:
 *
 *   phi       = M/r + P/r^3 + 1/2 S/r^5
 *   d_i phi   = (-M/r^3 - 3P/r^5 - 5/2 S/r^7) R_i + (QR)_i/r^5 + p_i/r^3
 *   d_ij phi  = (3M/r^5 + 15P/r^7) R_i R_j + (-M/r^3 - 3P/r^5) delta_ij + u_i R_j + u_j R_i,   u_i = -3 p_i/r^5
 *   d_ijk phi = -15M/r^7 R_i R_j R_k + 3M/r^5 (delta_ij R_k + delta_ik R_j + delta_jk R_i)
 *
 * Only the components stored in CartesianLocal are computed.
 */
template<class Tl, class Tc, class MType>
HOST_DEVICE_FUN void M2L(const Vec3<Tc>& R, const MType& multipole, CartesianLocal<Tl>& local)
{
    static_assert(IsCartesianQpoleFmmSource<MType>{}, "M2L requires a CartesianQuadrupole or CartesianMDQpole");

    Tl Rx = R[0];
    Tl Ry = R[1];
    Tl Rz = R[2];

    Tl r2    = Rx * Rx + Ry * Ry + Rz * Rz;
    Tl invR  = inverseSquareRoot(r2);
    Tl invR2 = invR * invR;
    Tl invR3 = invR * invR2;
    Tl invR5 = invR3 * invR2;
    Tl invR7 = invR5 * invR2;

    Tl M   = multipole[Cqi::mass];
    Tl qxx = multipole[Cqi::qxx];
    Tl qxy = multipole[Cqi::qxy];
    Tl qxz = multipole[Cqi::qxz];
    Tl qyy = multipole[Cqi::qyy];
    Tl qyz = multipole[Cqi::qyz];
    Tl qzz = multipole[Cqi::qzz];

    Tl QRx = qxx * Rx + qxy * Ry + qxz * Rz;
    Tl QRy = qxy * Rx + qyy * Ry + qyz * Rz;
    Tl QRz = qxz * Rx + qyz * Ry + qzz * Rz;
    Tl S   = Rx * QRx + Ry * QRy + Rz * QRz;

    Tl phi   = M * invR + Tl(0.5) * S * invR5;
    Tl cGrad = -M * invR3 - Tl(2.5) * S * invR7; // R_i coefficient of the gradient
    Tl cDiag = -M * invR3;                       // delta_ij coefficient of the second derivatives
    Tl c2    = Tl(3) * M * invR5;                // R_i R_j coefficient of the second derivatives

    Tl vx = QRx * invR5;
    Tl vy = QRy * invR5;
    Tl vz = QRz * invR5;

    // dipole part of the second derivatives, u_i R_j + u_j R_i
    Tl hxx = 0, hxy = 0, hxz = 0, hyy = 0, hyz = 0;

    if constexpr (HasDipole<MType>{})
    {
        Tl px = multipole[Cqi::px];
        Tl py = multipole[Cqi::py];
        Tl pz = multipole[Cqi::pz];
        Tl P  = px * Rx + py * Ry + pz * Rz;

        phi += P * invR3;
        cGrad -= Tl(3) * P * invR5;
        cDiag -= Tl(3) * P * invR5;
        c2 += Tl(15) * P * invR7;

        vx += px * invR3;
        vy += py * invR3;
        vz += pz * invR3;

        Tl ux = Tl(-3) * px * invR5;
        Tl uy = Tl(-3) * py * invR5;
        Tl uz = Tl(-3) * pz * invR5;

        hxx = Tl(2) * ux * Rx;
        hxy = ux * Ry + uy * Rx;
        hxz = ux * Rz + uz * Rx;
        hyy = Tl(2) * uy * Ry;
        hyz = uy * Rz + uz * Ry;
    }

    local[Cli::pot] += phi;
    local[Cli::gx] += cGrad * Rx + vx;
    local[Cli::gy] += cGrad * Ry + vy;
    local[Cli::gz] += cGrad * Rz + vz;

    // Without a dipole the h terms are zero
    if constexpr (HasDipole<MType>{})
    {
        local[Cli::txx] += c2 * Rx * Rx + cDiag + hxx;
        local[Cli::txy] += c2 * Rx * Ry + hxy;
        local[Cli::txz] += c2 * Rx * Rz + hxz;
        local[Cli::tyy] += c2 * Ry * Ry + cDiag + hyy;
        local[Cli::tyz] += c2 * Ry * Rz + hyz;
    }
    else
    {
        local[Cli::txx] += c2 * Rx * Rx + cDiag;
        local[Cli::txy] += c2 * Rx * Ry;
        local[Cli::txz] += c2 * Rx * Rz;
        local[Cli::tyy] += c2 * Ry * Ry + cDiag;
        local[Cli::tyz] += c2 * Ry * Rz;
    }

    Tl c3 = Tl(-15) * M * invR7;
    Tl e3 = Tl(3) * M * invR5;

    local[Cli::txxx] += c3 * Rx * Rx * Rx + Tl(3) * e3 * Rx;
    local[Cli::txxy] += c3 * Rx * Rx * Ry + e3 * Ry;
    local[Cli::txxz] += c3 * Rx * Rx * Rz + e3 * Rz;
    local[Cli::txyy] += c3 * Rx * Ry * Ry + e3 * Rx;
    local[Cli::txyz] += c3 * Rx * Ry * Rz;
    local[Cli::tyyy] += c3 * Ry * Ry * Ry + Tl(3) * e3 * Ry;
    local[Cli::tyyz] += c3 * Ry * Ry * Rz + e3 * Rz;
}

/*! @brief re-expand a third-order local expansion around the point center + d
 *
 * Taylor shift of Dehnen (2002), eq. (8), with p = 3, exact for a cubic polynomial:
 *
 *   L'_ijk = L_ijk
 *   L'_ij  = L_ij + A_ij,                                          A_ij = L_ijk d_k
 *   L'_i   = L_i + L_ij d_j + 1/2 A_ij d_j
 *   L'     = L + L_i d_i + 1/2 L_ij d_i d_j + 1/6 A_ij d_i d_j
 *
 * The dependent components of L_ij and L_ijk are reconstructed from the trace conditions. A_ij is the contraction of a
 * trace-free tensor and therefore trace-free (Coles & Bieri 2020, App. A), so L'_ij keeps the CartesianLocal layout.
 */
template<class Tl, class Tc>
HOST_DEVICE_FUN CartesianLocal<Tl> shiftLocal(const Vec3<Tc>& d, const CartesianLocal<Tl>& L)
{
    Tl dx = d[0];
    Tl dy = d[1];
    Tl dz = d[2];

    Tl Lzz  = -L[Cli::txx] - L[Cli::tyy];
    Tl Lxzz = -L[Cli::txxx] - L[Cli::txyy];
    Tl Lyzz = -L[Cli::txxy] - L[Cli::tyyy];
    Tl Lzzz = -L[Cli::txxz] - L[Cli::tyyz];

    Tl Axx = L[Cli::txxx] * dx + L[Cli::txxy] * dy + L[Cli::txxz] * dz;
    Tl Axy = L[Cli::txxy] * dx + L[Cli::txyy] * dy + L[Cli::txyz] * dz;
    Tl Axz = L[Cli::txxz] * dx + L[Cli::txyz] * dy + Lxzz * dz;
    Tl Ayy = L[Cli::txyy] * dx + L[Cli::tyyy] * dy + L[Cli::tyyz] * dz;
    Tl Ayz = L[Cli::txyz] * dx + L[Cli::tyyz] * dy + Lyzz * dz;
    Tl Azz = Lxzz * dx + Lyzz * dy + Lzzz * dz;

    Tl Adx = Axx * dx + Axy * dy + Axz * dz;
    Tl Ady = Axy * dx + Ayy * dy + Ayz * dz;
    Tl Adz = Axz * dx + Ayz * dy + Azz * dz;

    Tl Hdx = L[Cli::txx] * dx + L[Cli::txy] * dy + L[Cli::txz] * dz;
    Tl Hdy = L[Cli::txy] * dx + L[Cli::tyy] * dy + L[Cli::tyz] * dz;
    Tl Hdz = L[Cli::txz] * dx + L[Cli::tyz] * dy + Lzz * dz;

    CartesianLocal<Tl> S = L;

    S[Cli::pot] += L[Cli::gx] * dx + L[Cli::gy] * dy + L[Cli::gz] * dz +
                    Tl(0.5) * (Hdx * dx + Hdy * dy + Hdz * dz) + (Adx * dx + Ady * dy + Adz * dz) / Tl(6);

    S[Cli::gx] += Hdx + Tl(0.5) * Adx;
    S[Cli::gy] += Hdy + Tl(0.5) * Ady;
    S[Cli::gz] += Hdz + Tl(0.5) * Adz;

    S[Cli::txx] += Axx;
    S[Cli::txy] += Axy;
    S[Cli::txz] += Axz;
    S[Cli::tyy] += Ayy;
    S[Cli::tyz] += Ayz;

    return S;
}

/*! @brief shift a third-order local expansion to a new center and add it to another local expansion
 *
 * @param[in]    d       new center minus old center
 * @param[in]    parent  local expansion around the old center
 * @param[inout] child   local expansion around the new center to add to
 */
template<class Tl, class Tc>
HOST_DEVICE_FUN void L2L(const Vec3<Tc>& d, const CartesianLocal<Tl>& parent, CartesianLocal<Tl>& child)
{
    CartesianLocal<Tl> shifted = shiftLocal(d, parent);
    for (int k = 0; k < 16; ++k)
    {
        child[k] += shifted[k];
    }
}

/*! @brief evaluate a third-order local expansion at a particle position
 *
 * @param[in] acc     target particle (u, ax, ay, az) to add to
 * @param[in] target  coordinates of the target particle
 * @param[in] center  local expansion center
 * @param[in] local   local expansion
 * @return            @p acc + tuple(u, ax, ay, az), same convention as ryoanji::M2P
 */
template<class Ta, class Tc, class Tl>
HOST_DEVICE_FUN Vec4<Ta> L2P(Vec4<Ta> acc, const Vec3<Tc>& target, const Vec3<Tc>& center,
                             const CartesianLocal<Tl>& local)
{
    CartesianLocal<Tl> s = shiftLocal(target - center, local);
    return acc + Vec4<Ta>{Ta(-s[Cli::pot]), Ta(s[Cli::gx]), Ta(s[Cli::gy]), Ta(s[Cli::gz])};
}

} // namespace ryoanji
