/*! \file

    SAAMGE: smoothed aggregation element based algebraic multigrid hierarchies
            and solvers.

    Copyright (c) 2018, Lawrence Livermore National Security,
    LLC. Developed under the auspices of the U.S. Department of Energy by
    Lawrence Livermore National Laboratory under Contract
    No. DE-AC52-07NA27344. Written by Delyan Kalchev, Andrew T. Barker,
    and Panayot S. Vassilevski. Released under LLNL-CODE-667453.

    This file is part of SAAMGE. 

    Please also read the full notice of copyright and license in the file
    LICENSE.

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License (as
    published by the Free Software Foundation) version 2.1 dated February
    1999.

    This program is distributed in the hope that it will be useful, but
    WITHOUT ANY WARRANTY; without even the IMPLIED WARRANTY OF
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the terms and
    conditions of the GNU Lesser General Public License for more details.

    You should have received a copy of the GNU Lesser General Public
    License along with this program; if not, see
    <http://www.gnu.org/licenses/>.
*/

#include "smpr.hpp"
#define _USE_MATH_DEFINES

#include <algorithm>        // std::sort, std::unique
#include <cmath>
#include <mfem.hpp>
#include <utility>          // std::pair
#include <vector>

#include "aggregates.hpp"
#include "common.hpp"
#include "helpers.hpp"
#include "mbox.hpp"
#include "tg.hpp"

using std::sqrt;
using std::sin;
using std::cos;
using std::pow;
using std::log;

namespace saamge
{
using namespace mfem;

/* Macros and Static Functions */

static inline
double smpr_compute_theta0(int nu, double a)
{
    double tmp, theta0;

    SA_ASSERT(0. < a && a < 1.);
    SA_ASSERT(nu > 0);

    tmp = sqrt(a);
    tmp = (1. - tmp) / (1. + tmp);
    tmp = 1. + pow(tmp, nu<<1);

    theta0 = - ((pow(1. - a, 2) * tmp) / (8. * a));

    return theta0;
}

static inline
double smpr_compute_theta1(int nu, double a)
{
    double tmp, theta1;

    SA_ASSERT(0. < a && a < 1.);
    SA_ASSERT(nu > 0);

    tmp = sqrt(a);
    tmp = (1. - tmp) / (1. + tmp);
    tmp = pow(1. / tmp, 2) + pow(tmp, nu<<1);

    theta1 = (pow(1. - a, 2)  * tmp) / (16. * a);

    return theta1;
}

static inline
double smpr_compute_theta_1(int nu, double a)
{
    double tmp, theta_1;

    SA_ASSERT(0. < a && a < 1.);
    SA_ASSERT(nu > 0);

    tmp = sqrt(a);
    tmp = (1. - tmp) / (1. + tmp);
    tmp = pow(tmp, 2) + pow(tmp, nu<<1);

    theta_1 = (pow(1. - a, 2)  * tmp) / (16. * a);

    return theta_1;
}

static inline
double smpr_compute_theta(int nu, double a, double theta0, double theta1)
{
    double tmp, theta;

    SA_ASSERT(0. < a && a < 1.);
    SA_ASSERT(nu > 0);

    tmp = - ((1. + a) / (1. - a));
    tmp = (smpr_cheb_firstkind(nu, tmp) * (1. + a)) /
          (smpr_cheb_firstkind(nu + 1, tmp) * (1. - a));

    theta = theta0 - 2. * theta1 * tmp;

    return theta;
}

static inline
double smpr_compute_tau0(int nu, double a, double theta0, double theta1)
{
    double tmp, tau0;

    SA_ASSERT(0. < a && a < 1.);
    SA_ASSERT(nu > 0);

    tmp = - ((1. + a) / (1. - a));
    tmp = (smpr_cheb_firstkind(nu + 1, tmp) * (1. - a) * theta0) /
          (smpr_cheb_firstkind(nu, tmp) * 4. * theta1);

    tau0 = (1. + a) * 0.5 - tmp;
    SA_ASSERT(0. != tau0);

    return tau0;
}

static inline
double smpr_compute_tauk(int nu, double a, int k)
{
    double tmp, tauk, sin_val, cos_val;

    SA_ASSERT(0. < a && a < 1.);
    SA_ASSERT(nu > 0);
    SA_ASSERT(1 <= k && k <= nu);

    tmp = ((2. * (double)k - 1.) * M_PI_4) / (double)nu;
    cos_val = cos(tmp);
    sin_val = sin(tmp);

    tauk = a * cos_val * cos_val + sin_val * sin_val;
    SA_ASSERT(0. != tauk);

    return tauk;
}

/* Functions */

void SmootherSolver::SetOperator(const Operator &op)
{
    A = const_cast<HypreParMatrix *>(dynamic_cast<const HypreParMatrix *>(&op));
    if (A == NULL)
        mfem_error("SmootherSolver::SetOperator : not HypreParMatrix!");
}

void SmootherSolver::Mult(const Vector &b, Vector &x) const
{
    SA_ASSERT(smoother);
    SA_ASSERT(data);
    SA_ASSERT(A);
    SA_ASSERT(A->Width() == b.Size());
    SA_ASSERT(b.Size() == x.Size());

    if (!iterative_mode)
        x = 0.0;

    for (int i=0; i < iters; ++i)
        smoother(*A, b, x, data);
}

int smpr_nu_from_a(double a)
{
    double tmp;

    SA_ASSERT(0. < a && a < 1.);

    tmp = sqrt(a);
    tmp = (1. - tmp) / (1. + tmp);

    return (int)(log(a / (1. - a)) / log(tmp) + 1.);
}

double smpr_cheb_firstkind(int n, double x)
{
    double prevprev, prev, value = 0.;

    SA_ASSERT(n >= 0);

    if(0 == n)
        return 1.;
    if(1 == n)
        return x;

    SA_ASSERT(n >= 2);
    prevprev = 1.;
    prev = x;
    for (int i=2; i <= n; ++i)
    {
        value = 2. * x * prev - prevprev;
        prevprev = prev;
        prev = value;
    }
    return value;
}

/// the name here does not *quite* match the implementation
void smpr_gauss_seidel(HypreParMatrix& A, const Vector& b, Vector& x, void *data)
{
    Vector res(x);
    Vector temp(x);
    A.Mult(x,res);
    res *= -1.0;
    res += b;

    // HypreSmoother hsmoother(A, HypreSmoother::l1GS);
    // HypreSmoother hsmoother(A, HypreSmoother::GS);
    // HypreSmoother hsmoother(A, HypreSmoother::Chebyshev);
    HypreSmoother hsmoother(A, HypreSmoother::l1GS, 3);
    // hsmoother.Mult(b,x);

    hsmoother.Mult(res,temp);
    x += temp;
}

void smpr_sym_poly(HypreParMatrix& A, const Vector& b, Vector& x, void *data)
{
    SA_ASSERT(A.GetGlobalNumRows() == A.GetGlobalNumCols());
    smpr_poly_data_t *poly_data = (smpr_poly_data_t *)data;

    Vector y;

    if (poly_data->roots2)
        y = x;

    smpr_compute_poly(A, b, x, poly_data->degree, poly_data->roots,
                      poly_data->prec);

    if (poly_data->roots2)
    {
        smpr_compute_poly(A, b, y, poly_data->degree2, poly_data->roots2,
                          poly_data->prec);
        x *= poly_data->weightfirst;
        y *= 1. - poly_data->weightfirst;
        x += y;
    }
}

void smpr_tg(HypreParMatrix& A, const Vector& b, Vector& x, void *data)
{
    tg_data_t *tg_data = (tg_data_t *)data;

    SA_ASSERT(tg_data);
    SA_ASSERT(tg_data->Ac);
    SA_ASSERT(tg_data->coarse_solver);

    HypreParVector X(PROC_COMM, A.GetGlobalNumCols(), x.GetData(), A.GetColStarts());
    HypreParVector B(PROC_COMM, A.GetGlobalNumRows(), b.GetData(), A.GetRowStarts());

    SA_ASSERT(!tg_data->use_w_cycle);

    // SA_RPRINTF(0,"---> smpr_tg runs with size %d, tg_data->tag = %d\n",
    //        A.M(), tg_data->tag);

    tg_cycle_atb(A, *(tg_data->Ac), *(tg_data->interp), *(tg_data->restr), B,
                 tg_data->pre_smoother, tg_data->post_smoother, X,
                 *tg_data->coarse_solver, tg_data->poly_data);
}

double *smpr_oneminusx_poly_roots(int& nu, int *degree)
{
    nu = 1;
    *degree = 1;
    double *roots = new double[1];
    roots[0] = 1.;
    return roots;
}

double *smpr_sa_poly_roots(int& nu, int *degree)
{
    SA_ASSERT(nu >= 0);
    const double denom = (double)(2*nu + 1);
    double sin_val;
    double *roots = new double[*degree = nu];

    for (int i=1; i <= nu; ++i)
    {
        sin_val = sin(((double)i * M_PI) / denom);
        roots[i-1] = sin_val * sin_val;
    }

    return roots;
}

double *smpr_sas_poly_roots(int& nu, int *degree)
{
    if (0 == nu)
    {
        *degree = 0;
        return NULL;
    }
    SA_ASSERT(nu > 0);
    const int twonu = 2*nu;
    const double denom = (double)(2*nu + 1);
    double val;
    int i;
    double *roots = new double[*degree = twonu + nu + 1];

    for (i=0; i <= twonu; ++i)
    {
        val = cos(((double)i * M_PI) / denom);
        SA_ASSERT(i < *degree);
        roots[i] = val * val;
    }
    for (i=1; i <= nu; ++i)
    {
        val = sin(((double)i * M_PI) / denom);
        SA_ASSERT(i + twonu < *degree);
        roots[i + twonu] = val * val;
    }
    SA_ASSERT(i + twonu == *degree);

    return roots;
}

void smpr_invx_poly_init(int nu, double a, smpr_poly_data_t *poly_data)
{
    int i;
    double theta0, theta1, *roots;

    SA_ASSERT(0. < a && a < 1.);
    SA_ASSERT(nu > 1);
    SA_ALERT(pow((1. - sqrt(a)) / (1. + sqrt(a)), nu) < a / (1. - a));

    poly_data->param = a;
    poly_data->degree = nu + 1;
    poly_data->degree2 = nu - 1;

    theta0 = smpr_compute_theta0(nu, a);
    theta1 = smpr_compute_theta1(nu, a);
    poly_data->weightfirst = smpr_compute_theta(nu, a, theta0, theta1);

    if (SA_IS_OUTPUT_LEVEL(5))
    {
        SA_PRINTF("a: %g, nu: %d, theta1: %g, theta0: %g, theta{-1}: %g,"
                  " theta1 + theta0 + theta{-1} = %g, theta: %g\n", a, nu,
                  theta1, theta0, smpr_compute_theta_1(nu, a),
                  theta1 + theta0 + smpr_compute_theta_1(nu, a),
                  poly_data->weightfirst);
        SA_PRINTF("((1. - sqrt(a)) / (1. + sqrt(a)))^nu = %g < %g ="
                  " a / (1. - a) ?\n",
                  pow((1. - sqrt(a)) / (1. + sqrt(a)), nu), a / (1. - a));
    }

    roots = new double[poly_data->degree];
    roots[nu] = smpr_compute_tau0(nu, a, theta0, theta1);
    for (i=0; i < nu; ++i)
        roots[i] = smpr_compute_tauk(nu, a, i+1);
    poly_data->roots = roots;

    roots = new double[poly_data->degree2];
    for (i=0; i < nu-1; ++i)
        roots[i] = smpr_compute_tauk(nu-1, a, i+1);
    poly_data->roots2 = roots;
}

HypreParVector *smpr_update_Dinv_neg(HypreParMatrix& A,
                                     smpr_poly_data_t *poly_data)
{
    SA_ASSERT(poly_data);
    const bool using_diag_prec = (poly_data->prec.data == poly_data->Dinv_neg);
    delete poly_data->Dinv_neg;

    poly_data->Dinv_neg = mbox_build_Dinv_neg_parallel_matrix(A);
    if (using_diag_prec)
        poly_data->prec = smpr_init_Dinv_prec(poly_data->Dinv_neg);
    return poly_data->Dinv_neg;
}

smpr_poly_data_t *smpr_init_poly_data(HypreParMatrix& A, int nu, double param)
{
    smpr_poly_data_t *poly_data = new smpr_poly_data_t;
    SA_ASSERT(poly_data);
    SA_ASSERT(nu >= 0);
    memset(poly_data, 0, sizeof(*poly_data));

    poly_data->nu = nu;
    poly_data->degree = 0;
    poly_data->roots = NULL;
    poly_data->Dinv_neg = NULL;
    smpr_update_Dinv_neg(A, poly_data);
    poly_data->weightfirst = 1.;
    poly_data->degree2 = 0;
    poly_data->roots2 = NULL;
    poly_data->param = param;

    const int smpr_poly = SMPR_POLY_SAS;
    switch (smpr_poly)
    {
        case SMPR_POLY_ONEMINUSX:
            poly_data->roots = smpr_oneminusx_poly_roots(poly_data->nu,
                                                         &(poly_data->degree));
            break;
        case SMPR_POLY_SA:
            poly_data->roots = smpr_sa_poly_roots(poly_data->nu,
                                                  &(poly_data->degree));
            break;

        default:
            SA_ASSERT(false);
            // Fall through to get to some default behavior in bad cases.

        case SMPR_POLY_SAS:
            poly_data->roots = smpr_sas_poly_roots(poly_data->nu,
                                                   &(poly_data->degree));
            break;
        case SMPR_POLY_INVX:
            smpr_invx_poly_init(poly_data->nu, param, poly_data);
            break;
    }

    if (SA_IS_OUTPUT_LEVEL(6))
    {
        SA_PRINTF("degree: %d\n", poly_data->degree);
        PROC_STR_STREAM << "roots: ";
        for (int i=0; i < poly_data->degree; ++i)
            PROC_STR_STREAM << poly_data->roots[i] << " ";
        PROC_STR_STREAM << "\n";
        SA_PRINTF("%s", PROC_STR_STREAM.str().c_str());
        PROC_CLEAR_STR_STREAM;
        if (poly_data->roots2)
        {
            SA_PRINTF("degree2: %d\n", poly_data->degree2);
            PROC_STR_STREAM << "roots2: ";
            for (int i=0; i < poly_data->degree2; ++i)
                PROC_STR_STREAM << poly_data->roots2[i] << " ";
            PROC_STR_STREAM << "\n";
            SA_PRINTF("%s", PROC_STR_STREAM.str().c_str());
            PROC_CLEAR_STR_STREAM;
        }
    }

    return poly_data;
}

smpr_prec_t smpr_copy_prec(const smpr_prec_t *src)
{
    SA_ASSERT(src);
    smpr_prec_t dst = *src;
    if (src->data && src->copy_data)
        dst.data = src->copy_data(src->data);
    return dst;
}

void smpr_free_prec(smpr_prec_t *prec)
{
    if (!prec)
        return;
    if (prec->data && prec->free_data)
        prec->free_data(prec->data);
    memset(prec, 0, sizeof(*prec));
}

void smpr_set_poly_prec(smpr_poly_data_t *poly_data, smpr_prec_t prec)
{
    SA_ASSERT(poly_data);
    smpr_free_prec(&poly_data->prec);
    poly_data->prec = prec;
}

void smpr_free_poly_data(smpr_poly_data_t *data)
{
    if (!data) return;
    delete [] data->roots;
    smpr_free_prec(&data->prec);
    delete data->Dinv_neg;
    delete [] data->roots2;
    delete data;
}

smpr_poly_data_t *smpr_copy_poly_data(const smpr_poly_data_t *src)
{
    if (!src) return NULL;
    smpr_poly_data_t *dst = new smpr_poly_data_t;
    dst->nu = src->nu;
    dst->degree = src->degree;
    dst->roots = helpers_copy_dbl_arr(src->roots, src->degree);
    dst->Dinv_neg = mbox_clone_parallel_vector(src->Dinv_neg);
    if (src->prec.data == src->Dinv_neg)
        dst->prec = smpr_init_Dinv_prec(dst->Dinv_neg);
    else
        dst->prec = smpr_copy_prec(&src->prec);
    dst->weightfirst = src->weightfirst;
    dst->degree2 = src->degree2;
    dst->roots2 = helpers_copy_dbl_arr(src->roots2, src->degree2);
    dst->param = src->param;
    dst->S = src->S;
    dst->cDof_TruecDof = src->cDof_TruecDof;
    dst->TruecDof_cDof = src->TruecDof_cDof;
    dst->interp_data = src->interp_data;
    dst->agg_part_rels = src->agg_part_rels;
    dst->schur_smoother = src->schur_smoother;
    return dst;
}

// Forward declaration
static double smpr_lanczos_lambda_max(
    HypreParMatrix &A,
    smpr_block_data_t *data,
    int max_iters = 40,
    double rel_tol = 0.02,
    int check_start = 5);

smpr_block_data_t *smpr_init_block_data(
    const HypreParMatrix &A,
    const agg_partitioning_relations_t &agg_part_rels,
    const Mesh &mesh,
    int num_sweeps)
{
    SA_ASSERT(agg_part_rels.AE_to_dof);
    SA_ASSERT(agg_part_rels.elem_to_dof);
    SA_ASSERT(agg_part_rels.elem_to_AE);

    SparseMatrix Alocal;
    A.GetDiag(Alocal);
    const int num_tdofs = Alocal.Height();
    const int num_blocks = agg_part_rels.AE_to_dof->Size();

    smpr_block_data_t *data = new smpr_block_data_t;
    data->num_blocks = num_blocks;
    data->num_sweeps = num_sweeps;
    data->block_solvers.SetSize(num_blocks);
    data->block_solvers = nullptr;
    data->inv_sqrt_mult.SetSize(num_tdofs);

    const Table &elem_to_face = (mesh.Dimension() > 2)
        ? mesh.ElementToFaceTable()
        : mesh.ElementToEdgeTable();

    Table face_to_elem;
    Transpose(elem_to_face, face_to_elem);

    // Intermediate storage for the overlapping block dofs
    std::vector<std::pair<int, int>> flat_pairs;

    // The vector holds duplicates,
    // so we want to reserve an adequate capacity,
    // especially in three dimensions
    flat_pairs.reserve(2 * num_tdofs);

    SA_ASSERT(agg_part_rels.Dof_TrueDof != nullptr);
    SparseMatrix dof_owned_tdof;
    agg_part_rels.Dof_TrueDof->GetDiag(dof_owned_tdof);
    SA_ASSERT(dof_owned_tdof.Width() == num_tdofs);
    SA_ASSERT(agg_part_rels.AE_to_dof->Width() == dof_owned_tdof.Height());
    SA_ASSERT(agg_part_rels.elem_to_dof->Width() == dof_owned_tdof.Height());

    // Helper lambda adds true dofs after getting from local dofs
    auto append_owned_tdofs = [&](int block, int dof)
    {
        const int *owned_tdofs = dof_owned_tdof.GetRowColumns(dof);
        const int num_owned_tdofs = dof_owned_tdof.RowSize(dof);
        for (int k = 0; k < num_owned_tdofs; ++k)
            flat_pairs.emplace_back(block, owned_tdofs[k]);
    };

    for (int i = 0; i < num_blocks; ++i)
    {
        const int *dofs = agg_part_rels.AE_to_dof->GetRow(i);
        const int num_dofs = agg_part_rels.AE_to_dof->RowSize(i);
        for (int j = 0; j < num_dofs; ++j)
            append_owned_tdofs(i, dofs[j]);
    }

    const int num_faces = face_to_elem.Size();
    for (int face_index = 0; face_index < num_faces; ++face_index)
    {
        if (face_to_elem.RowSize(face_index) < 2)
            continue;

        const int *elems = face_to_elem.GetRow(face_index);
        const int elem1_index = elems[0];
        const int elem2_index = elems[1];

        const int block1 = agg_part_rels.elem_to_AE->GetRow(elem1_index)[0];
        const int block2 = agg_part_rels.elem_to_AE->GetRow(elem2_index)[0];

        if (block1 == block2)
            continue;

        // Add the overlapping tdofs to each block
        const int *elem2_dofs = agg_part_rels.elem_to_dof->GetRow(elem2_index);
        const int num_elem2_dofs = agg_part_rels.elem_to_dof->RowSize(elem2_index);
        for (int j = 0; j < num_elem2_dofs; ++j)
            append_owned_tdofs(block1, elem2_dofs[j]);

        const int *elem1_dofs = agg_part_rels.elem_to_dof->GetRow(elem1_index);
        const int num_elem1_dofs = agg_part_rels.elem_to_dof->RowSize(elem1_index);
        for (int j = 0; j < num_elem1_dofs; ++j)
            append_owned_tdofs(block2, elem1_dofs[j]);
    }

    // We need to sort the dofs so that std::unique
    // can push duplicates to the end in a single pass
    std::sort(flat_pairs.begin(), flat_pairs.end());
    flat_pairs.erase(std::unique(flat_pairs.begin(), flat_pairs.end()), flat_pairs.end());

    // The multiplicity of a DoF is the
    // number of blocks to which it belongs
    Array<int> mult_arr(num_tdofs);
    mult_arr = 0;

    const size_t total_unique = flat_pairs.size();
    int *block_ptr = new int[num_blocks + 1](); // Parentheses zero initialize
    int *block_tdof_map = new int[total_unique];

    for (size_t i = 0; i < total_unique; ++i)
    {
        const int block = flat_pairs[i].first;
        const int tdof = flat_pairs[i].second;
        block_ptr[block + 1] += 1;
        block_tdof_map[i] = tdof;
        mult_arr[tdof] += 1;
    }

    for (int i = 0; i < num_blocks; ++i)
        block_ptr[i + 1] += block_ptr[i];
    data->block_tdofs.SetIJ(block_ptr, block_tdof_map, num_blocks);

    int local_max_mult = 1;
    data->inv_sqrt_mult = 1.0;
    for (int i = 0; i < num_tdofs; ++i)
    {
        const int mult = mult_arr[i];
        if (mult > local_max_mult)
            local_max_mult = mult;
        if (mult > 1)
            data->inv_sqrt_mult(i) = 1.0 / sqrt((double)mult);
    }

    int global_max_mult = 1;
    MPI_Allreduce(&local_max_mult, &global_max_mult, 1, MPI_INT, MPI_MAX, A.GetComm());
    data->scale = 1.0 / static_cast<double>(global_max_mult);

    DenseMatrix block_mat;
    for (int i = 0; i < num_blocks; ++i)
    {
        const int block_size = data->block_tdofs.RowSize(i);
        if (block_size == 0)
            continue;
        Array<int> block_tdofs(data->block_tdofs.GetRow(i), block_size);

        block_mat.SetSize(block_size);
        Alocal.GetSubMatrix(block_tdofs, block_tdofs, block_mat);
        data->block_solvers[i] = new DenseMatrixInverse(block_mat);
    }

    data->inv_sqrt_mult = 1.0;
    data->scale = 1.0;
    const double c = smpr_lanczos_lambda_max(const_cast<HypreParMatrix &>(A), data);
    data->inv_sqrt_mult = 1.0 / sqrt(c);

    SA_RPRINTF(0, "global_max_mult = %d\n", global_max_mult);
    return data;
}

static void smpr_block_make_sparse(
    const smpr_block_data_t *block_data,
    const hypre_CSRMatrix *in_csr,
    SparseMatrix &out_sp)
{
    if (in_csr->num_cols == 0)
        return;

    SparseMatrix in_sp(in_csr->i, in_csr->j, in_csr->data,
                       in_csr->num_rows, in_csr->num_cols,
                       false, false, true);

    DenseMatrix in_dense, out_dense;
    Array<int> active_cols;
    Array<int> csr_to_dense_col(in_csr->num_cols);
    csr_to_dense_col = -1;

    for (int i = 0; i < block_data->num_blocks; ++i)
    {
        const int block_size = block_data->block_tdofs.RowSize(i);
        if (block_size == 0)
            continue;

        const int *block_tdofs = block_data->block_tdofs.GetRow(i);
        const DenseMatrixInverse &block_inv = *block_data->block_solvers[i];

        active_cols.SetSize(0);
        for (int j = 0; j < block_size; ++j)
        {
            const int tdof = block_tdofs[j];
            const int row_nnz = in_sp.RowSize(tdof);
            const int *row_cols = in_sp.GetRowColumns(tdof);
            for (int k = 0; k < row_nnz; ++k)
                active_cols.Append(row_cols[k]);
        }
        active_cols.Sort();
        active_cols.Unique();

        const int num_cols = active_cols.Size();
        if (num_cols == 0)
            continue;

        for (int k = 0; k < num_cols; ++k)
            csr_to_dense_col[active_cols[k]] = k;

        in_dense.SetSize(block_size, num_cols);
        in_dense = 0.0;
        for (int j = 0; j < block_size; ++j)
        {
            const int tdof = block_tdofs[j];
            const int row_nnz = in_sp.RowSize(tdof);
            const int *row_cols = in_sp.GetRowColumns(tdof);
            const double *row_vals = in_sp.GetRowEntries(tdof);
            for (int k = 0; k < row_nnz; ++k)
            {
                const int dense_col = csr_to_dense_col[row_cols[k]];
                in_dense(j, dense_col) = row_vals[k];
            }
        }

        out_dense.SetSize(block_size, num_cols);
        block_inv.Mult(in_dense, out_dense);

        for (int j = 0; j < block_size; ++j)
        {
            const int tdof = block_tdofs[j];
            for (int k = 0; k < num_cols; ++k)
            {
                const double val = out_dense(j, k);
                if (val != 0.0)
                    out_sp.Set(tdof, active_cols[k], val);
            }
        }

        for (int k = 0; k < num_cols; ++k)
            csr_to_dense_col[active_cols[k]] = -1;
    }
}

static HypreParMatrix *smpr_block_apply_mat(
    const void *data,
    const HypreParMatrix &in)
{
    SA_ASSERT(data);
    const smpr_block_data_t *block_data =
        static_cast<const smpr_block_data_t *>(data);

    hypre_ParCSRMatrix *hin = in;
    hypre_CSRMatrix *in_diag = hin->diag;
    hypre_CSRMatrix *in_offd = hin->offd;

    const int offd_num_cols = in_offd->num_cols;

    SparseMatrix out_diag(in_diag->num_rows, in_diag->num_cols);
    SparseMatrix out_offd(in_diag->num_rows, offd_num_cols);

    smpr_block_make_sparse(block_data, in_diag, out_diag);
    smpr_block_make_sparse(block_data, in_offd, out_offd);

    out_diag.Finalize();
    out_offd.Finalize();

    int *col_map_offd = nullptr;
    if (offd_num_cols > 0)
    {
        col_map_offd = new int[offd_num_cols];
        memcpy(col_map_offd, hin->col_map_offd, offd_num_cols * sizeof(int));
    }

    HypreParMatrix *out = new HypreParMatrix(
        in.GetComm(), in.GetGlobalNumRows(), in.GetGlobalNumCols(),
        const_cast<int *>(in.GetRowStarts()),
        const_cast<int *>(in.GetColStarts()),
        out_diag.GetI(), out_diag.GetJ(), out_diag.GetData(),
        out_offd.GetI(), out_offd.GetJ(), out_offd.GetData(),
        offd_num_cols, col_map_offd);
    out_diag.LoseData();
    out_offd.LoseData();
    mbox_make_owner_rowstarts_colstarts(*out);

    return out;
}

static void smpr_block_apply_vec(
    const void *data,
    const Vector &res,
    Vector &dx)
{
    SA_ASSERT(data);
    const smpr_block_data_t *block_data = static_cast<const smpr_block_data_t *>(data);

    SA_ASSERT(block_data->inv_sqrt_mult.Size() == res.Size());
    SA_ASSERT(res.Size() == dx.Size());

    Vector weighted_res(res);
    mbox_entry_mult_vector(weighted_res, block_data->inv_sqrt_mult);

    dx = 0.0;
    Vector block_res;
    Vector block_dx;

    Array<int> block_tdofs;
    for (int i = 0; i < block_data->num_blocks; ++i)
    {
        const int block_size = block_data->block_tdofs.RowSize(i);
        if (block_size == 0)
            continue;
        block_data->block_tdofs.GetRow(i, block_tdofs);
        weighted_res.GetSubVector(block_tdofs, block_res);
        block_data->block_solvers[i]->Mult(block_res, block_dx);
        dx.AddElementVector(block_tdofs, block_dx);
    }

    mbox_entry_mult_vector(dx, block_data->inv_sqrt_mult);
    dx *= block_data->scale;
}

static double smpr_lanczos_lambda_max(
    HypreParMatrix &A,
    smpr_block_data_t *data,
    int max_iters,
    double rel_tol,
    int check_start)
{
    HypreParVector p_prev(A), p(A), Ap(A), w(A), r(A), Ar(A);
    p_prev = 0.0;

    // Random initial vector, normalized in the A-norm: ||p_1||_A = sqrt((p_1, A p_1))
    p.Randomize(12345);
    A.Mult(p, Ap);
    double p_norm_A = std::sqrt(std::max(0.0, InnerProduct(p, Ap)));
    if (p_norm_A == 0.0)
        return 1.0;

    p /= p_norm_A;
    Ap /= p_norm_A;

    std::vector<double> alpha;
    std::vector<double> beta;
    alpha.reserve(max_iters);
    beta.reserve(max_iters);

    double beta_prev = 0.0;
    double lambda_bound = 1.0;

    for (int i = 0; i < max_iters; ++i)
    {
        // w = M^{-1} (A p_i)
        w = 0.0;
        smpr_block_apply_vec(data, Ap, w);

        // alpha_i = (p_i, M^{-1} A p_i)_A = (A p_i, w)
        const double alpha_i = InnerProduct(Ap, w);
        alpha.push_back(alpha_i);

        // r = w - alpha_i * p_i - beta_{i-1} * p_{i-1}
        r = w;
        r.Add(-alpha_i, p);
        if (i > 0)
            r.Add(-beta_prev, p_prev);

        // beta_i = ||r||_A = sqrt((r, A r))
        A.Mult(r, Ar);
        const double beta_i = std::sqrt(std::max(0.0, InnerProduct(r, Ar)));

        const int k = i + 1;
        const bool breakdown = (beta_i < 1e-14);
        const bool check_now = breakdown || (k >= check_start) || (k == max_iters);

        if (check_now)
        {
            // Assemble k x k symmetric tridiagonal matrix T_k
            DenseMatrix T(k, k);
            T = 0.0;
            for (int j = 0; j < k; ++j)
            {
                T(j, j) = alpha[j];
                if (j + 1 < k)
                {
                    T(j, j + 1) = beta[j];
                    T(j + 1, j) = beta[j];
                }
            }

            Vector evals;
            DenseMatrix evecs;
            T.Eigensystem(evals, evecs); // uses dsyev; eigenvalues in ascending order

            const double theta_k = evals(k - 1);
            const double y_last = evecs(k - 1, k - 1); // last component of largest eigenvector
            const double err_k = beta_i * std::abs(y_last);

            lambda_bound = theta_k + err_k;

            if (breakdown || (theta_k > 0.0 && err_k / theta_k < rel_tol))
            {
                SA_RPRINTF(0, "lanczos: k = %d, theta = %.6g, err = %.6g, c = %.6g\n",
                          k, theta_k, err_k, lambda_bound);
                break;
            }
        }

        if (i + 1 < max_iters)
        {
            beta.push_back(beta_i);
            p_prev = p;
            p.Set(1.0 / beta_i, r);
            Ap.Set(1.0 / beta_i, Ar);
            beta_prev = beta_i;
        }
    }

    return lambda_bound;
}

void smpr_free_block_data(void *data)
{
    if (!data)
        return;
    smpr_block_data_t *block_data = static_cast<smpr_block_data_t *>(data);
    for (int i = 0; i < block_data->block_solvers.Size(); ++i)
        delete block_data->block_solvers[i];
    delete block_data;
}

smpr_block_data_t *smpr_copy_block_data(const smpr_block_data_t *src)
{
    if (!src)
        return nullptr;
    smpr_block_data_t *dst = new smpr_block_data_t;
    dst->num_blocks = src->num_blocks;
    dst->num_sweeps = src->num_sweeps;
    dst->scale = src->scale;
    dst->block_tdofs = src->block_tdofs;
    dst->inv_sqrt_mult = src->inv_sqrt_mult;
    dst->block_solvers.SetSize(src->num_blocks);
    for (int i = 0; i < src->num_blocks; ++i)
    {
        dst->block_solvers[i] = src->block_solvers[i]
            ? new DenseMatrixInverse(*src->block_solvers[i])
            : nullptr;
    }

    return dst;
}

static void smpr_Dinv_apply_vec(
    const void *data,
    const Vector &res,
    Vector &dx)
{
    SA_ASSERT(data);
    const HypreParVector *Dinv_neg = static_cast<const HypreParVector *>(data);
    SA_ASSERT(Dinv_neg->Size() == res.Size());
    SA_ASSERT(res.Size() == dx.Size());

    dx = res;
    mbox_entry_mult_vector(dx, *Dinv_neg);
    dx *= -1.0;
}

static void smpr_Dinv_scale(
    const double *dinv_neg_data,
    hypre_CSRMatrix *csr)
{
    if (csr->num_cols == 0)
        return;

    SparseMatrix sp(csr->i, csr->j, csr->data,
                    csr->num_rows, csr->num_cols,
                    false, false, true);

    for (int i = 0; i < csr->num_rows; ++i)
    {
        const double scale = -dinv_neg_data[i];
        double *row_vals = sp.GetRowEntries(i);
        const int row_nnz = sp.RowSize(i);
        for (int j = 0; j < row_nnz; ++j)
            row_vals[j] *= scale;
    }
}

static HypreParMatrix *smpr_Dinv_apply_mat(
    const void *data,
    const HypreParMatrix &in)
{
    SA_ASSERT(data);
    const HypreParVector *Dinv_neg = static_cast<const HypreParVector *>(data);
    SA_ASSERT(Dinv_neg->Size() == in.Height());

    HypreParMatrix *out = mbox_clone_parallel_matrix(
        const_cast<HypreParMatrix *>(&in));
    hypre_ParCSRMatrix *hout = *out;

    const double *dinv_neg_data = Dinv_neg->GetData();
    smpr_Dinv_scale(dinv_neg_data, hout->diag);
    smpr_Dinv_scale(dinv_neg_data, hout->offd);

    return out;
}

smpr_prec_t smpr_init_Dinv_prec(const HypreParVector *Dinv_neg)
{
    smpr_prec_t prec;
    prec.data = const_cast<HypreParVector *>(Dinv_neg);
    prec.apply_vec = smpr_Dinv_apply_vec;
    prec.apply_mat = smpr_Dinv_apply_mat;

    // Owned by poly_data->Dinv_neg
    prec.copy_data = NULL;
    prec.free_data = NULL;
    return prec;
}

smpr_prec_t smpr_init_block_prec(smpr_block_data_t *block_data)
{
    SA_ASSERT(block_data);
    smpr_prec_t prec;
    prec.data = block_data;
    prec.apply_vec = smpr_block_apply_vec;
    prec.apply_mat = smpr_block_apply_mat;
    return prec;
}

} // namespace saamge
