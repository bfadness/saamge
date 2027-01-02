#include "mfem.hpp"

using namespace std;
using namespace mfem;

class JumpIntegrator : public BilinearFormIntegrator
{
public:
   JumpIntegrator(Coefficient &mu_, double gamma_mu_ = 1.0)
      : mu(&mu_), gamma_mu(gamma_mu_) { }

   using BilinearFormIntegrator::AssembleFaceMatrix;
   virtual void AssembleFaceMatrix(const FiniteElement &el1,
                                   const FiniteElement &el2,
                                   FaceElementTransformations &Trans,
                                   DenseMatrix &elmat);

protected:
   Coefficient *mu;
   double gamma_mu;

#ifndef MFEM_THREAD_SAFE
   Vector shape1, shape2;
   Vector nor;
#endif

   void AssembleBlock(
      const int dim, const int row_ndofs, const int col_ndofs,
      const int row_offset, const int col_offset,
      const double weight, const Vector &row_shape, const Vector &col_shape,
      DenseMatrix &elmat);
};

void JumpIntegrator::AssembleBlock(
   const int dim, const int row_ndofs, const int col_ndofs,
   const int row_offset, const int col_offset,
   const double weight, const Vector &row_shape, const Vector &col_shape,
   DenseMatrix &elmat)
{
   DenseMatrix shape_matrix(row_ndofs, col_ndofs);
   MultVWt(row_shape, col_shape, shape_matrix);
   for (int d = 0; d < dim; ++d)
   {
      elmat.AddMatrix(weight,
                      shape_matrix,
                      row_offset + d*row_ndofs,
                      col_offset + d*col_ndofs);
   }
}

void JumpIntegrator::AssembleFaceMatrix(
   const FiniteElement &el1, const FiniteElement &el2,
   FaceElementTransformations &Trans, DenseMatrix &elmat)
{
#ifdef MFEM_THREAD_SAFE
   Vector shape1, shape2;
   Vector nor;
#endif

   const int dim = el1.GetDim();
   const int ndofs1 = el1.GetDof();
   const int ndofs2 = (Trans.Elem2No >= 0) ? el2.GetDof() : 0;
   const int nvdofs = dim*(ndofs1 + ndofs2);

   elmat.SetSize(nvdofs);
   elmat = 0.0;

   shape1.SetSize(ndofs1);
   nor.SetSize(dim);

   if (ndofs2)
      shape2.SetSize(ndofs2);

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      // may need to change the quadrature order
      const int quad_order = 2 * max(el1.GetOrder(), ndofs2 ? el2.GetOrder() : 0);
      // ir = &IntRules.Get(Trans.GetGeometryType(), quad_order);
      ir = &IntRules.Get(Trans.FaceGeom, quad_order);
   }

   for (int pind = 0; pind < ir->GetNPoints(); ++pind)
   {
      const IntegrationPoint &ip = ir->IntPoint(pind);
      // Trans.SetAllIntPoints(&ip);
      Trans.Face->SetIntPoint(&ip);

      // const IntegrationPoint &eip1 = Trans.GetElement1IntPoint();
      // const IntegrationPoint &eip2 = Trans.GetElement2IntPoint();
      IntegrationPoint eip1, eip2;
      Trans.Loc1.Transform(ip, eip1);
      if (Trans.Elem2No >= 0)
        Trans.Loc2.Transform(ip, eip2);

      el1.CalcShape(eip1, shape1);
      // CalcOrtho(Trans.Jacobian(), nor);
      CalcOrtho(Trans.Face->Jacobian(), nor);

      double w, wM;
      if (ndofs2)
      {
         el2.CalcShape(eip2, shape2);
         w = ip.weight/2;
         const double w2 = w / Trans.Elem2->Weight();
         const double wM2 = w2 * mu->Eval(*Trans.Elem2, eip2);
         wM = wM2;
      }
      else
      {
         w = ip.weight;
         wM = 0.0;
      }

      {
         const double w1 = w / Trans.Elem1->Weight();
         const double wM1 = w1 * mu->Eval(*Trans.Elem1, eip1);
         wM += wM1;
      }

      const double weight = gamma_mu * (nor*nor) * wM;

      // (1,1) block
      AssembleBlock(dim, ndofs1, ndofs1, 0, 0, weight,
         shape1, shape1, elmat);

      if (ndofs2)
      {
         shape2.Neg();

         // (1,2) block
         AssembleBlock(dim, ndofs1, ndofs2, 0, dim*ndofs1, weight,
            shape1, shape2, elmat);

         // (2,1) block
         AssembleBlock(dim, ndofs2, ndofs1, dim*ndofs1, 0, weight,
            shape2, shape1, elmat);

         // (2,2) block
         AssembleBlock(dim, ndofs2, ndofs2, dim*ndofs1, dim*ndofs1, weight,
            shape2, shape2, elmat);
      }
   }
}

class JumpLFIntegrator : public LinearFormIntegrator
{
public:
   JumpLFIntegrator(VectorCoefficient &uD_, Coefficient &mu_, double gamma_mu_ = 1.0)
      : uD(uD_), mu(&mu_), gamma_mu(gamma_mu_) { }

   using LinearFormIntegrator::AssembleRHSElementVect;
   void AssembleRHSElementVect(const FiniteElement &el,
                               FaceElementTransformations &Trans,
                               Vector &elvect) override;

   // pure virtual function in the LinearFormIntegrator base class
   void AssembleRHSElementVect(const FiniteElement &el,
                               ElementTransformation &Tr,
                               Vector &elvect) override { }
protected:
   VectorCoefficient &uD;
   Coefficient *mu;
   double gamma_mu;

#ifndef MFEM_THREAD_SAFE
   Vector shape;
   Vector nor;
   Vector u_dir;
#endif
};


void JumpLFIntegrator::AssembleRHSElementVect(
   const FiniteElement &el, FaceElementTransformations &Trans, Vector &elvect)
{
#ifdef MFEM_THREAD_SAFE
   Vector shape;
   Vector nor;
   Vector u_dir;
#endif
   const int dim = el.GetDim();
   const int ndofs = el.GetDof();
   const int nvdofs = dim*ndofs;

   elvect.SetSize(nvdofs);
   elvect = 0.0;

   shape.SetSize(ndofs);
   nor.SetSize(dim);

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      // may need to change the quadrature order
      const int quad_order = 2 * el.GetOrder();
      // ir = &IntRules.Get(Trans.GetGeometryType(), quad_order);
      ir = &IntRules.Get(Trans.FaceGeom, quad_order);
   }

   for (int pind = 0; pind < ir->GetNPoints(); ++pind)
   {
      const IntegrationPoint &ip = ir->IntPoint(pind);
      // Trans.SetAllIntPoints(&ip);
      Trans.Face->SetIntPoint(&ip);

      uD.Eval(u_dir, *Trans.Face, ip);
      // const IntegrationPoint &eip = Trans.GetElement1IntPoint();
      IntegrationPoint eip;
      Trans.Loc1.Transform(ip, eip);

      el.CalcShape(eip, shape);
      // CalcOrtho(Trans.Jacobian(), nor);
      CalcOrtho(Trans.Face->Jacobian(), nor);

      double wM = ip.weight / Trans.Elem1->Weight();
      wM *= mu->Eval(*Trans.Elem1, eip);

      const double weight = gamma_mu * (nor*nor) * wM;

      for (int d = 0, i = 0; d < dim; ++d)
      {
         const double weightd = weight * u_dir(d);
         for (int dof_index = 0; dof_index < ndofs; ++dof_index, ++i)
         {
            elvect(i) += weightd * shape(dof_index);
         }
      }
   }
}
