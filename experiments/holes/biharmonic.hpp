#pragma once
// Experimental, opt-in XYZ inpainting. Only pass a working copy. Inferred
// geometry can cross layers, and should never become supervision by accident.
#include <Eigen/SparseCholesky>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace scrolljoin {
inline int biharmonic(cv::Mat_<cv::Vec3f>& xyz) {
    const int h = xyz.rows, w = xyz.cols;
    if (h < 3 || w < 3) return 0;
    if (xyz.total() >= static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::length_error("grid too large");
    cv::Mat1b missing(h,w);
    for (int r=0; r<h; ++r)
        for (int c=0; c<w; ++c) {
            auto p=xyz(r,c);
            missing(r,c) = p[0]==-1 || !std::isfinite(p[0]) ||
                !std::isfinite(p[1]) || !std::isfinite(p[2]);
        }
    cv::Mat1i id;
    const int count = cv::connectedComponents(missing,id,8,CV_32S);
    if (count <= 1) return 0;
    std::vector<bool> exterior(count,false);
    for (int r=0; r<h; ++r) exterior[id(r,0)] = exterior[id(r,w-1)] = true;
    for (int c=0; c<w; ++c) exterior[id(0,c)] = exterior[id(h-1,c)] = true;
    // Negative codes -1, -2 denote a fixed value or exterior padding.
    int n=0;
    for (int r=0; r<h; ++r)
        for (int c=0; c<w; ++c) {
            int k=id(r,c);
            id(r,c) = k==0 ? -1 : exterior[k] ? -2 : n++;
        }
    if (n==0) return 0;

    // Each residual is a five-point Laplacian. Include centers on the rim,
    // dropping any stencil crossing the unobserved exterior.
    std::vector<Eigen::Triplet<double>> coefficients;
    coefficients.reserve(6ULL*n);
    Eigen::MatrixXd rhs=Eigen::MatrixXd::Zero(n,3);
    constexpr int dr[]={0,0,0,-1,1}, dc[]={0,-1,1,0,0};
    constexpr double s[]={4,-1,-1,-1,-1};
    int row=0;
    for (int r=1; r<h-1; ++r)
        for (int c=1; c<w-1; ++c) {
            const int k[]={id(r,c),id(r,c-1),id(r,c+1),id(r-1,c),id(r+1,c)};
            bool complete=true, active=false;
            for (int j:k) {complete &= j!=-2; active |= j>=0;}
            if (!active || !complete) continue;
            Eigen::RowVector3d target=Eigen::RowVector3d::Zero();
            for (int l=0;l<5;++l) {
                if (k[l]>=0) coefficients.emplace_back(row,k[l],s[l]);
                else {
                    const auto p=xyz(r+dr[l],c+dc[l]);
                    for (int d=0;d<3;++d) target[d]-=s[l]*p[d];
                }
            }
            for (int l=0;l<5;++l)
                if (k[l]>=0) rhs.row(k[l])+=s[l]*target;
            ++row;
        }
    using Mat=Eigen::SparseMatrix<double>;
    Mat a(row,n);
    a.setFromTriplets(coefficients.begin(),coefficients.end());
    Mat normal=a.transpose()*a;
    Eigen::SimplicialLDLT<Mat> solver(normal);
    if (solver.info()!=Eigen::Success || !(solver.vectorD().minCoeff()>0))
        throw std::runtime_error("unconstrained component");
    const Eigen::MatrixXd out=solver.solve(rhs);
    if (solver.info()!=Eigen::Success || !out.allFinite() ||
        out.cwiseAbs().maxCoeff()>std::numeric_limits<float>::max())
        throw std::runtime_error("invalid biharmonic solution");
    for (int r=0; r<h; ++r)
        for (int c=0; c<w; ++c) {
            int k=id(r,c);
            if (k>=0) for (int d=0;d<3;++d) xyz(r,c)[d]=static_cast<float>(out(k,d));
        }
    return n;
}
}
