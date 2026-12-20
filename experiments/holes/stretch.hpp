#pragma once
#include <opencv2/core.hpp>
#include <cmath>

// Returns the number of disjoint grid-edge runs certified to violate the
// caller's edge limit. Run on one interior component of the original grid.
namespace scrolljoin {
inline int forcedRuns(const cv::Mat_<cv::Vec3f>& p, const cv::Mat& labels, int component,
                      int r0, int r1, int c0, int c1, double limit) {
    CV_Assert(labels.type()==CV_32S && p.size()==labels.size() && component>0);
    CV_Assert(0<r0 && r0<=r1 && r1<p.rows-1 && 0<c0 && c0<=c1 && c1<p.cols-1);
    CV_Assert(limit>0.0 && std::isfinite(limit));
    int bad=0;
    for (int r=r0; r<=r1; ++r) for (int c=c0; c<=c1; ++c) {
        if (labels.at<int>(r,c)!=component) continue;
        for (int d=0; d<2; ++d) {
            int dy=d, dx=1-d;
            if (labels.at<int>(r-dy,c-dx)!=0) continue;
            int i=r+dy, j=c+dx, edges=2;
            while (labels.at<int>(i,j)==component) {
                i+=dy; j+=dx; ++edges;
                CV_Assert(i<p.rows && j<p.cols);
            }
            if (labels.at<int>(i,j)!=0) continue;
            const cv::Vec3d a=p(r-dy,c-dx), b=p(i,j);
            // Round conservatively near the threshold. Equality is allowed.
            if (cv::norm(a-b)>edges*limit*(1.+1.e-10)) ++bad;
        }
    }
    return bad;
}
}
