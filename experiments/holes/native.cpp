#include "vc/core/util/InpaintSurface.hpp"

#include <cstdint>
#include <cstring>
#include <opencv2/core.hpp>

// Stable C ABI for the Python ctypes wrapper. The actual inpainting is the
// unmodified upstream vc::core::util::inpaintSurfaceHoles implementation.
extern "C" int villa_inpaint_xyz(float* xyz, const std::uint8_t* hole,
                                  int rows, int cols, int iterations)
{
    if (xyz == nullptr || hole == nullptr || rows <= 0 || cols <= 0) return -1;

    cv::Mat_<cv::Vec3f> points(rows, cols);
    std::memcpy(points.ptr<float>(), xyz,
                static_cast<std::size_t>(rows) * cols * 3 * sizeof(float));

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (hole[static_cast<std::size_t>(r) * cols + c]) {
                points(r, c) = cv::Vec3f(-1.f, -1.f, -1.f);
            }
        }
    }

    // At zero omit optional arguments intentionally: this exercises Villa's defaults
    // (median inferred unit spacing and max_iters=2000).
    const int filled = iterations == 0 ? vc::core::util::inpaintSurfaceHoles(points)
        : vc::core::util::inpaintSurfaceHoles(points, 0.0, iterations);

    std::memcpy(xyz, points.ptr<float>(),
                static_cast<std::size_t>(rows) * cols * 3 * sizeof(float));
    return filled;
}

#include "biharmonic.hpp"
extern "C" int scrolljoin_biharmonic(float* xyz, int rows, int cols)
{
    if (!xyz || rows<=0 || cols<=0) return -1;
    try {
        cv::Mat_<cv::Vec3f> points(rows, cols, reinterpret_cast<cv::Vec3f*>(xyz));
        return scrolljoin::biharmonic(points);
    } catch (...) {
        return -1;
    }
}

namespace vc::core::util {
    int screenedHoles(cv::Mat_<cv::Vec3f>&,double,int,double,int*);
}
extern "C" int scrolljoin_screen(float* xyz, int rows, int cols, double limit, int* proof, int steps)
{
    if (!xyz || rows<=0 || cols<=0 || !proof || !(limit>0)) return -1;
    try {
        cv::Mat_<cv::Vec3f> points(rows, cols, reinterpret_cast<cv::Vec3f*>(xyz));
        return vc::core::util::screenedHoles(points,0.,steps,limit,proof);
    } catch (...) {
        return -1;
    }
}

// The OpenMP setting alone may not constrain OpenCV's TBB worker pool.
extern "C" int scrolljoin_cpu_setup()
{
    const int previous = cv::getNumThreads();
    cv::setNumThreads(1);
    return previous;
}
