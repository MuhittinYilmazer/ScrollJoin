// Optional CPU evaluator for the cubic cylindrical flow of PHerc0332 FR20.
// Uses only public tensor geometry. No training or gradient implementation.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
constexpr float circle = 6.2831853071795864769f;
struct Point {
    float z, y, x;
    Point operator+(Point p) const { return {z+p.z,y+p.y,x+p.x}; }
    Point operator*(float a) const { return {z*a,y*a,x*a}; }
};
struct Stencil {
    int first;
    float w[4];
    explicit Stencil(float t) {
        const float u = std::floor(t);
        first = static_cast<int>(u) - 1;
        const float f = t - u, g = 1.f-f, sq = f*f, cube = sq*f;
        w[0] = g*g*g / 6.f;
        w[1] = (4.f + (3.f*cube - 6.f*sq)) / 6.f;
        w[2] = ((-3.f*cube + 3.f*sq) + 3.f*f + 1.f) / 6.f;
        w[3] = cube / 6.f;
    }
};
struct Polar {
    float z, r, angle, sn, cs;
    explicit Polar(Point p) {
        z = std::clamp(((2.f*p.z-1.f)+1.f)*.5f, 0.f, 1.f);
        float y = p.y*2.f-1.f, x = p.x*2.f-1.f;
        const float eps = std::numeric_limits<float>::epsilon();
        if (std::abs(y) <= eps && std::abs(x) <= eps) {
            r = 0.f; angle = 0.f; sn = 0.f; cs = 1.f;
        } else {
            r = std::min(1.f, std::sqrt(x*x+y*y));
            const float phi = std::atan2(y, x);
            angle = phi < 0.f ? phi+circle : phi;
            sn = std::sin(phi);
            cs = std::cos(phi);
        }
    }
};
struct Lattice {
    const float *values;
    const std::int64_t *rings;
    int nr, nz, width;
    Point sample(const Polar& p, int stage) const {
        const int stride = width*nz;
        const float *slab = values + 3*stage*stride;
        const Stencil along(p.z*(nz-1)), across(p.r*(nr-1));
        Point out{};
        // Ragged rings have distinct angular spacings. Form four periodic
        // taps per radius. A pinned axis has zero velocity.
        int idx[4][4];
        float coeff[4][4];
        for (int j=0; j<4; ++j) {
            const int ring = std::clamp(across.first+j, 0, nr-1);
            const int base = static_cast<int>(rings[ring]);
            const int n = static_cast<int>(rings[ring+1])-base;
            const Stencil angular(p.angle*(float(n)/circle));
            for (int k=0; k<4; ++k) {
                int a = (angular.first+k) % n;
                idx[k][j] = base + (a<0 ? a+n : a);
                coeff[k][j] = ring ? angular.w[k] : 0.f;
            }
        }
        for (int i=0; i<4; ++i) {
            const float *row = slab + width*std::clamp(along.first+i,0,nz-1);
            for (int k=0; k<4; ++k) {
                for (int j=0; j<4; ++j) {
                    const float weight = along.w[i] * coeff[k][j] * across.w[j];
                    const float *v = row+idx[k][j];
                    out.z += weight*v[0];
                    out.y += weight*v[stride];
                    out.x += weight*v[2*stride];
                }
            }
        }
        return {out.z, out.y*p.sn + out.x*p.cs, out.y*p.cs - out.x*p.sn};
    }
};
}

extern "C" int fr20_flow(const float *low, const std::int64_t *lr,
                         const float *high, const std::int64_t *hr,
                         const float *input, float *output, int count, int reverse) {
    const Lattice coarse{low,lr,16,66,755}, fine{high,hr,100,401,31103};
    const float step = (reverse ? -1.f : 1.f)/3.f;
    for (int p=0; p<count; ++p) {
        Point x{input[3*p],input[3*p+1],input[3*p+2]};
        if (!std::isfinite(x.z) || !std::isfinite(x.y) || !std::isfinite(x.x)) return 1;
        for (int t=0; t<2; ++t) {
            const int stage = reverse ? 1-t : t;
            auto v = [&](Point q) {
                const Polar pos(q);
                return coarse.sample(pos,stage) + fine.sample(pos,stage);
            };
            for (int it=0; it<3; ++it) {
                Point a=v(x), b=v(x+a*(step/2)), c=v(x+b*(step/2)), d=v(x+c*step);
                x = x+(a+b*2.f+c*2.f+d)*(step/6.f);
            }
        }
        output[3*p]=x.z; output[3*p+1]=x.y; output[3*p+2]=x.x;
    }
    return 0;
}
