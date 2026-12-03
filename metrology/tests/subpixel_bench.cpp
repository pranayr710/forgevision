// Writes results/subpixel.json: edge-location error of both estimators over
// blur, noise and sub-pixel phase, on 8-bit synthetic edges.
//   subpixel_bench > results/subpixel.json
#include "MathUtils.h"
#include "synthetic.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>

using namespace MathUtils;

int main() {
  const std::vector<double> k(DEFAULT_KERNEL, DEFAULT_KERNEL + DEFAULT_KERNEL_SIZE);
  std::printf("{\n  \"what\": \"edge location error in px, 8-bit synthetic step edges, "
              "contrast 180 grey levels, 20 sub-pixel phases x seeds\",\n  \"rows\": [\n");
  bool first = true;
  for (double noise : {0.0, 1.0, 2.0, 4.0})
    for (double sigma : {0.8, 1.2, 2.0}) {
      const int seeds = noise > 0 ? 25 : 1;
      double sp = 0, se = 0, mp = 0, me = 0, tp = 0, te = 0;
      int n = 0, fp = 0, fe = 0;
      for (int s = 1; s <= seeds; ++s)
        for (int ph = 0; ph < 20; ++ph, ++n) {
          const double edge = 50.0 + 0.05 * ph;
          const auto prof = synth::edgeProfile(101, edge, sigma, 40, 220, noise, s);
          auto t0 = std::chrono::steady_clock::now();
          const auto g = computeGradient(gaussianSmooth1D(prof, k));
          const int pk = findPeakGradientIndex(g);
          const auto p = parabolicInterpolate(g, pk);
          auto t1 = std::chrono::steady_clock::now();
          const auto e = fitEdgeModelERF(prof, pk);
          auto t2 = std::chrono::steady_clock::now();
          tp += std::chrono::duration<double, std::micro>(t1 - t0).count();
          te += std::chrono::duration<double, std::micro>(t2 - t1).count();
          if (p.valid) {
            const double d = std::abs(p.position - edge);
            sp += d * d; mp = std::max(mp, d);
          } else ++fp;
          if (e.valid) {
            const double d = std::abs(e.position - edge);
            se += d * d; me = std::max(me, d);
          } else ++fe;
        }
      std::printf("%s    {\"noise_grey\": %.1f, \"blur_sigma_px\": %.1f, \"n\": %d, "
                  "\"parabolic\": {\"rms\": %.4f, \"max\": %.4f, \"failed\": %d, \"us\": %.2f}, "
                  "\"erf\": {\"rms\": %.4f, \"max\": %.4f, \"failed\": %d, \"us\": %.2f}}",
                  first ? "" : ",\n", noise, sigma, n, std::sqrt(sp / std::max(1, n - fp)), mp,
                  fp, tp / n, std::sqrt(se / std::max(1, n - fe)), me, fe, te / n);
      first = false;
    }
  std::printf("\n  ]\n}\n");
}
