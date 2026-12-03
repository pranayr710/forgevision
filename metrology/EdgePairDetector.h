#ifndef EDGE_PAIR_DETECTOR_H
#define EDGE_PAIR_DETECTOR_H

#include <algorithm>
#include <cmath>
#include <vector>

namespace EdgePairDetector {

    struct EdgePair {
        int firstIdx = -1;
        int secondIdx = -1;
        bool valid = false;
    };

    /**
     * @brief The two edges of a part along one ray: the strongest gradient
     *        peak and its opposite-polarity partner (see below), returned in
     *        ray order (firstIdx < secondIdx).
     */
    inline EdgePair findEdgePairs(
        const std::vector<double>& gradient,
        double magnitudeThreshold = 10.0,
        int minGap = 20
    ) {
        if (gradient.size() < static_cast<size_t>(minGap)) return {};

        // Local maxima of |gradient| above the threshold.
        std::vector<int> peaks;
        for (int i = 1; i < (int)gradient.size() - 1; ++i) {
            const double a = std::abs(gradient[i]);
            if (a > magnitudeThreshold &&
                a > std::abs(gradient[i - 1]) && a > std::abs(gradient[i + 1]))
                peaks.push_back(i);
        }
        if (peaks.size() < 2) return {};

        // 1. The strongest edge, wherever it is.
        int strongest = -1;
        for (int i : peaks)
            if (strongest < 0 || std::abs(gradient[i]) > std::abs(gradient[strongest]))
                strongest = i;

        // 2. Its partner: the strongest peak of OPPOSITE polarity at least
        //    minGap away, on the side polarity says it must be. Entering a
        //    part and leaving it change brightness in opposite directions,
        //    so a falling edge pairs with a rising edge after it, and a
        //    rising edge with a falling edge before it.
        //
        //    This used to be "the strongest peak AFTER the strongest one",
        //    any polarity: a part whose far edge had more contrast lost the
        //    ray entirely, and on a clean back-lit shaft that was every ray
        //    (tests/test_subpixel.cpp, EdgePair.*).
        const bool strongestFalls = gradient[strongest] < 0;
        int partner = -1;
        for (int i : peaks) {
            if (std::abs(i - strongest) < minGap) continue;
            if ((gradient[i] < 0) == strongestFalls) continue;         // same polarity
            if (strongestFalls ? (i < strongest) : (i > strongest)) continue; // wrong side
            if (partner < 0 || std::abs(gradient[i]) > std::abs(gradient[partner]))
                partner = i;
        }
        if (partner < 0) return {};

        EdgePair result;
        result.firstIdx = std::min(strongest, partner);
        result.secondIdx = std::max(strongest, partner);
        result.valid = true;
        return result;
    }

} // namespace EdgePairDetector

#endif // EDGE_PAIR_DETECTOR_H
