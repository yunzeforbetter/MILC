// Internal API pinned to the same libjxl source and Release ABI as the SDK.
#include <cstdint>
#include <utility>
#include "tools/no_memory_manager.h"
#include "tools/ssimulacra2.h"
#include "third_party/skcms/skcms.h"

// Only the encoder needs to parse embedded profiles. No arbitrary profile
// bytes or profile transforms are required by the archive reader.
extern "C" int milc_rgb_to_srgb(const uint8_t* icc, size_t size,
                                uint8_t* rgba, size_t pixels) noexcept {
  skcms_ICCProfile profile;
  if (!skcms_Parse(icc, size, &profile) ||
      profile.data_color_space != skcms_Signature_RGB) return 0;
  if (skcms_ApproximatelyEqualProfiles(&profile, skcms_sRGB_profile())) return 1;
  return skcms_Transform(rgba, skcms_PixelFormat_RGBA_8888, skcms_AlphaFormat_Opaque,
                         &profile, rgba, skcms_PixelFormat_RGBA_8888,
                         skcms_AlphaFormat_Opaque, skcms_sRGB_profile(), pixels) ? 2 : 0;
}

namespace {
jxl::Status fill(jxl::ImageBundle* b, const uint8_t* rgba,
                 uint32_t w, uint32_t h, float bg) {
  JXL_ASSIGN_OR_RETURN(jxl::Image3F color, jxl::Image3F::Create(
    jpegxl::tools::NoMemoryManager(), w, h));
  for (uint32_t y = 0; y < h; ++y) {
    for (int c = 0; c < 3; ++c) {
      float* row = color.PlaneRow(c, y);
      for (uint32_t x = 0; x < w; ++x) {
        const auto* p = rgba + 4 * (size_t(y) * w + x);
        if (bg == 0.f || bg == 1.f) {
          // Preserve the existing 8-bit black/white compositing contract.
          const unsigned base = bg == 1.f ? 255 : 0;
          row[x] = ((p[c] * p[3] + base * (255 - p[3]) + 127) / 255) * (1.f / 255);
        } else {
          // Match the floating-point blend in libjxl's SSIMULACRA2 tool.
          const float alpha = p[3] * (1.f / 255);
          row[x] = alpha * (p[c] * (1.f / 255)) + (1.f - alpha) * bg;
        }
      }
    }
  }
  return b->SetFromImage(std::move(color), jxl::ColorEncoding::SRGB());
}
jxl::Status measure(const uint8_t* a, const uint8_t* b, uint32_t w,
                    uint32_t h, float bg, double* result) {
  jxl::ImageMetadata meta;
  meta.color_encoding = jxl::ColorEncoding::SRGB();
  auto* mm = jpegxl::tools::NoMemoryManager();
  jxl::ImageBundle orig(mm, &meta), distorted(mm, &meta);
  JXL_RETURN_IF_ERROR(fill(&orig, a, w, h, bg));
  JXL_RETURN_IF_ERROR(fill(&distorted, b, w, h, bg));
  JXL_ASSIGN_OR_RETURN(Msssim similarity, ComputeSSIMULACRA2(orig, distorted));
  *result = similarity.Score();
  return true;
}
}  // namespace

extern "C" int milc_s2(const uint8_t* a, const uint8_t* b, uint32_t w,
                       uint32_t h, float bg, double* result) noexcept {
  try {
    return measure(a, b, w, h, bg, result) ? 1 : 0;
  } catch (...) {
    return 0;
  }
}
