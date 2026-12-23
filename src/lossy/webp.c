// SPDX-License-Identifier: Apache-2.0
#include <stdlib.h>
#include "src/webp/encode.h"
#include "src/webp/decode.h"
#include "milc_rate.h"

// Private marker. Ordinary WebP encodes and internal alpha encodes have
// no map, even if a different caller uses WebPPicture.user_data.
int MilcProgress(int percent, const WebPPicture* pic) {
  (void)percent;
  (void)pic;
  return 1;
}

static int valid_image(int w, int h, size_t len) {
  return w > 0 && h > 0 && w <= WEBP_MAX_DIMENSION && h <= WEBP_MAX_DIMENSION &&
         len == (size_t)w * h * 4;
}

size_t milc_webp_encode(const uint8_t* pixels, size_t len, int w, int h,
                        int quality, int method, int lossless, int shaping,
                        const uint8_t* zones, size_t count, int strength,
                        uint8_t** out) {
  WebPConfig config;
  WebPPicture pic;
  WebPMemoryWriter writer;
  MilcRate rate = {zones, strength, 0};
  size_t i;
  int ok;
  *out = NULL;
  if (!pixels || !valid_image(w, h, len) || !WebPConfigInit(&config)) return 0;
  if (zones) {
    if (lossless || shaping < 0 || strength < 0 || strength > 40 ||
        count != (size_t)((w + 15) / 16) * ((h + 15) / 16)) return 0;
    for (i = 0; i < count; ++i) if (zones[i] > 3) return 0;
  }
  config.quality = (float)quality;
  config.method = method;
  config.lossless = config.exact = lossless;
  config.use_sharp_yuv = 1;
  config.alpha_quality = 100;
  if (shaping >= 0) {
    config.sns_strength = shaping;
    config.alpha_compression = 0;  // reuse original ALPH after the trial
  }
  if (!WebPValidateConfig(&config) || !WebPPictureInit(&pic)) return 0;
  pic.width = w;
  pic.height = h;
  pic.use_argb = 1;
  if (zones) {
    pic.user_data = &rate;
    pic.progress_hook = MilcProgress;
  }
  WebPMemoryWriterInit(&writer);
  pic.writer = WebPMemoryWrite;
  pic.custom_ptr = &writer;
  ok = WebPPictureImportRGBA(&pic, pixels, w * 4) && WebPEncode(&config, &pic);
  WebPPictureFree(&pic);
  if (!ok || !writer.size) {
    WebPMemoryWriterClear(&writer);
    return 0;
  }
  *out = writer.mem;
  return writer.size;
}

int milc_webp_matches(const uint8_t* data, size_t len, int w, int h) {
  WebPBitstreamFeatures f;
  return len && WebPGetFeatures(data, len, &f) == VP8_STATUS_OK &&
         !f.has_animation && f.width == w && f.height == h;
}

int milc_webp_decode(const uint8_t* data, size_t len, int w, int h,
                     uint8_t* dest, size_t size) {
  return valid_image(w, h, size) &&
         WebPDecodeRGBAInto(data, len, dest, size, w * 4) != NULL;
}
