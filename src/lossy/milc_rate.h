// SPDX-License-Identifier: Apache-2.0
// MILC's control map is private to a single synchronous WebPEncode call.
// Only the chosen VP8 modes, segments and coefficients reach the bitstream.
#ifndef MILC_RATE_H
#define MILC_RATE_H
#include "src/enc/vp8i_enc.h"

typedef struct {
  const uint8_t* zones;  // 0 protected, 1 normal, 2 busy, 3 low coverage
  int strength;          // 0 for segment reassignment, otherwise percent
  int remapped;
} MilcRate;

int MilcProgress(int percent, const WebPPicture* pic);

static WEBP_INLINE MilcRate* MilcControl(const VP8Encoder* enc) {
  const WebPPicture* pic = enc->pic_;
  return pic->progress_hook == MilcProgress ? (MilcRate*)pic->user_data : NULL;
}

// Snap each target to an available VP8 segment. Do this before libwebp
// merges equal segments and codes the segment map, never after that point.
static WEBP_INLINE void MilcRemapSegments(VP8Encoder* enc) {
  static const int delta[4] = {-1, 0, 2, 4};
  MilcRate* const rate = MilcControl(enc);
  int i;
  if (!rate || rate->strength || rate->remapped) return;
  rate->remapped = 1;  // a partition retry must not accumulate offsets
  for (i = 0; i < enc->mb_w_ * enc->mb_h_; ++i) {
    int k, best = enc->mb_info_[i].segment_;
    const int goal = enc->dqm_[best].quant_ + delta[rate->zones[i]];
    for (k = 0; k < enc->segment_hdr_.num_segments_; ++k) {
      if (abs(enc->dqm_[k].quant_ - goal) < abs(enc->dqm_[best].quant_ - goal)) best = k;
    }
    enc->mb_info_[i].segment_ = best;
  }
}

// VP8Decimate processes one macroblock at a time within an encoder. Preserve
// all mutable statistics (especially max_edge_) when restoring its multipliers.
typedef struct {
  int active;
  int i4, i16, uv, mode, t4, t16;
} MilcWeights;

static WEBP_INLINE int MilcScale(int value, int percent) {
  return (value * percent + 50) / 100;
}

static WEBP_INLINE void MilcScaleWeights(VP8EncIterator* it, MilcWeights* saved) {
  const MilcRate* const rate = MilcControl(it->enc_);
  VP8SegmentInfo* m;
  int zone, scale;
  saved->active = 0;
  if (!rate || !rate->strength) return;
  zone = rate->zones[it->y_ * it->enc_->mb_w_ + it->x_];
  if (!zone) return;
  scale = 100 + (zone == 1 ? rate->strength / 2 :
                 zone == 2 ? rate->strength : 2 * rate->strength);
  m = &it->enc_->dqm_[it->mb_->segment_];
  saved->active = 1;
  saved->i4 = m->lambda_i4_;
  saved->i16 = m->lambda_i16_;
  saved->uv = m->lambda_uv_;
  saved->mode = m->lambda_mode_;
  saved->t4 = m->lambda_trellis_i4_;
  saved->t16 = m->lambda_trellis_i16_;
  m->lambda_i4_ = MilcScale(saved->i4, scale);
  m->lambda_i16_ = MilcScale(saved->i16, scale);
  m->lambda_uv_ = MilcScale(saved->uv, scale);
  m->lambda_mode_ = MilcScale(saved->mode, scale);
  m->lambda_trellis_i4_ = MilcScale(saved->t4, scale);
  m->lambda_trellis_i16_ = MilcScale(saved->t16, scale);
}

static WEBP_INLINE void MilcRestoreWeights(VP8EncIterator* it, const MilcWeights* saved) {
  VP8SegmentInfo* m;
  if (!saved->active) return;
  m = &it->enc_->dqm_[it->mb_->segment_];
  m->lambda_i4_ = saved->i4;
  m->lambda_i16_ = saved->i16;
  m->lambda_uv_ = saved->uv;
  m->lambda_mode_ = saved->mode;
  m->lambda_trellis_i4_ = saved->t4;
  m->lambda_trellis_i16_ = saved->t16;
}
#endif
