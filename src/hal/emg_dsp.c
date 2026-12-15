#include "emg_dsp.h"

#include <math.h>
#include <string.h>

#define FE_IN_ZP   (-5)
#define FE_M128    58637
#define FE_M256    29319
#define LDA_LAM    0.40f

static int16_t g_dc_buf[EMG_DSP_W][8];

static inline int8_t q16_clip(int32_t val, int32_t mult) {
  int32_t q = ((val * mult + 32768) >> 16) + FE_IN_ZP;
  return (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
}

float emg_dsp_build_fe(const int8_t* win, int8_t* dst) {
  for (int p = 0; p < 8; ++p) {
    int32_t s = 0;
    for (int t = 0; t < EMG_DSP_W; ++t) s += win[t * 8 + p];
    int32_t m = (s + (s >= 0 ? 16 : -16)) / EMG_DSP_W;
    for (int t = 0; t < EMG_DSP_W; ++t) g_dc_buf[t][p] = (int16_t)(win[t * 8 + p] - m);
  }
  int32_t tot_av = 0;
  for (int t = 0; t < EMG_DSP_W; ++t) {
    int32_t av[8], sav = 0;
    for (int p = 0; p < 8; ++p) {
      av[p] = g_dc_buf[t][p] < 0 ? -g_dc_buf[t][p] : g_dc_buf[t][p];
      sav += av[p];
    }
    tot_av += sav;
    int32_t rm = sav >> 3;
    for (int p = 0; p < 8; ++p) {
      int32_t dv = (t > 0) ? (g_dc_buf[t][p] - g_dc_buf[t - 1][p]) : 0;
      if (dv < 0) dv = -dv;
      int b = (t * 8 + p) * 4;
      dst[b + 0] = q16_clip(g_dc_buf[t][p], FE_M128);
      dst[b + 1] = q16_clip(av[p], FE_M128);
      dst[b + 2] = q16_clip(av[p] - rm, FE_M128);
      dst[b + 3] = q16_clip(dv, FE_M256);
    }
  }
  return (float)tot_av / (float)(EMG_DSP_W * 8);
}

void emg_dsp_lda_reset_all(emg_lda_t* lda) {
  memset(lda->sum, 0, sizeof(lda->sum));
  memset(lda->sq, 0, sizeof(lda->sq));
  memset(lda->n, 0, sizeof(lda->n));
}

void emg_dsp_lda_reset_class(emg_lda_t* lda, int cls) {
  if (cls < 0 || cls >= EMG_DSP_K) return;
  memset(lda->sum[cls], 0, sizeof(lda->sum[cls]));
  memset(lda->sq[cls], 0, sizeof(lda->sq[cls]));
  lda->n[cls] = 0;
}

void emg_dsp_lda_accum(emg_lda_t* lda, int cls, const int8_t* emb_q) {
  if (cls < 0 || cls >= EMG_DSP_K) return;
  for (int d = 0; d < EMG_DSP_D; ++d) {
    int32_t u = (int32_t)emb_q[d] - EMG_DSP_OUT_ZP;
    lda->sum[cls][d] += u;
    lda->sq[cls][d] += u * u;
  }
  lda->n[cls]++;
}

void emg_dsp_lda_fit(emg_lda_t* lda) {
  static float mu[EMG_DSP_K][EMG_DSP_D];
  static float var[EMG_DSP_D];
  memset(var, 0, sizeof(var));

  for (int c = 0; c < EMG_DSP_K; ++c) {
    float inv = 1.0f / (float)(lda->n[c] > 0 ? lda->n[c] : 1);
    for (int d = 0; d < EMG_DSP_D; ++d) {
      mu[c][d] = (float)lda->sum[c][d] * inv;
      float v = (float)lda->sq[c][d] * inv - mu[c][d] * mu[c][d];
      if (v > 0.0f) var[d] += v;
    }
  }

  float dm = 0.0f;
  for (int d = 0; d < EMG_DSP_D; ++d) {
    var[d] /= (float)EMG_DSP_K;
    dm += var[d];
  }
  dm = fmaxf(dm / (float)EMG_DSP_D, 1e-2f);

  for (int d = 0; d < EMG_DSP_D; ++d) {
    float iv = 1.0f / ((1.0f - LDA_LAM) * var[d] + LDA_LAM * dm);
    for (int c = 0; c < EMG_DSP_K; ++c) lda->w[c][d] = mu[c][d] * iv;
  }
  for (int c = 0; c < EMG_DSP_K; ++c) {
    float dot = 0.0f;
    for (int d = 0; d < EMG_DSP_D; ++d) dot += mu[c][d] * lda->w[c][d];
    lda->b[c] = -0.5f * dot;
  }
}

uint8_t emg_dsp_lda_score(const emg_lda_t* lda, const int8_t* emb_q, uint8_t cur_cls) {
  float s[EMG_DSP_K];
  for (int c = 0; c < EMG_DSP_K; ++c) {
    float acc = lda->b[c];
    for (int d = 0; d < EMG_DSP_D; ++d) {
      acc += lda->w[c][d] * (float)((int32_t)emb_q[d] - EMG_DSP_OUT_ZP);
    }
    s[c] = acc;
  }
  if (cur_cls < EMG_DSP_K) s[cur_cls] += EMG_DSP_HYST_STAY;

  int best = 0;
  float best_v = s[0];
  for (int c = 1; c < EMG_DSP_K; ++c) {
    if (s[c] > best_v) {
      best_v = s[c];
      best = c;
    }
  }
  return (uint8_t)best;
}
