#ifndef EMG_DSP_H_
#define EMG_DSP_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EMG_DSP_W          32
#define EMG_DSP_D          64
#define EMG_DSP_K          5
#define EMG_DSP_OUT_ZP     (-128)
#define EMG_DSP_HYST_STAY  16.0f  // schmitt stay margin

typedef struct {
  int32_t sum[EMG_DSP_K][EMG_DSP_D];
  int32_t sq[EMG_DSP_K][EMG_DSP_D];
  int32_t n[EMG_DSP_K];
  float w[EMG_DSP_K][EMG_DSP_D];
  float b[EMG_DSP_K];
} emg_lda_t;

float emg_dsp_build_fe(const int8_t* win_w_by_8, int8_t* dst_int8);
void emg_dsp_lda_reset_all(emg_lda_t* lda);
void emg_dsp_lda_reset_class(emg_lda_t* lda, int cls);
void emg_dsp_lda_accum(emg_lda_t* lda, int cls, const int8_t* emb_q);
void emg_dsp_lda_fit(emg_lda_t* lda);
uint8_t emg_dsp_lda_score(const emg_lda_t* lda, const int8_t* emb_q, uint8_t cur_cls);

#ifdef __cplusplus
}
#endif

#endif
