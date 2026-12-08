#ifndef INFERENCE_SCRATCH_H_
#define INFERENCE_SCRATCH_H_

#include <stdint.h>

/* Shared window/FFT scratch storage for presence_inference.c and
 * out_presence_inference.c. Only one of the two inference paths is ever
 * active per csi_get_results session (see g_inference_mode in wlan_cmd.c),
 * so they can safely share one copy of these buffers instead of each
 * holding its own ~28KB static allocation. */
#define INFERENCE_SCRATCH_WIN_SIZE   128
#define INFERENCE_SCRATCH_NUM_SC     52

typedef struct { float re, im; } inference_cf32_t;

extern float           g_inference_input_buf[INFERENCE_SCRATCH_WIN_SIZE * INFERENCE_SCRATCH_NUM_SC];
extern float           g_inference_output_buf[2];
extern inference_cf32_t g_inference_fft_col_buf[INFERENCE_SCRATCH_WIN_SIZE];
extern inference_cf32_t g_inference_fft_row_buf[64];

#endif /* INFERENCE_SCRATCH_H_ */
