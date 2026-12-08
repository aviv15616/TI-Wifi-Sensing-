#include "inference_scratch.h"

float           g_inference_input_buf[INFERENCE_SCRATCH_WIN_SIZE * INFERENCE_SCRATCH_NUM_SC];
float           g_inference_output_buf[2];
inference_cf32_t g_inference_fft_col_buf[INFERENCE_SCRATCH_WIN_SIZE];
inference_cf32_t g_inference_fft_row_buf[64];
