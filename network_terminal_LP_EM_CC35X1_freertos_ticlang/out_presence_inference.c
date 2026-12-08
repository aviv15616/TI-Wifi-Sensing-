#include "out_presence_inference.h"
#include "tvm_model_outroom/tvmgen_outroom.h"
#include "uart_term.h"
#include "inference_scratch.h"

#include <stdint.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

/* Window accumulation + model I/O.
 * Aliased onto the shared buffers in inference_scratch.c: presence_inference
 * and out_presence_inference are never active at the same time (only one
 * runs per csi_get_results session), so they share one physical copy. */
#define input_buf   g_inference_input_buf
#define output_buf  g_inference_output_buf
#define fft_col_buf g_inference_fft_col_buf
#define fft_row_buf g_inference_fft_row_buf
typedef inference_cf32_t cf32_t;
static int g_sample_count = 0;

/* ------------------------------------------------------------------ */
/* Extract one subcarrier magnitude from csiDataBuf                   */
/* word k: bits 7:0=Im(2k), 15:8=Re(2k), 23:16=Im(2k+1), 31:24=Re(2k+1) */
/* ------------------------------------------------------------------ */
static inline float extract_mag(const uint32_t *buf, int sc_idx)
{
    int    word = sc_idx / 2;
    int    half = sc_idx & 1;
    int8_t im, re;
    if (half == 0) {
        im = (int8_t)((buf[word] >>  0) & 0xFF);
        re = (int8_t)((buf[word] >>  8) & 0xFF);
    } else {
        im = (int8_t)((buf[word] >> 16) & 0xFF);
        re = (int8_t)((buf[word] >> 24) & 0xFF);
    }
    return sqrtf((float)re * re + (float)im * im);
}

/* ------------------------------------------------------------------ */
/* Cooley-Tukey radix-2 in-place FFT  (n must be a power of 2)        */
/* ------------------------------------------------------------------ */
static void fft_core(cf32_t *x, int n)
{
    /* bit-reversal permutation */
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { cf32_t t = x[i]; x[i] = x[j]; x[j] = t; }
    }
    /* butterfly stages */
    for (int len = 2; len <= n; len <<= 1) {
        float ang   = -(float)M_PI / (float)(len >> 1);
        float w_re  = cosf(ang);
        float w_im  = sinf(ang);
        for (int i = 0; i < n; i += len) {
            float cur_re = 1.0f, cur_im = 0.0f;
            for (int k = 0; k < (len >> 1); k++) {
                cf32_t u  = x[i + k];
                float  vr = x[i+k+(len>>1)].re * cur_re - x[i+k+(len>>1)].im * cur_im;
                float  vi = x[i+k+(len>>1)].re * cur_im + x[i+k+(len>>1)].im * cur_re;
                x[i + k]          = (cf32_t){ u.re + vr, u.im + vi };
                x[i + k + (len>>1)] = (cf32_t){ u.re - vr, u.im - vi };
                float nr = cur_re * w_re - cur_im * w_im;
                cur_im   = cur_re * w_im + cur_im * w_re;
                cur_re   = nr;
            }
        }
    }
}

static inline float cf32_mag(cf32_t c)
{
    return sqrtf(c.re * c.re + c.im * c.im);
}

/* ------------------------------------------------------------------ */
/* Preprocessing: raw magnitude matrix (T x S) → model feature        */
/*                                                                      */
/* Mirrors the Python out-of-room pipeline (preprocessing.py --remove-clutter): */
/*   feat = fft_sc( fft_time( l2_norm_rows( remove_dc(Xi) ) ) )       */
/*                                                                      */
/* remove_dc subtracts each subcarrier's temporal mean over the window, */
/* stripping the static/room-fingerprint component so fft_time's near- */
/* DC bin reflects only movement-induced fluctuation. This step is the */
/* only difference from the in-room presence_inference.c pipeline.    */
/* ------------------------------------------------------------------ */
static void preprocess_window(float *mag)
{
    const int T           = OUT_PRESENCE_WIN_SIZE;   /* 128 */
    const int S           = OUT_PRESENCE_NUM_SC;     /* 52  */
    const int FFT_SC_LEN  = 64;
    /* fftshifted center: SC_START = FFT_SC_LEN/2 - S/2 = 32-26 = 6
       Central S bins in the fftshifted 64-point spectrum             */
    const int SC_START    = FFT_SC_LEN / 2 - S / 2;  /* 6 */

    /* ---- 0. Remove DC: subtract each subcarrier's temporal mean over the
       window, matching preprocessing.py's remove_dc(). Must be applied
       here, before L2-normalisation, exactly as in the Python pipeline. */
    for (int s = 0; s < S; s++) {
        float mean = 0.0f;
        for (int t = 0; t < T; t++) mean += mag[t * S + s];
        mean /= (float)T;
        for (int t = 0; t < T; t++) mag[t * S + s] -= mean;
    }

    /* ---- 1. L2-normalise each row (one row = one time step's subcarriers) */
    for (int t = 0; t < T; t++) {
        float *row  = mag + t * S;
        float  norm = 1e-8f;
        for (int s = 0; s < S; s++) norm += row[s] * row[s];
        norm = sqrtf(norm);
        for (int s = 0; s < S; s++) row[s] /= norm;
    }

    /* ---- 2. FFT along time axis (axis=0): one 128-point FFT per subcarrier */
    for (int s = 0; s < S; s++) {
        /* load column s */
        for (int t = 0; t < T; t++) {
            fft_col_buf[t].re = mag[t * S + s];
            fft_col_buf[t].im = 0.0f;
        }
        fft_core(fft_col_buf, T);
        /* fftshift + |.| + log10(|.|+1) → write back into column */
        for (int t = 0; t < T; t++) {
            int   src = (t + T / 2) % T;   /* fftshift: shifted[t] = FFT[(t+64)%128] */
            float m   = cf32_mag(fft_col_buf[src]);
            mag[t * S + s] = log10f(m + 1.0f);
        }
    }

    /* ---- 3. FFT along SC axis (axis=1): one 64-point FFT per frequency row */
    for (int t = 0; t < T; t++) {
        float *row = mag + t * S;
        /* zero-pad S=52 values into a 64-element complex buffer */
        memset(fft_row_buf, 0, sizeof(fft_row_buf));
        for (int s = 0; s < S; s++) {
            fft_row_buf[s].re = row[s];
            fft_row_buf[s].im = 0.0f;
        }
        fft_core(fft_row_buf, FFT_SC_LEN);
        /* fftshift → central S bins → log10(|.|+1) → write back to row
           row[s] = fftshifted_mag[SC_START + s]
           fftshifted[k] = FFT[(k + FFT_SC_LEN/2) % FFT_SC_LEN]
           so src = (SC_START + s + FFT_SC_LEN/2) % FFT_SC_LEN
                  = (s + 6 + 32) % 64
                  = (s + 38) % 64                                      */
        for (int s = 0; s < S; s++) {
            int   src = (s + SC_START + FFT_SC_LEN / 2) % FFT_SC_LEN;
            float m   = cf32_mag(fft_row_buf[src]);
            row[s] = log10f(m + 1.0f);
        }
    }
}

/* ------------------------------------------------------------------ */
/* Public API                                                           */
/* ------------------------------------------------------------------ */

void out_presence_inference_reset(void)
{
    g_sample_count = 0;
}

int out_presence_inference_push(const WlanGetCSIData_t *pCsiData)
{
    int    slot = g_sample_count % OUT_PRESENCE_WIN_SIZE;
    float *row  = &input_buf[slot * OUT_PRESENCE_NUM_SC];

    /* Fill 52 subcarrier magnitudes, skipping DC (index 26) */
    int out_idx = 0;
    for (int sc = 0; sc < 53; sc++) {
        if (sc == 26) continue;
        row[out_idx++] = extract_mag(pCsiData->csiDataBuf, sc);
    }
    g_sample_count++;

    if (g_sample_count < OUT_PRESENCE_WIN_SIZE) return -1;
    if ((g_sample_count % OUT_PRESENCE_WIN_SIZE) != 0) return -1;

    /* Replicate Python preprocessing: fft_sc(fft_time(l2_norm_rows(remove_dc(Xi)))) * 4096 */
    preprocess_window(input_buf);
    for (int i = 0; i < OUT_PRESENCE_WIN_SIZE * OUT_PRESENCE_NUM_SC; i++) {
        input_buf[i] *= 4096.0f;
    }

    /* Debug: show feature range and key DC-DC bin */
    float fmin = input_buf[0], fmax = input_buf[0];
    for (int i = 1; i < OUT_PRESENCE_WIN_SIZE * OUT_PRESENCE_NUM_SC; i++) {
        if (input_buf[i] < fmin) fmin = input_buf[i];
        if (input_buf[i] > fmax) fmax = input_buf[i];
    }
    /* Row 64 is the DC time bin after fftshift; col 26 is the DC SC bin */
    float dc_dc = input_buf[64 * OUT_PRESENCE_NUM_SC + 26];
    Report("\n\r[DBG] out feat min=%.4f max=%.4f dc_dc=%.4f\n\r", fmin, fmax, dc_dc);

    struct tvmgen_outroom_inputs  inputs  = { .input  = input_buf  };
    struct tvmgen_outroom_outputs outputs = { .output = output_buf };
    int32_t rc = tvmgen_outroom_run(&inputs, &outputs);

    int result = (output_buf[1] > output_buf[0]) ? 1 : 0;
    Report("\n\r[OUT_PRESENCE] rc=%ld score=[%.6f, %.6f] -> %s\n\r",
           (long)rc, output_buf[0], output_buf[1],
           result ? "PRESENCE" : "NO PRESENCE");
    return result;
}
