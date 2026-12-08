// tvm target: c -keys=arm_cpu,cpu -mcpu=cortex-m33
#define TVM_EXPORTS
#include "tvm/runtime/c_runtime_api.h"
#include "tvm/runtime/c_backend_api.h"
#include <math.h>
#include <stdbool.h>


#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <arm_acle.h>

#include <tvm/runtime/crt/error_codes.h>


#if 0 /* arm_acle.h already defines __ror, __pkhbt, __pkhtb */
#define ARM_CPU_INTRINSICS_EXIST
__attribute__((always_inline)) uint32_t __ror(uint32_t op1, uint32_t op2)
{
  op2 %= 32U;
  if (op2 == 0U)
  {
    return op1;
  }
  return (op1 >> op2) | (op1 << (32U - op2));
}

#define __pkhbt(ARG1,ARG2,ARG3) __extension__ ({                            uint32_t __RES, __ARG1 = (ARG1), __ARG2 = (ARG2);   __asm("pkhbt %0, %1, %2, lsl %3" : "=r" (__RES) :  "r" (__ARG1), "r" (__ARG2), "I" (ARG3)  );   __RES;  })

#define __pkhtb(ARG1,ARG2,ARG3) __extension__ ({                            uint32_t __RES, __ARG1 = (ARG1), __ARG2 = (ARG2);   if (ARG3 == 0)     __asm("pkhtb %0, %1, %2" : "=r" (__RES) :  "r" (__ARG1), "r" (__ARG2)  );   else     __asm("pkhtb %0, %1, %2, asr %3" : "=r" (__RES) :  "r" (__ARG1), "r" (__ARG2), "I" (ARG3)  );   __RES;  })
#endif

#ifndef ARM_CPU_MPROFILE_READ_AND_PAD_EXISTS
#define ARM_CPU_MPROFILE_READ_AND_PAD_EXISTS
__attribute__((always_inline)) static inline const int8_t *read_and_pad(const int8_t *source, int32_t *out1, int32_t *out2)
{
    int32_t inA;
    memcpy(&inA, source, 4);
    source += 4;

    int32_t inAbuf1 = __sxtb16(__ror((uint32_t)inA, 8));
    int32_t inAbuf2 = __sxtb16(inA);
    *out2 = (int32_t)(__pkhtb(inAbuf1, inAbuf2, 16));
    *out1 = (int32_t)(__pkhbt(inAbuf2, inAbuf1, 16));

    return source;
}
#endif



#ifdef __cplusplus
extern "C"
#endif
__attribute__((always_inline)) static inline int32_t gemm_1x1_body_rest_IHTGZNIA(
    int32_t K_arg,
    int8_t *aa, int8_t *bb, int32_t *cc,
    int32_t A_stride_arg, int32_t B_stride_arg, int32_t C_stride_arg) {
  int K = K_arg;
  int A_stride = A_stride_arg;
  int B_stride = B_stride_arg;
  int C_stride = C_stride_arg;

  int k_base = (K / 4) * 4;
  switch ( K % 4 ) {
  case 1:
    for (int i = 0; i < 1; i++) {
      for (int j = 0; j < 1; j++) {
        int8_t *a_ptr = &aa[i * A_stride + k_base];
        int8_t *b_ptr = &bb[j * B_stride + k_base];
        cc[i * C_stride + j] = (int32_t) a_ptr[0] * (int32_t) b_ptr[0];
      }
    }
    break;
  case 2:
    for (int i = 0; i < 1; i++) {
      for (int j = 0; j < 1; j++) {
        int8_t *a_ptr = &aa[i * A_stride + k_base];
        int8_t *b_ptr = &bb[j * B_stride + k_base];
        cc[i * C_stride + j] =   (int32_t) a_ptr[0] * (int32_t) b_ptr[0]
                               + (int32_t) a_ptr[1] * (int32_t) b_ptr[1];
      }
    }
    break;
  case 3:
    for (int i = 0; i < 1; i++) {
      for (int j = 0; j < 1; j++) {
        int8_t *a_ptr = &aa[i * A_stride + k_base];
        int8_t *b_ptr = &bb[j * B_stride + k_base];
        cc[i * C_stride + j] =   (int32_t) a_ptr[0] * (int32_t) b_ptr[0]
                               + (int32_t) a_ptr[1] * (int32_t) b_ptr[1]
                               + (int32_t) a_ptr[2] * (int32_t) b_ptr[2];
      }
    }
    break;
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
__attribute__((always_inline)) static inline int32_t gemm_1x1x1_body_loop_IHTGZNIA(
    int8_t *aa, int8_t *bb, int32_t *cc,
    int32_t A_stride_arg, int32_t B_stride_arg, int32_t C_stride_arg) {
  int A_stride = A_stride_arg;
  int B_stride = B_stride_arg;
  int C_stride = C_stride_arg;


  for (int i = 0; i < 1; i++) {
    for (int j = 0; j < 1; j++) {
      int32_t sum = 0;
      for (int l = 0; l < 1; l++) {
        sum += (int32_t) aa[i*A_stride + l] * (int32_t) bb[j*B_stride + l];
      }
      // NOTE: this is the line where `*_body` differs from `*_update`. here
      // we're *setting* the result, instead of accumulating, because we know
      // the `i` and `j` itervars span their entire respective axes.
      cc[i*C_stride + j] = sum;
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
__attribute__((always_inline)) static inline int32_t gemm_1x1x1_body_IHTGZNIA(
    int8_t *aa, int8_t *bb, int32_t *cc,
    int32_t A_stride_arg, int32_t B_stride_arg, int32_t C_stride_arg) {
  int A_stride = A_stride_arg;
  int B_stride = B_stride_arg;
  int C_stride = C_stride_arg;

  int16_t bb_pad[1];
  int32_t retcode = 0;

  if ( 1 < 2 && 1 < 2 ) {
    retcode = gemm_1x1x1_body_loop_IHTGZNIA(aa, bb, cc, A_stride, B_stride, C_stride);
    goto out;
  }

  for (int i = 0; i < 1; i++)
    for (int j = 0; j < 1 / 4; j++)
      read_and_pad(&bb[i*B_stride + j*4], (int32_t*) &bb_pad[i*1 + j*4], (int32_t*) &bb_pad[i*1 + j*4 + 2]);

  for (int i = 0; i < 1; i++) {
    int16_t aa_pad_line[1];
    for (int l = 0; l < 1 / 4; l++)
      read_and_pad(&aa[i*A_stride + l*4], (int32_t*) &aa_pad_line[l*4], (int32_t*) &aa_pad_line[l*4 + 2]);

    for (int j = 0; j < 1; j++) {
      int32_t *aa_ptr = (int32_t *) aa_pad_line;
      int32_t *bb_ptr = (int32_t *) &bb_pad[j*1];
      int32_t sum = 0;
      for (int l = 0; l < 2 * (1 / 4); l++) {
        sum = __smlad(*aa_ptr, *bb_ptr, sum);
        ++ aa_ptr; ++ bb_ptr;
      }
      // NOTE: this is the line where `*_body` differs from `*_update`. here
      // we're *setting* the result, instead of accumulating, because we know
      // the `i` and `j` itervars span their entire respective axes.
      cc[i*C_stride + j] = sum;
    }
  }

  if ( 1 % 4 != 0 )
    gemm_1x1_body_rest_IHTGZNIA(1, aa, bb, cc, A_stride, B_stride, C_stride);

out:
  return retcode;
}

#ifdef __cplusplus
extern "C"
#endif
__attribute__((always_inline)) static inline int32_t gemm_1x1_update_rest_IHTGZNIA(
    int32_t K_arg,
    int8_t *aa, int8_t *bb, int32_t *cc,
    int32_t A_stride_arg, int32_t B_stride_arg, int32_t C_stride_arg) {
  int K = K_arg;
  int A_stride = A_stride_arg;
  int B_stride = B_stride_arg;
  int C_stride = C_stride_arg;

  int k_base = (K / 4) * 4;
  switch ( K % 4 ) {
  case 1:
    for (int i = 0; i < 1; i++) {
      for (int j = 0; j < 1; j++) {
        int8_t *a_ptr = &aa[i * A_stride + k_base];
        int8_t *b_ptr = &bb[j * B_stride + k_base];
        cc[i * C_stride + j] += (int32_t) a_ptr[0] * (int32_t) b_ptr[0];
      }
    }
    break;
  case 2:
    for (int i = 0; i < 1; i++) {
      for (int j = 0; j < 1; j++) {
        int8_t *a_ptr = &aa[i * A_stride + k_base];
        int8_t *b_ptr = &bb[j * B_stride + k_base];
        cc[i * C_stride + j] +=   (int32_t) a_ptr[0] * (int32_t) b_ptr[0]
                                + (int32_t) a_ptr[1] * (int32_t) b_ptr[1];
      }
    }
    break;
  case 3:
    for (int i = 0; i < 1; i++) {
      for (int j = 0; j < 1; j++) {
        int8_t *a_ptr = &aa[i * A_stride + k_base];
        int8_t *b_ptr = &bb[j * B_stride + k_base];
        cc[i * C_stride + j] +=   (int32_t) a_ptr[0] * (int32_t) b_ptr[0]
                                + (int32_t) a_ptr[1] * (int32_t) b_ptr[1]
                                + (int32_t) a_ptr[2] * (int32_t) b_ptr[2];
      }
    }
    break;
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
__attribute__((always_inline)) static inline int32_t gemm_1x1x1_update_loop_IHTGZNIA(
    int8_t *aa, int8_t *bb, int32_t *cc,
    int32_t A_stride_arg, int32_t B_stride_arg, int32_t C_stride_arg) {
  int A_stride = A_stride_arg;
  int B_stride = B_stride_arg;
  int C_stride = C_stride_arg;

  for (int i = 0; i < 1; i++) {
    for (int j = 0; j < 1; j++) {
      int32_t sum = 0;
      for (int l = 0; l < 1; l++) {
        sum += (int32_t) aa[i*A_stride + l] * (int32_t) bb[j*B_stride + l];
      }
      cc[i*C_stride + j] += sum;
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
__attribute__((always_inline)) static inline int32_t gemm_1x1x1_update_IHTGZNIA(
    int8_t *aa, int8_t *bb, int32_t *cc,
    int32_t A_stride_arg, int32_t B_stride_arg, int32_t C_stride_arg) {
  int A_stride = A_stride_arg;
  int B_stride = B_stride_arg;
  int C_stride = C_stride_arg;

  int16_t bb_pad[1];
  int32_t retcode = 0;

  if ( 1 < 2 && 1 < 2 ) {
    retcode = gemm_1x1x1_update_loop_IHTGZNIA(aa, bb, cc, A_stride, B_stride, C_stride);
    goto out;
  }

  for (int i = 0; i < 1; i++)
    for (int j = 0; j < 1 / 4; j++)
      read_and_pad(&bb[i*B_stride + j*4], (int32_t*) &bb_pad[i*1 + j*4], (int32_t*) &bb_pad[i*1 + j*4 + 2]);

  for (int i = 0; i < 1; i++) {
    int16_t aa_pad_line[1];
    for (int l = 0; l < 1 / 4; l++)
      read_and_pad(&aa[i*A_stride + l*4], (int32_t*) &aa_pad_line[l*4], (int32_t*) &aa_pad_line[l*4 + 2]);

    for (int j = 0; j < 1; j++) {
      int32_t *aa_ptr = (int32_t *) aa_pad_line;
      int32_t *bb_ptr = (int32_t *) &bb_pad[j*1];
      int32_t sum = 0;
      for (int l = 0; l < 2 * (1 / 4); l++) {
        sum = __smlad(*aa_ptr, *bb_ptr, sum);
        ++ aa_ptr; ++ bb_ptr;
      }
      cc[i*C_stride + j] += sum;
    }
  }

  if ( 1 % 4 != 0 )
    gemm_1x1_update_rest_IHTGZNIA(1, aa, bb, cc, A_stride, B_stride, C_stride);

out:
  return retcode;
}

#ifdef __cplusplus
extern "C"
#endif
__attribute__((always_inline)) static inline int32_t gemm16_1x1_body_rest_IHTGZNIA(
    int32_t K_arg,
    int16_t *aa, int16_t *bb, int32_t *cc,
    int32_t A_stride_arg, int32_t B_stride_arg, int32_t C_stride_arg) {
  int K = K_arg;
  int A_stride = A_stride_arg;
  int B_stride = B_stride_arg;
  int C_stride = C_stride_arg;

  int k_base = (K / 2) * 2;
  for (int i = 0; i < 1; i++) {
    for (int j = 0; j < 1; j++) {
      int16_t *a_ptr = &aa[i * A_stride + k_base];
      int16_t *b_ptr = &bb[j * B_stride + k_base];
      cc[i * C_stride + j] = (int32_t) a_ptr[0] * (int32_t) b_ptr[0];
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
__attribute__((always_inline)) static inline int32_t gemm16_1x1x1_body_loop_IHTGZNIA(
    int16_t *aa, int16_t *bb, int32_t *cc,
    int32_t A_stride_arg, int32_t B_stride_arg, int32_t C_stride_arg) {
  int A_stride = A_stride_arg;
  int B_stride = B_stride_arg;
  int C_stride = C_stride_arg;

  for (int i = 0; i < 1; i++) {
    for (int j = 0; j < 1; j++) {
      int32_t sum = 0;
      for (int l = 0; l < 1; l++) {
        sum += (int32_t) aa[i*A_stride + l] * (int32_t) bb[j*B_stride + l];
      }
      // NOTE: this is the line where `*_body` differs from `*_update`. here
      // we're *setting* the result, instead of accumulating, because we know
      // the `i` and `j` itervars span their entire respective axes.
      cc[i*C_stride + j] = sum;
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
__attribute__((always_inline)) static inline int32_t gemm16_1x1x1_body_IHTGZNIA(
    int16_t *aa, int16_t *bb, int32_t *cc,
    int32_t A_stride_arg, int32_t B_stride_arg, int32_t C_stride_arg) {
  int A_stride = A_stride_arg;
  int B_stride = B_stride_arg;
  int C_stride = C_stride_arg;

  int32_t retcode = 0;

  if ( 1 < 2 && 1 < 2 ) {
    retcode = gemm16_1x1x1_body_loop_IHTGZNIA(aa, bb, cc, A_stride, B_stride, C_stride);
    goto out;
  }

  if(((uint32_t)aa & 0x3) != 0 || ((uint32_t)bb & 0x3) != 0){
    retcode = kTvmErrorFunctionCallInvalidArg;
    goto out;
  }

  for (int i = 0; i < 1; i++) {
    for (int j = 0; j < 1; j++) {
      int32_t aa_vector[1 / 2];
      int32_t bb_vector[1 / 2];
      memcpy(&aa_vector, &aa[i * A_stride], sizeof(aa_vector));
      memcpy(&bb_vector, &bb[j * B_stride], sizeof(bb_vector));

      int32_t sum = 0;
      for (int l = 0; l < 1 / 2; l++) {
        sum = __smlad(aa_vector[l], bb_vector[l], sum);
      }
      // NOTE: this is the line where `*_body` differs from `*_update`. here
      // we're *setting* the result, instead of accumulating, because we know
      // the `i` and `j` itervars span their entire respective axes.
      cc[i*C_stride + j] = sum;
    }
  }

  if ( 1 % 2 != 0 )
    gemm16_1x1_body_rest_IHTGZNIA(1, aa, bb, cc, A_stride, B_stride, C_stride);

out:
  return retcode;
}

#ifdef __cplusplus
extern "C"
#endif
__attribute__((always_inline)) static inline int32_t gemm16_1x1_update_rest_IHTGZNIA(
    int32_t K_arg,
    int16_t *aa, int16_t *bb, int32_t *cc,
    int32_t A_stride_arg, int32_t B_stride_arg, int32_t C_stride_arg) {
  int K = K_arg;
  int A_stride = A_stride_arg;
  int B_stride = B_stride_arg;
  int C_stride = C_stride_arg;

  int k_base = (K / 2) * 2;
  for (int i = 0; i < 1; i++) {
    for (int j = 0; j < 1; j++) {
      int16_t *a_ptr = &aa[i * A_stride + k_base];
      int16_t *b_ptr = &bb[j * B_stride + k_base];
      cc[i * C_stride + j] += (int32_t) a_ptr[0] * (int32_t) b_ptr[0];
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
__attribute__((always_inline)) static inline int32_t gemm16_1x1x1_update_loop_IHTGZNIA(
    int16_t *aa, int16_t *bb, int32_t *cc,
    int32_t A_stride_arg, int32_t B_stride_arg, int32_t C_stride_arg) {
  int A_stride = A_stride_arg;
  int B_stride = B_stride_arg;
  int C_stride = C_stride_arg;

  for (int i = 0; i < 1; i++) {
    for (int j = 0; j < 1; j++) {
      int32_t sum = 0;
      for (int l = 0; l < 1; l++) {
        sum += (int32_t) aa[i*A_stride + l] * (int32_t) bb[j*B_stride + l];
      }
      cc[i*C_stride + j] += sum;
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
__attribute__((always_inline)) static inline int32_t gemm16_1x1x1_update_IHTGZNIA(
    int16_t *aa, int16_t *bb, int32_t *cc,
    int32_t A_stride_arg, int32_t B_stride_arg, int32_t C_stride_arg) {
  int A_stride = A_stride_arg;
  int B_stride = B_stride_arg;
  int C_stride = C_stride_arg;

  int32_t retcode = 0;

  if ( 1 < 2 && 1 < 2 ) {
    retcode = gemm16_1x1x1_update_loop_IHTGZNIA(aa, bb, cc, A_stride, B_stride, C_stride);
    goto out;
  }

  for (int i = 0; i < 1; i++) {
    for (int j = 0; j < 1; j++) {
      int32_t aa_vector[1 / 2];
      int32_t bb_vector[1 / 2];
      memcpy(&aa_vector, &aa[i * A_stride], sizeof(aa_vector));
      memcpy(&bb_vector, &bb[j * B_stride], sizeof(bb_vector));

      int32_t sum = 0;
      for (int l = 0; l < 1 / 2; l++) {
        sum = __smlad(aa_vector[l], bb_vector[l], sum);
      }
      cc[i*C_stride + j] += sum;
    }
  }

  if ( 1 % 2 != 0 )
    gemm16_1x1_update_rest_IHTGZNIA(1, aa, bb, cc, A_stride, B_stride, C_stride);

out:
  return retcode;
}

#ifdef __cplusplus
extern "C"
#endif
__attribute__((always_inline)) static inline int32_t gemm_1x1x1_reset_IHTGZNIA(int32_t *cc, int32_t C_stride) {
  for (int i = 0; i < 1; i++) {
    for (int j = 0; j < 1; j++) {
      cc[i*C_stride + j] = 0;
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_outroom_fused_layout_transform_add_multiply_floor_clip_cast_nn_pad(float* __restrict__ p0, int8_t* __restrict__ T_pad, uint8_t* __restrict__ global_const_workspace_2_var, uint8_t* __restrict__ global_workspace_3_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_outroom_fused_nn_conv2d_add_multiply_right_shift_clip_cast(int8_t* __restrict__ p0, uint8_t* __restrict__ T_cast, uint8_t* __restrict__ global_const_workspace_4_var, uint8_t* __restrict__ global_workspace_5_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_outroom_fused_nn_conv2d_subtract_add_multiply_right_shift_clip_cast(int8_t* __restrict__ p0, uint8_t* __restrict__ T_cast, uint8_t* __restrict__ global_const_workspace_8_var, uint8_t* __restrict__ global_workspace_9_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_outroom_fused_nn_dense_subtract_add_multiply_right_shift_clip_cast(int8_t* __restrict__ p0, float* __restrict__ T_cast, uint8_t* __restrict__ global_const_workspace_14_var, uint8_t* __restrict__ global_workspace_15_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_outroom_fused_nn_max_pool2d(uint8_t* __restrict__ p0, uint8_t* __restrict__ pool_max, uint8_t* __restrict__ global_const_workspace_10_var, uint8_t* __restrict__ global_workspace_11_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_outroom_fused_nn_pad_cast_add_cast(uint8_t* __restrict__ p0, int8_t* __restrict__ T_cast, uint8_t* __restrict__ global_const_workspace_6_var, uint8_t* __restrict__ global_workspace_7_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_outroom_fused_reshape_cast_add_cast(uint8_t* __restrict__ p0, int8_t* __restrict__ T_cast, uint8_t* __restrict__ global_const_workspace_12_var, uint8_t* __restrict__ global_workspace_13_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_outroom___tvm_main__(float* input_buffer_var, float* output_buffer_var, uint8_t* global_const_workspace_0_var, uint8_t* global_workspace_1_var);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL float floorf(float);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t gemm_1x1x1_reset_IHTGZNIA(int32_t*, int32_t);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t gemm_1x1x1_update_IHTGZNIA(int8_t*, int8_t*, int32_t*, int32_t, int32_t, int32_t);
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_outroom_fused_layout_transform_add_multiply_floor_clip_cast_nn_pad(float* __restrict__ p0, int8_t* __restrict__ T_pad, uint8_t* __restrict__ global_const_workspace_2_var, uint8_t* __restrict__ global_workspace_3_var) {
  void* fused_layout_transform_add_constant_let = (&(global_const_workspace_2_var[4240]));
  void* fused_layout_transform_constant_let = (&(global_const_workspace_2_var[4032]));
  for (int32_t ax0_ax1_fused_ax2_fused = 0; ax0_ax1_fused_ax2_fused < 52; ++ax0_ax1_fused_ax2_fused) {
    for (int32_t ax3_outer = 0; ax3_outer < 9; ++ax3_outer) {
      for (int32_t ax3_inner = 0; ax3_inner < 16; ++ax3_inner) {
        if (((ax3_outer * 8) + (ax3_inner >> 1)) < 65) {
          int32_t cse_var_2 = (ax3_outer * 16);
          int32_t cse_var_1 = (cse_var_2 + ax3_inner);
          int8_t condval;
          if (((1 <= cse_var_1) && (cse_var_1 < 129))) {
            float v_ = floorf(((p0[((((ax3_outer * 832) + (ax3_inner * 52)) + ax0_ax1_fused_ax2_fused) - 52)] + ((float*)fused_layout_transform_constant_let)[ax0_ax1_fused_ax2_fused]) * ((float*)fused_layout_transform_add_constant_let)[ax0_ax1_fused_ax2_fused]));
            float v__1 = (v_) < (1.270000e+02f) ? (v_) : (1.270000e+02f);
            condval = ((int8_t)((v__1) > (-1.280000e+02f) ? (v__1) : (-1.280000e+02f)));
          } else {
            condval = (int8_t)0;
          }
          T_pad[(((ax0_ax1_fused_ax2_fused * 130) + cse_var_2) + ax3_inner)] = condval;
        }
      }
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_outroom_fused_nn_conv2d_add_multiply_right_shift_clip_cast(int8_t* __restrict__ p0, uint8_t* __restrict__ T_cast, uint8_t* __restrict__ global_const_workspace_4_var, uint8_t* __restrict__ global_workspace_5_var) {
  void* fused_nn_conv2d_add_multiply_constant_let = (&(global_const_workspace_4_var[5024]));
  void* fused_nn_conv2d_add_constant_let = (&(global_const_workspace_4_var[5088]));
  void* fused_nn_conv2d_constant_let = (&(global_const_workspace_4_var[4960]));
  void* fused_constant_let = (&(global_const_workspace_4_var[0]));
  void* data_vec_let = (&(global_workspace_5_var[0]));
  for (int32_t w = 0; w < 32; ++w) {
    for (int32_t ci = 0; ci < 52; ++ci) {
      for (int32_t vw = 0; vw < 6; ++vw) {
        ((int8_t*)data_vec_let)[(((w * 312) + (ci * 6)) + vw)] = p0[(((ci * 130) + (w * 4)) + vw)];
      }
    }
  }
  for (int32_t ax1_outer = 0; ax1_outer < 4; ++ax1_outer) {
    void* conv_let = (&(global_workspace_5_var[12032]));
    for (int32_t ax3_outer = 0; ax3_outer < 32; ++ax3_outer) {
      for (int32_t vw_init = 0; vw_init < 4; ++vw_init) {
        for (int32_t vc_init = 0; vc_init < 4; ++vc_init) {
          ((int32_t*)conv_let)[((vw_init * 4) + vc_init)] = 0;
        }
      }
      for (int32_t ci_1 = 0; ci_1 < 52; ++ci_1) {
        for (int32_t vw_1 = 0; vw_1 < 4; ++vw_1) {
          for (int32_t vc = 0; vc < 4; ++vc) {
            int32_t cse_var_1 = ((vw_1 * 4) + vc);
            ((int32_t*)conv_let)[cse_var_1] = (((int32_t*)conv_let)[cse_var_1] + (((int32_t)((int8_t*)data_vec_let)[(((ax3_outer * 312) + (ci_1 * 6)) + vw_1)]) * ((int32_t)((int8_t*)fused_constant_let)[(((ax1_outer * 624) + (ci_1 * 12)) + vc)])));
          }
        }
        for (int32_t vw_2 = 0; vw_2 < 4; ++vw_2) {
          for (int32_t vc_1 = 0; vc_1 < 4; ++vc_1) {
            int32_t cse_var_2 = ((vw_2 * 4) + vc_1);
            ((int32_t*)conv_let)[cse_var_2] = (((int32_t*)conv_let)[cse_var_2] + (((int32_t)((int8_t*)data_vec_let)[((((ax3_outer * 312) + (ci_1 * 6)) + vw_2) + 1)]) * ((int32_t)((int8_t*)fused_constant_let)[((((ax1_outer * 624) + (ci_1 * 12)) + vc_1) + 4)])));
          }
        }
        for (int32_t vw_3 = 0; vw_3 < 4; ++vw_3) {
          for (int32_t vc_2 = 0; vc_2 < 4; ++vc_2) {
            int32_t cse_var_3 = ((vw_3 * 4) + vc_2);
            ((int32_t*)conv_let)[cse_var_3] = (((int32_t*)conv_let)[cse_var_3] + (((int32_t)((int8_t*)data_vec_let)[((((ax3_outer * 312) + (ci_1 * 6)) + vw_3) + 2)]) * ((int32_t)((int8_t*)fused_constant_let)[((((ax1_outer * 624) + (ci_1 * 12)) + vc_2) + 8)])));
          }
        }
      }
      for (int32_t ax3_inner = 0; ax3_inner < 4; ++ax3_inner) {
        for (int32_t ax1_inner = 0; ax1_inner < 4; ++ax1_inner) {
          int32_t cse_var_4 = ((ax1_outer * 4) + ax1_inner);
          int32_t v_ = ((((int32_t*)conv_let)[((ax3_inner * 4) + ax1_inner)] + ((int32_t*)fused_nn_conv2d_constant_let)[cse_var_4]) * ((int32_t*)fused_nn_conv2d_add_constant_let)[cse_var_4]) >> ((int32_t*)fused_nn_conv2d_add_multiply_constant_let)[cse_var_4];
          int32_t v__1 = (v_) < (255) ? (v_) : (255);
          T_cast[((((ax1_outer * 512) + (ax1_inner * 128)) + (ax3_outer * 4)) + ax3_inner)] = ((uint8_t)((v__1) > (0) ? (v__1) : (0)));
        }
      }
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_outroom_fused_nn_conv2d_subtract_add_multiply_right_shift_clip_cast(int8_t* __restrict__ p0, uint8_t* __restrict__ T_cast, uint8_t* __restrict__ global_const_workspace_8_var, uint8_t* __restrict__ global_workspace_9_var) {
  void* fused_nn_conv2d_subtract_add_multiply_constant_let = (&(global_const_workspace_8_var[4576]));
  void* fused_nn_conv2d_subtract_add_constant_let = (&(global_const_workspace_8_var[4704]));
  void* fused_nn_conv2d_constant_1_let = (&(global_const_workspace_8_var[4832]));
  void* fused_nn_conv2d_subtract_constant_let = (&(global_const_workspace_8_var[4448]));
  void* fused_constant_1_let = (&(global_const_workspace_8_var[2496]));
  void* data_vec_let = (&(global_workspace_9_var[4096]));
  for (int32_t w = 0; w < 32; ++w) {
    for (int32_t ci = 0; ci < 16; ++ci) {
      for (int32_t vw = 0; vw < 6; ++vw) {
        ((int8_t*)data_vec_let)[(((w * 96) + (ci * 6)) + vw)] = p0[(((ci * 130) + (w * 4)) + vw)];
      }
    }
  }
  for (int32_t ax1_outer = 0; ax1_outer < 8; ++ax1_outer) {
    void* conv_let = (&(global_workspace_9_var[7168]));
    for (int32_t ax3_outer = 0; ax3_outer < 32; ++ax3_outer) {
      for (int32_t vw_init = 0; vw_init < 4; ++vw_init) {
        for (int32_t vc_init = 0; vc_init < 4; ++vc_init) {
          ((int32_t*)conv_let)[((vw_init * 4) + vc_init)] = 0;
        }
      }
      for (int32_t ci_1 = 0; ci_1 < 16; ++ci_1) {
        for (int32_t vw_1 = 0; vw_1 < 4; ++vw_1) {
          for (int32_t vc = 0; vc < 4; ++vc) {
            int32_t cse_var_1 = ((vw_1 * 4) + vc);
            ((int32_t*)conv_let)[cse_var_1] = (((int32_t*)conv_let)[cse_var_1] + (((int32_t)((int8_t*)data_vec_let)[(((ax3_outer * 96) + (ci_1 * 6)) + vw_1)]) * ((int32_t)((int8_t*)fused_constant_1_let)[(((ax1_outer * 192) + (ci_1 * 12)) + vc)])));
          }
        }
        for (int32_t vw_2 = 0; vw_2 < 4; ++vw_2) {
          for (int32_t vc_1 = 0; vc_1 < 4; ++vc_1) {
            int32_t cse_var_2 = ((vw_2 * 4) + vc_1);
            ((int32_t*)conv_let)[cse_var_2] = (((int32_t*)conv_let)[cse_var_2] + (((int32_t)((int8_t*)data_vec_let)[((((ax3_outer * 96) + (ci_1 * 6)) + vw_2) + 1)]) * ((int32_t)((int8_t*)fused_constant_1_let)[((((ax1_outer * 192) + (ci_1 * 12)) + vc_1) + 4)])));
          }
        }
        for (int32_t vw_3 = 0; vw_3 < 4; ++vw_3) {
          for (int32_t vc_2 = 0; vc_2 < 4; ++vc_2) {
            int32_t cse_var_3 = ((vw_3 * 4) + vc_2);
            ((int32_t*)conv_let)[cse_var_3] = (((int32_t*)conv_let)[cse_var_3] + (((int32_t)((int8_t*)data_vec_let)[((((ax3_outer * 96) + (ci_1 * 6)) + vw_3) + 2)]) * ((int32_t)((int8_t*)fused_constant_1_let)[((((ax1_outer * 192) + (ci_1 * 12)) + vc_2) + 8)])));
          }
        }
      }
      for (int32_t ax3_inner = 0; ax3_inner < 4; ++ax3_inner) {
        for (int32_t ax1_inner = 0; ax1_inner < 4; ++ax1_inner) {
          int32_t cse_var_4 = ((ax1_outer * 4) + ax1_inner);
          int32_t v_ = (((((int32_t*)conv_let)[((ax3_inner * 4) + ax1_inner)] + ((int32_t*)fused_nn_conv2d_subtract_constant_let)[cse_var_4]) - ((int32_t*)fused_nn_conv2d_constant_1_let)[cse_var_4]) * ((int32_t*)fused_nn_conv2d_subtract_add_constant_let)[cse_var_4]) >> ((int32_t*)fused_nn_conv2d_subtract_add_multiply_constant_let)[cse_var_4];
          int32_t v__1 = (v_) < (255) ? (v_) : (255);
          T_cast[((((ax1_outer * 512) + (ax1_inner * 128)) + (ax3_outer * 4)) + ax3_inner)] = ((uint8_t)((v__1) > (0) ? (v__1) : (0)));
        }
      }
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_outroom_fused_nn_dense_subtract_add_multiply_right_shift_clip_cast(int8_t* __restrict__ p0, float* __restrict__ T_cast, uint8_t* __restrict__ global_const_workspace_14_var, uint8_t* __restrict__ global_workspace_15_var) {
  void* fused_nn_dense_subtract_add_multiply_constant_let = (&(global_const_workspace_14_var[5232]));
  void* fused_nn_dense_subtract_add_constant_let = (&(global_const_workspace_14_var[5248]));
  void* fused_nn_dense_constant_let = (&(global_const_workspace_14_var[5264]));
  void* fused_nn_dense_subtract_constant_let = (&(global_const_workspace_14_var[5216]));
  void* fused_constant_2_let = (&(global_const_workspace_14_var[5152]));
  void* dense_let = (&(global_workspace_15_var[32]));
  for (int32_t y_outer = 0; y_outer < 2; ++y_outer) {
    gemm_1x1x1_reset_IHTGZNIA((&(((int32_t*)dense_let)[y_outer])), 1);
    for (int32_t k_outer = 0; k_outer < 32; ++k_outer) {
      gemm_1x1x1_update_IHTGZNIA((&(p0[k_outer])), (&(((int8_t*)fused_constant_2_let)[((y_outer * 32) + k_outer)])), (&(((int32_t*)dense_let)[y_outer])), 1, 1, 1);
    }
  }
  for (int32_t ax1 = 0; ax1 < 2; ++ax1) {
    int32_t v_ = (((((int32_t*)dense_let)[ax1] + ((int32_t*)fused_nn_dense_subtract_constant_let)[ax1]) - ((int32_t*)fused_nn_dense_constant_let)[ax1]) * ((int32_t*)fused_nn_dense_subtract_add_constant_let)[ax1]) >> ((int32_t*)fused_nn_dense_subtract_add_multiply_constant_let)[ax1];
    int32_t v__1 = (v_) < (127) ? (v_) : (127);
    T_cast[ax1] = ((float)((v__1) > (-127) ? (v__1) : (-127)));
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_outroom_fused_nn_max_pool2d(uint8_t* __restrict__ p0, uint8_t* __restrict__ pool_max, uint8_t* __restrict__ global_const_workspace_10_var, uint8_t* __restrict__ global_workspace_11_var) {
  for (int32_t ax0_ax1_fused = 0; ax0_ax1_fused < 32; ++ax0_ax1_fused) {
    pool_max[ax0_ax1_fused] = (uint8_t)0;
    for (int32_t rv1 = 0; rv1 < 128; ++rv1) {
      uint8_t v_ = pool_max[ax0_ax1_fused];
      uint8_t v__1 = p0[((ax0_ax1_fused * 128) + rv1)];
      pool_max[ax0_ax1_fused] = ((v_) > (v__1) ? (v_) : (v__1));
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_outroom_fused_nn_pad_cast_add_cast(uint8_t* __restrict__ p0, int8_t* __restrict__ T_cast, uint8_t* __restrict__ global_const_workspace_6_var, uint8_t* __restrict__ global_workspace_7_var) {
  for (int32_t ax0_ax1_fused_ax2_fused = 0; ax0_ax1_fused_ax2_fused < 16; ++ax0_ax1_fused_ax2_fused) {
    for (int32_t ax3_outer = 0; ax3_outer < 9; ++ax3_outer) {
      for (int32_t ax3_inner = 0; ax3_inner < 16; ++ax3_inner) {
        if (((ax3_outer * 8) + (ax3_inner >> 1)) < 65) {
          int32_t cse_var_2 = (ax3_outer * 16);
          int32_t cse_var_1 = (cse_var_2 + ax3_inner);
          uint8_t condval;
          if (((1 <= cse_var_1) && (cse_var_1 < 129))) {
            condval = p0[((((ax0_ax1_fused_ax2_fused * 128) + cse_var_2) + ax3_inner) - 1)];
          } else {
            condval = (uint8_t)0;
          }
          T_cast[(((ax0_ax1_fused_ax2_fused * 130) + cse_var_2) + ax3_inner)] = ((int8_t)(((int32_t)condval) - 128));
        }
      }
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_outroom_fused_reshape_cast_add_cast(uint8_t* __restrict__ p0, int8_t* __restrict__ T_cast, uint8_t* __restrict__ global_const_workspace_12_var, uint8_t* __restrict__ global_workspace_13_var) {
  for (int32_t ax1_outer = 0; ax1_outer < 2; ++ax1_outer) {
    for (int32_t ax1_inner = 0; ax1_inner < 16; ++ax1_inner) {
      int32_t cse_var_1 = ((ax1_outer * 16) + ax1_inner);
      T_cast[cse_var_1] = ((int8_t)(((int32_t)p0[cse_var_1]) - 128));
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_outroom___tvm_main__(float* input_buffer_var, float* output_buffer_var, uint8_t* global_const_workspace_0_var, uint8_t* global_workspace_1_var) {
  void* sid_5_let = (&(global_workspace_1_var[4096]));
  void* sid_4_let = (&(global_workspace_1_var[0]));
  void* sid_2_let = (&(global_workspace_1_var[9984]));
  void* sid_3_let = (&(global_workspace_1_var[0]));
  void* sid_1_let = (&(global_workspace_1_var[9984]));
  void* sid_6_let = (&(global_workspace_1_var[0]));
  tvmgen_outroom_fused_layout_transform_add_multiply_floor_clip_cast_nn_pad(input_buffer_var, sid_1_let, global_const_workspace_0_var, global_workspace_1_var);
  tvmgen_outroom_fused_nn_conv2d_add_multiply_right_shift_clip_cast(sid_1_let, sid_2_let, global_const_workspace_0_var, global_workspace_1_var);
  tvmgen_outroom_fused_nn_pad_cast_add_cast(sid_2_let, sid_3_let, global_const_workspace_0_var, global_workspace_1_var);
  tvmgen_outroom_fused_nn_conv2d_subtract_add_multiply_right_shift_clip_cast(sid_3_let, sid_4_let, global_const_workspace_0_var, global_workspace_1_var);
  tvmgen_outroom_fused_nn_max_pool2d(sid_4_let, sid_5_let, global_const_workspace_0_var, global_workspace_1_var);
  tvmgen_outroom_fused_reshape_cast_add_cast(sid_5_let, sid_6_let, global_const_workspace_0_var, global_workspace_1_var);
  tvmgen_outroom_fused_nn_dense_subtract_add_multiply_right_shift_clip_cast(sid_6_let, output_buffer_var, global_const_workspace_0_var, global_workspace_1_var);
  return 0;
}

