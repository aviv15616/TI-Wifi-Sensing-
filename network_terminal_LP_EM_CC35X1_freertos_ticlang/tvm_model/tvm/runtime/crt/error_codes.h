#ifndef TVM_RUNTIME_CRT_ERROR_CODES_H_
#define TVM_RUNTIME_CRT_ERROR_CODES_H_
#include <stdint.h>
/* Minimal TVM CRT error codes stub. */
typedef int32_t tvm_crt_error_t;
#define kTvmErrorNoError                    ((tvm_crt_error_t)0)
#define kTvmErrorFunctionCallInvalidArg     ((tvm_crt_error_t)0x12)
#endif
