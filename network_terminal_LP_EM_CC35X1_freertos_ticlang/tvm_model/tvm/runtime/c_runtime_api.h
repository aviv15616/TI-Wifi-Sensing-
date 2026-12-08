#ifndef TVM_RUNTIME_C_RUNTIME_API_H_
#define TVM_RUNTIME_C_RUNTIME_API_H_

/* Minimal TVM CRT stub for TI MCU NNC generated code.
 * The generated lib0.c / lib1.c only need TVM_DLL for symbol visibility. */
#define TVM_DLL __attribute__((visibility("default")))

#endif /* TVM_RUNTIME_C_RUNTIME_API_H_ */
