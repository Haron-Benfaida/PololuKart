#ifndef TFLM_RUNNER_H_
#define TFLM_RUNNER_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

bool tflm_init(const unsigned char* model_data, uint8_t* arena, size_t arena_bytes);
bool tflm_invoke(void);
int8_t* tflm_input_int8(void);
const int8_t* tflm_output_int8(void);

#ifdef __cplusplus
}
#endif

#endif
