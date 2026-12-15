#include "tflm_runner.h"

#include <new>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#if defined(__has_include) && __has_include("tensorflow/lite/micro/schema/schema_generated.h")
#include "tensorflow/lite/micro/schema/schema_generated.h"
#else
#include "tensorflow/lite/schema/schema_generated.h"
#endif

namespace {

using EmgOpResolver = tflite::MicroMutableOpResolver<5>;  // 5 ops for folded qarepvgg

alignas(EmgOpResolver) uint8_t g_resolver_storage[sizeof(EmgOpResolver)];
alignas(tflite::MicroInterpreter) uint8_t g_interp_storage[sizeof(tflite::MicroInterpreter)];

EmgOpResolver* g_resolver = nullptr;
tflite::MicroInterpreter* g_interp = nullptr;
bool g_ready = false;

}

extern "C" {

bool tflm_init(const unsigned char* model_data, uint8_t* arena, size_t arena_bytes) {
  g_ready = false;
  if (!model_data || !arena || arena_bytes == 0) return false;

  const tflite::Model* model = tflite::GetModel(model_data);
  if (!model || model->version() != TFLITE_SCHEMA_VERSION) return false;

  if (!g_resolver) {
    g_resolver = new (g_resolver_storage) EmgOpResolver();
    g_resolver->AddConv2D();
    g_resolver->AddAveragePool2D();
    g_resolver->AddConcatenation();
    g_resolver->AddPad();
    g_resolver->AddStridedSlice();
  }

  g_interp = new (g_interp_storage)
      tflite::MicroInterpreter(model, *g_resolver, arena, arena_bytes);
  g_ready = (g_interp->AllocateTensors() == kTfLiteOk);
  return g_ready;
}

bool tflm_invoke(void) {
  return g_ready && (g_interp->Invoke() == kTfLiteOk);
}

int8_t* tflm_input_int8(void) {
  if (!g_ready) return nullptr;
  TfLiteTensor* t = g_interp->input(0);
  return t ? t->data.int8 : nullptr;
}

const int8_t* tflm_output_int8(void) {
  if (!g_ready) return nullptr;
  TfLiteTensor* t = g_interp->output(0);
  return t ? t->data.int8 : nullptr;
}

}
