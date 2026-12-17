#pragma once

#include <dlfcn.h>
#include <stdexcept>

#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"

namespace miniv::ai {

// The CNN and VLM workers share ONNX Runtime. Initialize its C++ API once
// and keep the library resident for the lifetime of both workers.
inline void initializeEyesOnOrt(const char* path) {
  static const bool initialized = [path] {
    void* library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!library) throw std::runtime_error(dlerror());
    auto getApi = reinterpret_cast<decltype(&OrtGetApiBase)>(dlsym(library, "OrtGetApiBase"));
    const OrtApi* api = getApi ? getApi()->GetApi(ORT_API_VERSION) : nullptr;
    if (!api) {
      dlclose(library);
      throw std::runtime_error("ONNX Runtime C API version mismatch");
    }
    Ort::InitApi(api);
    return true;
  }();
  (void)initialized;
}

}  // namespace miniv::ai
