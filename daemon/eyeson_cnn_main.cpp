#include "eyeson_hal_service.h"
#include "miniv_log.h"

#include <android/log.h>
#include <android/binder_manager.h>
#include <android/binder_process.h>

#include <string>

int main() {
  miniv::ai::InitMinivLog("/data/vendor/miniv_ai/cnn-logs");

  ABinderProcess_setThreadPoolMaxThreadCount(2);
  auto hal = ndk::SharedRefBase::make<miniv::ai::EyesOnHalService>();
  const std::string instance = std::string(miniv::ai::EyesOnHalService::descriptor) + "/default";
  const binder_status_t status = AServiceManager_addService(hal->asBinder().get(), instance.c_str());
  if (status != STATUS_OK) {
    miniv::ai::MinivLog(ANDROID_LOG_ERROR, "EyesOnCNN", "HAL registration failed: %d", status);
    return 1;
  }

  miniv::ai::MinivLog(ANDROID_LOG_INFO, "EyesOnCNN", "HAL registered: %s", instance.c_str());
  ABinderProcess_joinThreadPool();
  return 1;
}
