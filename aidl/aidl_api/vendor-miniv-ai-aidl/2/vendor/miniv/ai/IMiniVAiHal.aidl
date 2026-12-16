///////////////////////////////////////////////////////////////////////////////
// THIS FILE IS IMMUTABLE. DO NOT EDIT IN ANY CASE.                          //
///////////////////////////////////////////////////////////////////////////////

// This file is a snapshot of an AIDL file. Do not edit it manually. There are
// two cases:
// 1). this is a frozen version file - do not edit this in any case.
// 2). this is a 'current' file. If you make a backwards compatible change to
//     the interface (from the latest frozen version), the build system will
//     prompt you to update this file with `m <name>-update-api`.
//
// You must not make a backward incompatible change to any AIDL file built
// with the aidl_interface module type with versions property set. The module
// type is used to build AIDL files in a way that they can be used across
// independently updatable components of the system. If a device is shipped
// with such a backward incompatible change, it has a high risk of breaking
// later when a module using the interface is updated, e.g., Mainline modules.

package vendor.miniv.ai;
@VintfStability
interface IMiniVAiHal {
  boolean isReady();
  int createSession(int sessionId);
  int destroySession(int sessionId);
  int inferStream(int sessionId, String prompt, int maxTokens, vendor.miniv.ai.IMiniVAiStreamCallback callback);
  void cancel(int sessionId);
  String getModelInfo();
  int inferMultimodalStream(String requestId, String prompt, int maxTokens, in vendor.miniv.ai.MiniVImage[] evidence, vendor.miniv.ai.IMiniVVlmCallback callback);
  void cancelMultimodal(String requestId);
  const int CREATE_SESSION_ERR_ENGINE_NOT_READY = (-401) /* -401 */;
  const int CREATE_SESSION_ERR_ALREADY_EXISTS = (-402) /* -402 */;
  const int DESTROY_SESSION_ERR_NOT_FOUND = (-403) /* -403 */;
  const int INFER_ERR_ENGINE_NOT_READY = (-404) /* -404 */;
  const int VLM_BUSY = (-405) /* -405 */;
  const int VLM_INVALID = (-406) /* -406 */;
}
