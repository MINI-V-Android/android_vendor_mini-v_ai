# MINI-V Vendor AI Daemon & CLI

## 공식 Hexagon N=1 실험 빌드

이 브랜치는 llama.cpp [b13043](https://github.com/ggml-org/llama.cpp/releases/tag/b13043)
(`6606b17dd38199a6320ea788536ab14007ebe60c`)로 `ai_daemon`의 N=1 경로를 빌드합니다.
VINTF HAL 인스턴스와 `vendor-miniv-ai-aidl-V1-ndk`를 기존대로 사용합니다.

1. 릴리스에서 `llama-b13043-bin-android-arm64-snapdragon.tar.gz`를 받아 아래
   명령으로 SHA-256을 확인하고 Soong용 헤더와 라이브러리를 준비합니다.

   ```sh
   bash prebuilts/npu/stage-b13043.sh /path/to/llama-b13043-bin-android-arm64-snapdragon.tar.gz
   ```

2. fuxi의 Android 소스 트리에서 이 브랜치를 `vendor/mini-v/ai`로 사용하고
   `m ai_daemon eyeson_cnn_daemon ai_daemon_cli`를 실행합니다. OpenCL 백엔드는
   `prebuilts/npu/b13043-fuxi/libggml-opencl.so`를 사용합니다. llama.cpp
   b13043의 `ggml-opencl` 타깃을 NDK r28b와 OpenCL-Headers v2025.07.22로
   빌드해 [SM8550 벤더 `libOpenCL.so`](https://github.com/MINI-V-Android/proprietary_vendor_xiaomi_sm8550-common/blob/cac7c1f8743e9ed48de1e8e31aec1be101a0414a/proprietary/vendor/lib64/libOpenCL.so)에 링크한 파일입니다.
3. 기기의 `/data/vendor/miniv_ai/models/eyeson-qwen2.5-vl-3b.gguf`에
   표준 GGUF를 프로비저닝합니다. `system` 서비스가 읽을 수 있도록 소유자와
   `miniv_ai_data_file` 라벨을 확인합니다. 모델 준비 후 `miniv_ai`를 재시작합니다.
4. 기존 HAL의 `isReady`, `createSession`, `inferStream`, `destroySession`으로
   단발 스트리밍, 동일 세션 2턴, 세션 전환 후 복원을 확인합니다.

이 실험 빌드의 `AUTO`와 `SINGLE`은 `HTP0:0`에서 N=1 스트리밍을 사용합니다.
정밀도는 `GGML_HEXAGON_MM_SELECT=2`, `GGML_HEXAGON_OPLOWER=0`으로 고정됩니다.

## EyesOn CNN 데몬

`eyeson_cnn` 서비스는 `/vendor/bin/eyeson_cnn_daemon`에서 기존
`vendor.miniv.ai.eyeson.IEyesOnHal/default` 인스턴스를 등록합니다.
YOLOv6n과 QNN HTP는 이 프로세스에 로드합니다. 채팅·VLM과 QNN GPU 이미지 인코더는
`miniv_ai` 서비스에서 실행합니다. 두 프로세스는
`/data/vendor/miniv_ai/cnn-htp.lock`으로 CNN HTP 실행 상태를 공유합니다.
VLM은 다음 언어 배치를 보내기 전에 상태를 확인합니다.

CNN의 일자별 로그는 `/data/vendor/miniv_ai/cnn-logs/`에서 확인합니다.
프레임별 로그는 기존 `/data/vendor/miniv_ai/cnn-trace` 표시 파일을 만든 후
`eyeson_cnn`을 재시작하면 켜집니다.

## EyesOn 이미지 인코더의 QNN GPU 경로

fuxi 빌드 트리에서 `bash vendor/mini-v/ai/tools/prepare-eyeson-runtime.sh`로
QAIRT 2.42의 GPU 라이브러리를 준비합니다. 이미 HTP 런타임을 준비한 트리에서도
이 명령을 다시 실행할 수 있습니다.

QNN 인코더를 쓰려면 다음 파일을 기기의 `/data/vendor/miniv_ai/models/`에
배치하고 `system:system` 소유권, 읽기 권한 및 `miniv_ai_data_file` 라벨을 확인합니다.
ONNX의 상대 가중치 참조를 위해 두 파일명을 유지합니다.

- `vision-616x448-adreno.onnx`
- `vision-616x448-fp16.weights`

MiniVChat과 EyesOn은 시작 시 한 번 로드한 Qwen2.5-VL 3B의 언어 가중치를
`HTP0:0`에서 공유합니다. 두 요청은 HTP 컨텍스트 하나를 번갈아 사용합니다.
EyesOn이 컨텍스트를 쓰기 전에 활성 MiniVChat 세션의 KV를 스왑 파일에 저장하고,
다음 채팅에서 복원하거나 기존 토큰을 재처리합니다. HTP 프리필 배치는 128 토큰입니다.

모든 근거 JPEG가 640×480이면 QNN GPU 인코더를 사용합니다. 기기에 QNN 파일이
있으면 데몬은 3B 언어 모델을 로드하기 전에 인코더를 초기화해 메모리 피크를 피합니다.
비전 GGUF는 이 경로에서도 이미지 전처리와 언어 모델의 위치 정보 구성에 사용합니다.
다른 해상도, 모델 파일 부재, QNN 세션 초기화 실패 시에는 기존 mtmd GPU 경로로 실행합니다.

`EyesOnVLM`에서 `image_encoder=qnn_gpu`, `qnn_load_us`, `qnn_images`,
`embedding_hits`로 로드·실행·재사용을 확인할 수 있습니다.
QNN 초기화 비용은 `qnn_load_us`, 인코딩은 `image_encode_us`,
언어 단계는 `prefill_us`와 `decode_us`로 기록합니다.

Vision GGUF의 메타데이터만 읽는 경로와 전처리 결과 접근은
`prebuilts/npu/b13043-mtmd/external-embeddings.patch`에 있습니다.
재빌드할 때는 llama.cpp 공식 b13043에 패치를 적용한 뒤 Android NDK r27d로
arm64-v8a, android-30, `c++_static`, Release에서 `mtmd` 공유 라이브러리를 빌드합니다.
`LLAMA_BUILD_MTMD=ON`, `MTMD_VIDEO=OFF`, `GGML_NATIVE=OFF`,
`GGML_OPENMP=OFF`를 사용합니다. 패치한 `mtmd.h`와 대응하는 `mtmd-helper.h`는
`prebuilts/npu/b13043-mtmd/include/miniv-mtmd/`에 배치합니다. 데몬은 이 경로를
명시해 Snapdragon 배포본의 동명 헤더와 구분합니다.

아래는 기존 커스텀 백엔드와 N=2 경로의 참고 문서입니다.

Android 기기(Qualcomm Snapdragon 8 Gen 2 / SM8550)의 Hexagon v73 HTP NPU를 활용하여 Vendor 레벨에서 온디바이스 LLM을 구동하고, Best-of-N (N=2) 병렬 생성 파이프라인 및 지연 스트리밍을 제공하는 핵심 서비스 모듈입니다.

본 프로젝트의 NPU 가속 백엔드 및 라이브러리는 **Scaling LLM** 연구 소스 및 아래 업스트림 오픈소스를 기반으로 빌드되어 동작합니다:
* **[haozixu/htp-ops-lib](https://github.com/haozixu/htp-ops-lib)**: Qualcomm Hexagon HTP 커스텀 연산자(QNN / HTP Operations) 라이브러리
* **[haozixu/llama.cpp-npu](https://github.com/haozixu/llama.cpp-npu)**: Hexagon v73 HTP NPU 가속 백엔드가 통합된 llama.cpp 구현체
* `prebuilts/` 디렉토리에 포함된 바이너리/라이브러리(`libllama-npu`, `libggml-htp-npu`, `libhtp-ops-npu` 등)는 위 소스를 타겟 기기용으로 빌드한 산출물입니다.

---

## 1. 아키텍처 개요

```
┌─────────────────────────────────────────────────────────────┐
│                    Client Applications                      │
│   • Android Framework Apps (Java/Kotlin via AIDL Service)   │
│   • Debug / Terminal CLI (ai_daemon_cli via UNIX Socket)    │
└──────────────────────────────┬──────────────────────────────┘
                               │
            ┌──────────────────┴──────────────────┐
            │                                     │
      [AIDL IPC]                           [UNIX Domain Socket]
 (IMiniVAiHal / Binder)                   (/dev/socket/miniv_ai)
            │                                     │
┌───────────▼─────────────────────────────────────▼───────────┐
│                    ai_daemon (Vendor Service)               │
│  ┌────────────────────────────────────────────────────────┐ │
│  │ MiniVAiHalService (AIDL Stub) / Socket HandleClient    │ │
│  └───────────────────────────┬────────────────────────────┘ │
│                              │                              │
│  ┌───────────────────────────▼────────────────────────────┐ │
│  │ NpuLLMEngine (libnpu-engine-miniv.so)                  │ │
│  │   • N=2 Best-of-N Parallel Decode Loop                 │ │
│  │   • O(1) KV Cache Sequence Branching                   │ │
│  │   • Host CPU Rule-based / Random Evaluator             │ │
│  │   • Delayed Streaming (ANR Prevention)                 │ │
│  │   • Multi-turn Session & Cold History Replay           │ │
│  └───────────────────────────┬────────────────────────────┘ │
└──────────────────────────────┼──────────────────────────────┘
                               │
            ┌──────────────────┴──────────────────┐
            │  libllama-npu / libggml-htp-npu     │
            │  Qualcomm Hexagon DSP (v73 CDSP)    │
            └─────────────────────────────────────┘
```

---

## 2. Daemon 워크플로우 (N=2 Best-of-N 파이프라인)

Hexagon v73 NPU의 32비트 메모리 주소 한계를 고려하면서 생성 품질을 극대화하기 위해 **N=2 병렬 생성 및 지연 스트리밍(Delayed Streaming)** 파이프라인을 채택했습니다.

### 세부 동작 순서

1. **초기화 및 모델 로드 (`load`)**:
   - `DSP_LIBRARY_PATH`를 설정하고 HTP 백엔드 라이브러리(`libggml-htp-npu-prebuilt.so`)를 동적 로드합니다.
   - GGUF 양자화 모델(예: Qwen2.5-1.5B)을 NPU 컨텍스트에 999 레이어로 오프로드합니다.
   - Warmup 디코딩을 수행하여 NPU 캐시 및 HTP 세션을 활성화합니다.

2. **단일 Prefill 연산 (`seq_id = 0`)**:
   - 입력 프롬프트 전체를 1회만 NPU로 전달하여 연산(`llama_decode`)합니다.
   - 이로써 중복 연산 오버헤드를 완전히 제거합니다.

3. **KV 캐시 복제 (`llama_kv_cache_seq_cp`)**:
   - `llama_kv_cache_seq_cp(mCtx, 0, 1, -1, -1)`를 통해 Sequence 0의 KV 캐시 상태를 Sequence 1로 O(1) 복제합니다.

4. **독립 샘플러 구성 (다양성 확보)**:
   - `sampler0` (Seed 1234)과 `sampler1` (Seed 5678)을 독립적으로 초기화하여 두 시퀀스가 서로 다른 후보 답변을 생성하도록 유도합니다.

5. **N=2 병렬 디코딩 루프 (Batch Decode)**:
   - 매 스텝마다 최대 2개의 토큰을 단일 배치에 묶어 NPU로 전송합니다.
   - EOG(문장 종료) 토큰이 먼저 발생한 시퀀스는 배치에서 즉시 제외하여 NPU 부하를 최적화합니다.
   - 디코딩 중에는 앱으로 토큰을 바로 전송하지 않고 각 시퀀스의 버퍼(`tokens0`, `tokens1`)에 조용히 저장합니다.

6. **호스트 CPU 평가 (`evaluate_response`)**:
   - NPU 생성이 완료된 후, 호스트 CPU에서 `rule_evaluator.cpp`의 평가 함수를 실행하여 두 후보 텍스트 중 더 높은 점수를 받은 승자(`bestTokens`, `bestText`)를 결정합니다.

7. **KV 캐시 동기화 및 패자 시퀀스 제거**:
   - 탈락한 시퀀스의 KV 캐시는 `llama_kv_cache_seq_rm`으로 즉시 해제하고, 승자 시퀀스의 상태를 `seq_id 0`으로 정리하여 다음 대화 턴(Multi-turn)에 대비합니다.

8. **지연 스트리밍 (Delayed Streaming)**:
   - 승리한 시퀀스의 토큰 벡터를 순회하며 `onToken` 콜백(또는 소켓 패킷)을 순차 전송합니다.
   - 앱 프론트엔드는 기존 스트리밍 인터페이스 수정 없이 자연스러운 타이핑 UX를 제공받으며, ANR 우려가 해소됩니다.

---

## 3. CLI (`ai_daemon_cli`) 사용 방법

`ai_daemon_cli`는 개발 및 온디바이스 디버깅을 위해 데몬의 UNIX Domain Socket(`/dev/socket/miniv_ai`)에 직접 접속하여 동작을 검증할 수 있는 유틸리티입니다.

### 빌드 및 타겟 기기 실행

```bash
# 모듈 빌드 (Android 빌드 환경)
m ai_daemon ai_daemon_cli

# 타겟 기기 adb 쉘 접속
adb root
adb shell
```

### 1) NPU 모델 로드 (`npu_load`)
데몬이 기동될 때 기본 모델이 자동 로드되지만, 수동으로 다른 모델이나 파라미터로 변경할 때 사용합니다.

```bash
ai_daemon_cli npu_load <modelPath> <backendDir> <nCtx> <nThreads>

# 예시:
ai_daemon_cli npu_load /data/local/tmp/llama.cpp/qwen2.5-1.5b.iq4_nl+q8_0-hmx.gguf /vendor/lib64/miniv-npu 2048 4
```

### 2) NPU 질의 및 생성 (`npu_infer`)
프롬프트를 전달하여 NPU 추론 결과를 터미널로 실시간 스트리밍 출력합니다. (단일/다중 모드 옵션 지정 가능)

```bash
ai_daemon_cli npu_infer "<prompt>" <maxTokens> [multi|single]

# 예시 1: 기본 모드(Default: Multi Best-of-N)
ai_daemon_cli npu_infer "대한민국의 수도는 어디인가요?" 256

# 예시 2: Single 모드 강제 지정 (N=1, Zero-latency 즉시 스트리밍)
ai_daemon_cli npu_infer "대한민국의 수도는 어디인가요?" 256 single
```

**출력 예시:**
```text
대한민국의 수도는 서울특별시입니다. 서울은 정치, 경제, 문화의 중심지 역할을 하고 있습니다.
[DONE]
```

### 3) 디코딩 모드 동적 전환 (`set_mode` / `setprop`)
N=2 다중 디코딩(Best-of-N)과 N=1 단일 디코딩(Single)을 데몬 재시작 없이 자유롭게 전환할 수 있습니다.

**방법 A. CLI 명령어 사용:**
```bash
# 단일 디코딩(실시간 즉시 스트리밍)으로 전환
ai_daemon_cli set_mode single

# 다중 디코딩(N=2 Best-of-N 선별)으로 전환
ai_daemon_cli set_mode multi

# 시스템 프로퍼티/환경변수 자동 감지 모드로 복귀
ai_daemon_cli set_mode auto
```

**방법 B. Android 시스템 프로퍼티(`setprop`) 사용:**
```bash
# 데몬/앱 실행 중 즉시 Single 모드로 전환
adb shell setprop persist.vendor.miniv.decode_mode single

# Multi 모드로 복귀
adb shell setprop persist.vendor.miniv.decode_mode multi
```

### 4) 헬로 테스트 (`HELLO`)
인자 없이 실행하거나 `HELLO` 명령을 보내 데몬 연결 상태를 확인합니다.

```bash
ai_daemon_cli
# 출력: HELLO from miniv_ai
```

---

## 4. 소스 코드 구성

```
android_vendor_mini-v_ai/
├── Android.bp                  # 빌드 설정 (공통 defaults, prebuilts 연결)
├── README.md                   # 본 문서
├── aidl/                       # AIDL 인터페이스 정의
│   └── vendor/miniv/ai/        # IMiniVAiHal.aidl, IMiniVAiStreamCallback.aidl
├── cli/                        # 터미널 테스트 CLI 도구
│   ├── Android.bp              # ai_daemon_cli 빌드 타겟
│   └── main.cpp                # 소켓 연결, NPU_INFER / TOKEN 디코딩 처리
├── daemon/                     # AI 데몬 및 NPU 엔진 소스
│   ├── Android.bp              # libnpu-engine-miniv.so 및 ai_daemon 바이너리 빌드
│   ├── etc/                    # init.mini-v-ai.rc 데몬 서비스 실행 스크립트
│   ├── include/
│   │   ├── base64_util.h       # 소켓 통신용 Base64 인코더/디코더
│   │   ├── hal_service.h       # AIDL HAL 서비스 클래스 정의
│   │   ├── npu_llm_engine.h    # NPU LLM 엔진 헤더
│   │   └── rule_evaluator.h    # 호스트 CPU 평가기 헤더
│   ├── main.cpp                # 데몬 진입점, Binder 및 소켓 서버 구동
│   └── src/
│       ├── hal_service.cpp     # Binder IPC 스트리밍 핸들러
│       ├── npu_llm_engine.cpp  # N=2 병렬 디코딩, KV 캐시 관리, 지연 스트리밍 핵심 로직
│       └── rule_evaluator.cpp  # 룰베이스 / 랜덤 평가기 구현체
├── prebuilts/                  # llama.cpp-npu 빌드 산출물 및 HTP 헤더
└── sepolicy/                   # SELinux vendor policy 규칙
```
