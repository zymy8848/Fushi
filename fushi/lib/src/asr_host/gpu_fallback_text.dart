/// 各功能 UI 共用的 GPU 后端名称与退回 CPU 原因文案（唯一收口点，避免每张页面各自拼写）。
library;

import 'package:fushi/i18n/strings.g.dart';
import 'package:fushi/src/asr_host/gpu_acceleration.dart';
import 'package:fushi/src/asr_host/gpu_runtime_pack.dart' show GpuRuntimeKind;
import 'package:fushi/src/utils/misc/fushi_byte_format.dart';
import 'package:fushi_asr_core/asr_core.dart'
    show
        AsrAccelerationPreference,
        AsrEncoderVariant,
        AsrModelPack,
        AsrTranscribePlan,
        OnnxExecutionProvider;
import 'package:fushi_compute/fushi_compute.dart' show FfcUpscaleBackend;

String gpuRuntimeKindLabel(GpuRuntimeKind kind) => switch (kind) {
  GpuRuntimeKind.cuda => t.audiobook_transcribe_accel_cuda,
  GpuRuntimeKind.directml => t.audiobook_transcribe_accel_directml,
};

String computeBackendLabel(FfcUpscaleBackend backend) => switch (backend) {
  FfcUpscaleBackend.cuda => 'CUDA (GPU)',
  FfcUpscaleBackend.directMl => 'DirectML (GPU)',
  FfcUpscaleBackend.coreMl => 'CoreML',
  FfcUpscaleBackend.xnnpack => 'XNNPACK',
  FfcUpscaleBackend.cpu => 'CPU',
};

String onnxProviderLabel(OnnxExecutionProvider provider) => switch (provider) {
  OnnxExecutionProvider.cuda => 'CUDA (GPU)',
  OnnxExecutionProvider.directml => 'DirectML (GPU)',
  OnnxExecutionProvider.coreml => 'CoreML',
  OnnxExecutionProvider.cpu => 'CPU',
};

/// 将 [GpuFallbackReason] 转为面向用户的清晰原因与修法。
String gpuFallbackReasonText(
  GpuFallbackReason reason, {
  String? detail,
  GpuRuntimeKind? missingRuntime,
}) => switch (reason) {
  GpuFallbackReason.preferenceOff => t.gpu_fallback_pref_off,
  GpuFallbackReason.runtimeNotInstalled => t.gpu_fallback_runtime_missing(
    name: gpuRuntimeKindLabel(missingRuntime ?? GpuRuntimeKind.directml),
  ),
  GpuFallbackReason.restartRequired => t.gpu_fallback_restart_required(
    name: gpuRuntimeKindLabel(missingRuntime ?? GpuRuntimeKind.directml),
  ),
  GpuFallbackReason.nvidiaDriverTooOld =>
    detail != null && detail.isNotEmpty
        ? t.gpu_fallback_driver_too_old(version: detail)
        : t.gpu_fallback_driver_too_old_unknown,
  GpuFallbackReason.nvidiaGpuTooOld => t.gpu_fallback_gpu_too_old(
    sm: detail ?? '< 7.5',
  ),
  GpuFallbackReason.noNvidiaGpu => t.gpu_fallback_no_nvidia,
  GpuFallbackReason.noHardwareAdapter => t.gpu_fallback_no_hardware_gpu,
  GpuFallbackReason.lowVramIntegratedGpu =>
    detail != null && detail.isNotEmpty
        ? t.gpu_fallback_low_vram_igpu(name: detail)
        : t.gpu_fallback_low_vram_igpu_generic,
  GpuFallbackReason.runtimeError => t.gpu_fallback_runtime_error(
    reason: detail ?? 'unknown',
  ),
  GpuFallbackReason.platformCpuOnly => t.gpu_fallback_platform_cpu,
};

/// 格式化「推理后端：...」状态行（GPU 直接显示后端名，CPU 带具体退回原因）。
String computeBackendStatusLine({
  required FfcUpscaleBackend backend,
  GpuFallbackReason? fallbackReason,
  String? detail,
  GpuRuntimeKind? missingRuntime,
}) {
  if (backend != FfcUpscaleBackend.cpu) {
    return t.gpu_backend_running_on(backend: computeBackendLabel(backend));
  }
  if (fallbackReason == null) {
    return t.gpu_backend_running_on(backend: 'CPU');
  }
  return t.gpu_backend_cpu_with_reason(
    reason: gpuFallbackReasonText(
      fallbackReason,
      detail: detail,
      missingRuntime: missingRuntime,
    ),
  );
}

/// 格式化 ONNX [OnnxExecutionProvider] 的「推理后端：...」状态行。
String onnxBackendStatusLine({
  required OnnxExecutionProvider provider,
  GpuFallbackReason? fallbackReason,
  String? detail,
  GpuRuntimeKind? missingRuntime,
}) {
  if (provider != OnnxExecutionProvider.cpu) {
    return t.gpu_backend_running_on(backend: onnxProviderLabel(provider));
  }
  if (fallbackReason == null) {
    return t.gpu_backend_running_on(backend: 'CPU');
  }
  return t.gpu_backend_cpu_with_reason(
    reason: gpuFallbackReasonText(
      fallbackReason,
      detail: detail,
      missingRuntime: missingRuntime,
    ),
  );
}

/// 设置页「GPU 加速环境」卡：当前偏好下目标不可用时的具体原因。
String gpuIneligibilityText(GpuIneligibilityDiagnosis diag) =>
    switch (diag.reason) {
      GpuIneligibleReason.none => '',
      GpuIneligibleReason.nvidiaDriverTooOld =>
        diag.driverCudaVersionLabel != null
            ? t.gpu_fallback_driver_too_old(
                version: diag.driverCudaVersionLabel!,
              )
            : t.gpu_fallback_driver_too_old_unknown,
      GpuIneligibleReason.nvidiaGpuTooOld => t.gpu_fallback_gpu_too_old(
        sm: diag.maxSmLabel ?? '< 7.5',
      ),
      GpuIneligibleReason.noNvidiaGpu => t.gpu_fallback_no_nvidia,
      GpuIneligibleReason.cudaProbeFailed => t.gpu_fallback_runtime_error(
        reason: diag.probeError ?? 'nvcuda',
      ),
      GpuIneligibleReason.noHardwareAdapter => t.gpu_fallback_no_hardware_gpu,
    };

/// 语音识别（转录弹层 / 视频字幕生成）计划落到 CPU 时的说明；走 GPU 或用户显式选 CPU 时为 null。
String? asrCpuSelectionHint({
  required AsrTranscribePlan plan,
  required AsrModelPack pack,
  required AsrAccelerationPreference preference,
  required bool isMacOS,
  GpuAccelerationStatus? gpuStatus,
  int? vramBudgetBytes,
}) {
  if (preference == AsrAccelerationPreference.cpuOnly) return null;
  if (plan.expectedProvider != OnnxExecutionProvider.cpu) return null;
  if (plan.probeError != null) return null;
  // 1. 盘上已装 int8，而当前本机实际推荐 fp32（GPU）：提示用户可切回 GPU 加速（BUG-4128 反向入口）。
  if (plan.variant == AsrEncoderVariant.int8 &&
      plan.recommendedVariant == AsrEncoderVariant.fp32) {
    return t.gpu_fallback_int8_installed;
  }
  // 2. 本机有 GPU EP，但因模型显存预算门槛被推荐为 int8 · CPU（如 8 GiB 卡跑 Omnilingual 1B）。
  final int? requiredBytes = pack.fp32GpuMinBudgetBytes;
  if (requiredBytes != null &&
      plan.availableProviders.isNotEmpty &&
      vramBudgetBytes != null &&
      vramBudgetBytes < requiredBytes) {
    return t.gpu_fallback_vram_budget(
      available: FushiByteFormat.bytes(vramBudgetBytes),
      required: FushiByteFormat.bytes(requiredBytes),
    );
  }
  // 3. macOS auto 档默认 INT8 CPU，但可手动切 CoreML。
  if (isMacOS &&
      preference == AsrAccelerationPreference.auto &&
      plan.availableProviders.contains(OnnxExecutionProvider.coreml)) {
    return t.gpu_fallback_macos_coreml_optin;
  }
  // 4. Windows 上没有 GPU EP：用共享诊断说明（未装运行时 / 需重启 / 驱动太旧 / 已关闭等）。
  if (gpuStatus != null &&
      gpuStatus.supportedPlatform &&
      gpuStatus.active == null) {
    final (
      :GpuFallbackReason reason,
      :String? detail,
      :GpuRuntimeKind? missingRuntime,
    ) = classifyWindowsCpuFallback(
      gpuStatus,
    );
    return gpuFallbackReasonText(
      reason,
      detail: detail,
      missingRuntime: missingRuntime,
    );
  }
  return null;
}

/// 识别音乐分析中已知的 ORT 1.24.4 DirectML core 无法加载 htdemucs 的 ShapeInferenceError。
String musicAnalysisModelWarningText(String rawError) {
  if (rawError.contains('is_onesided') && rawError.contains('inverse')) {
    return t.music_visualizer_htdemucs_dml_incompatible;
  }
  return t.music_visualizer_model_warning(reason: rawError);
}
