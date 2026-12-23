import 'package:flutter_test/flutter_test.dart';
import 'package:fushi/i18n/strings.g.dart';
import 'package:fushi/src/asr_host/gpu_acceleration.dart';
import 'package:fushi/src/asr_host/gpu_fallback_text.dart';
import 'package:fushi/src/asr_host/gpu_runtime_pack.dart' show GpuRuntimeKind;
import 'package:fushi_asr_core/asr_core.dart'
    show
        AsrAccelerationPreference,
        AsrEncoderVariant,
        AsrLanguage,
        AsrModelPack,
        AsrModelStatus,
        AsrTranscribePlan,
        OnnxExecutionProvider,
        kAsrJapanesePack,
        kAsrOmnilingualPack;
import 'package:fushi_asr_onnx_ffi/asr_onnx_ffi.dart'
    show CudaDevice, CudaProbe;
import 'package:fushi_compute/fushi_compute.dart' show FfcUpscaleBackend;

AsrTranscribePlan _plan({
  AsrLanguage language = AsrLanguage.japanese,
  AsrEncoderVariant variant = AsrEncoderVariant.int8,
  AsrEncoderVariant? recommendedVariant,
  OnnxExecutionProvider expectedProvider = OnnxExecutionProvider.cpu,
  Set<OnnxExecutionProvider> availableProviders =
      const <OnnxExecutionProvider>{},
  String? probeError,
}) => AsrTranscribePlan(
  language: language,
  variant: variant,
  recommendedVariant: recommendedVariant,
  expectedProvider: expectedProvider,
  modelStatus: const AsrModelStatus(
    ready: true,
    diskBytes: 100,
    totalBytes: 100,
    obtainedBytes: 100,
  ),
  probeError: probeError,
  availableProviders: availableProviders,
);

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  setUp(() => LocaleSettings.setLocale(AppLocale.zhCn));
  tearDown(() => LocaleSettings.setLocale(AppLocale.en));

  group('asrCpuSelectionHint', () {
    test('已装 int8 但当前推荐 fp32（GPU）时提示可切换 GPU 模型（BUG-4128 反向入口）', () {
      final String? hint = asrCpuSelectionHint(
        plan: _plan(
          variant: AsrEncoderVariant.int8,
          recommendedVariant: AsrEncoderVariant.fp32,
          expectedProvider: OnnxExecutionProvider.cpu,
          availableProviders: const <OnnxExecutionProvider>{
            OnnxExecutionProvider.cuda,
          },
        ),
        pack: kAsrJapanesePack,
        preference: AsrAccelerationPreference.auto,
        isMacOS: false,
      );
      expect(hint, t.gpu_fallback_int8_installed);
    });

    test('显存预算低于模型门槛（如 8 GiB 卡跑 Omnilingual 1B）时显示可用与需求显存', () {
      const int budget7GiB = 7 * 1024 * 1024 * 1024;
      final AsrModelPack pack = kAsrOmnilingualPack;
      final String? hint = asrCpuSelectionHint(
        plan: _plan(
          language: AsrLanguage.french,
          variant: AsrEncoderVariant.int8,
          recommendedVariant: AsrEncoderVariant.int8,
          expectedProvider: OnnxExecutionProvider.cpu,
          availableProviders: const <OnnxExecutionProvider>{
            OnnxExecutionProvider.cuda,
          },
        ),
        pack: pack,
        preference: AsrAccelerationPreference.auto,
        isMacOS: false,
        vramBudgetBytes: budget7GiB,
      );
      expect(hint, isNotNull);
      expect(hint, contains('7.0'));
      expect(hint, contains('8.0'));
    });

    test('macOS auto 且 CoreML 可用时提示需手动切换 CoreML', () {
      final String? hint = asrCpuSelectionHint(
        plan: _plan(
          availableProviders: const <OnnxExecutionProvider>{
            OnnxExecutionProvider.coreml,
          },
        ),
        pack: kAsrJapanesePack,
        preference: AsrAccelerationPreference.auto,
        isMacOS: true,
      );
      expect(hint, t.gpu_fallback_macos_coreml_optin);
    });

    test('Windows 运行时未安装 / 需重启 / 驱动过旧分别给出对应提示', () {
      final String? missing = asrCpuSelectionHint(
        plan: _plan(),
        pack: kAsrJapanesePack,
        preference: AsrAccelerationPreference.auto,
        isMacOS: false,
        gpuStatus: const GpuAccelerationStatus(
          supportedPlatform: true,
          preference: GpuRuntimePreference.auto,
          target: GpuRuntimeKind.cuda,
        ),
      );
      expect(
        missing,
        t.gpu_fallback_runtime_missing(name: t.audiobook_transcribe_accel_cuda),
      );

      final String? restart = asrCpuSelectionHint(
        plan: _plan(),
        pack: kAsrJapanesePack,
        preference: AsrAccelerationPreference.auto,
        isMacOS: false,
        gpuStatus: const GpuAccelerationStatus(
          supportedPlatform: true,
          preference: GpuRuntimePreference.auto,
          target: GpuRuntimeKind.directml,
          effective: GpuRuntimeKind.directml,
          installed: <GpuRuntimeKind>{GpuRuntimeKind.directml},
        ),
      );
      expect(
        restart,
        t.gpu_fallback_restart_required(
          name: t.audiobook_transcribe_accel_directml,
        ),
      );

      final String? oldDriver = asrCpuSelectionHint(
        plan: _plan(),
        pack: kAsrJapanesePack,
        preference: AsrAccelerationPreference.auto,
        isMacOS: false,
        gpuStatus: const GpuAccelerationStatus(
          supportedPlatform: true,
          preference: GpuRuntimePreference.cuda,
          detection: GpuDetection(
            cuda: CudaProbe(
              driverVersion: 12080,
              devices: <CudaDevice>[
                CudaDevice(
                  index: 0,
                  name: 'NVIDIA GeForce RTX 4060',
                  computeMajor: 8,
                  computeMinor: 9,
                  totalMemBytes: 8 << 30,
                ),
              ],
            ),
            hasHardwareAdapter: true,
          ),
        ),
      );
      expect(oldDriver, t.gpu_fallback_driver_too_old(version: '12.8'));
    });

    test('走 GPU、显式 cpuOnly 或已有 probeError 时返回 null', () {
      expect(
        asrCpuSelectionHint(
          plan: _plan(
            variant: AsrEncoderVariant.fp32,
            expectedProvider: OnnxExecutionProvider.cuda,
          ),
          pack: kAsrJapanesePack,
          preference: AsrAccelerationPreference.auto,
          isMacOS: false,
        ),
        isNull,
      );
      expect(
        asrCpuSelectionHint(
          plan: _plan(),
          pack: kAsrJapanesePack,
          preference: AsrAccelerationPreference.cpuOnly,
          isMacOS: false,
        ),
        isNull,
      );
      expect(
        asrCpuSelectionHint(
          plan: _plan(probeError: 'probe boom'),
          pack: kAsrJapanesePack,
          preference: AsrAccelerationPreference.auto,
          isMacOS: false,
        ),
        isNull,
      );
    });
  });

  group('musicAnalysisModelWarningText', () {
    test('识别 ORT 1.24.4 DirectML htdemucs DFT ShapeInferenceError 并给出专用指引', () {
      const String raw =
          'Load model from htdemucs.onnx failed: Node (/dft_istft/DFT_6) Op (DFT) '
          '[ShapeInferenceError] is_onesided and inverse attributes cannot be '
          'enabled at the same time';
      expect(
        musicAnalysisModelWarningText(raw),
        t.music_visualizer_htdemucs_dml_incompatible,
      );
    });

    test('其它模型错误原样套进通用模型告警文案', () {
      expect(
        musicAnalysisModelWarningText('out of memory'),
        t.music_visualizer_model_warning(reason: 'out of memory'),
      );
    });
  });

  group('computeBackendStatusLine / onnxBackendStatusLine', () {
    test('GPU 显示后端名，CPU 附具体退回原因', () {
      expect(
        computeBackendStatusLine(backend: FfcUpscaleBackend.cuda),
        t.gpu_backend_running_on(backend: 'CUDA (GPU)'),
      );
      expect(
        computeBackendStatusLine(
          backend: FfcUpscaleBackend.cpu,
          fallbackReason: GpuFallbackReason.lowVramIntegratedGpu,
          detail: 'Intel(R) UHD Graphics',
        ),
        t.gpu_backend_cpu_with_reason(
          reason: t.gpu_fallback_low_vram_igpu(name: 'Intel(R) UHD Graphics'),
        ),
      );
      expect(
        onnxBackendStatusLine(
          provider: OnnxExecutionProvider.cpu,
          fallbackReason: GpuFallbackReason.runtimeNotInstalled,
          missingRuntime: GpuRuntimeKind.cuda,
        ),
        t.gpu_backend_cpu_with_reason(
          reason: t.gpu_fallback_runtime_missing(
            name: t.audiobook_transcribe_accel_cuda,
          ),
        ),
      );
    });
  });
}
