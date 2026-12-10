#pragma once
#include <juce_audio_utils/juce_audio_utils.h>
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>

struct Stems { std::vector<float> guitar, bass; };   // mono, 44.1 kHz

// Runs htdemucs_6s on a stereo 44.1 kHz signal. Throws std::exception on failure.
inline Stems separate (const juce::AudioBuffer<float>& mix, juce::Thread& thread, std::atomic<float>& progress)
{
    const auto res = juce::File::getSpecialLocation (juce::File::currentExecutableFile)
                         .getParentDirectory().getParentDirectory().getChildFile ("Resources");
    const auto model = res.getChildFile ("htdemucs_6s_fp16weights.onnx");

    // load our own DLL by full path, so Windows' older system copy is never picked up
    static juce::DynamicLibrary dll;
    if (dll.getNativeHandle() == nullptr) dll.open (res.getChildFile ("onnxruntime.dll").getFullPathName());
    using GetBase = const OrtApiBase* (ORT_API_CALL*)();
    auto getBase = reinterpret_cast<GetBase> (dll.getFunction ("OrtGetApiBase"));
    if (getBase == nullptr || ! model.existsAsFile()) throw std::runtime_error ("KI-Dateien fehlen im Plugin-Ordner.");
    Ort::InitApi (getBase()->GetApi (ORT_API_VERSION));

    Ort::Env env;
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads (juce::jmax (1, juce::SystemStats::getNumCpus() / 2));
   #if JUCE_WINDOWS
    Ort::Session session (env, model.getFullPathName().toWideCharPointer(), options);
   #else
    Ort::Session session (env, model.getFullPathName().toRawUTF8(), options);
   #endif

    constexpr int seg = 343980, hop = seg * 3 / 4;
    const int len = mix.getNumSamples();
    Stems out { std::vector<float> ((size_t) len), std::vector<float> ((size_t) len) };
    std::vector<float> weight ((size_t) len), input (2 * seg);
    const int64_t shape[] = { 1, 2, seg };
    const char* inName[] = { "mix" };
    const char* outName[] = { "stems" };
    auto memory = Ort::MemoryInfo::CreateCpu (OrtArenaAllocator, OrtMemTypeDefault);

    for (int start = 0; start < len; start += hop)
    {
        if (thread.threadShouldExit()) throw std::runtime_error ("Abgebrochen.");
        std::fill (input.begin(), input.end(), 0.0f);
        const int n = juce::jmin (seg, len - start);
        for (int c = 0; c < 2; ++c)
            std::copy_n (mix.getReadPointer (c, start), n, input.data() + c * seg);
        auto tensor = Ort::Value::CreateTensor<float> (memory, input.data(), input.size(), shape, 3);
        auto result = session.Run (Ort::RunOptions { nullptr }, inName, &tensor, 1, outName, 1);
        const float* d = result[0].GetTensorData<float>();   // [stem][channel][sample]
        for (int i = 0; i < n; ++i)
        {
            const float w = (float) juce::jmin (i + 1, seg - i) / (seg / 2);   // crossfade segments
            const auto at = (size_t) (start + i);
            out.bass[at]   += w * 0.5f * (d[1 * 2 * seg + i] + d[1 * 2 * seg + seg + i]);
            out.guitar[at] += w * 0.5f * (d[4 * 2 * seg + i] + d[4 * 2 * seg + seg + i]);
            weight[at] += w;
        }
        progress = juce::jmin (1.0f, float (start + n) / float (len));
        if (start + n >= len) break;
    }
    for (int i = 0; i < len; ++i) { out.guitar[(size_t) i] /= weight[(size_t) i]; out.bass[(size_t) i] /= weight[(size_t) i]; }
    return out;
}
