#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include "Separator.h"

constexpr int order = 11, N = 1 << order;
using Spec = std::vector<float>;   // average power per bin, N/2+1 values

static Spec spectrum (const float* x, int len)
{
    juce::dsp::FFT fft (order);
    juce::dsp::WindowingFunction<float> win (N, juce::dsp::WindowingFunction<float>::hann);
    Spec sum (N / 2 + 1, 1.0e-9f);
    std::vector<float> f (2 * N);
    for (int p = 0; p + N <= len; p += N / 2)
    {
        std::fill (f.begin(), f.end(), 0.0f);
        std::copy (x + p, x + p + N, f.begin());
        float e = 0; for (int i = 0; i < N; ++i) e += f[i] * f[i];
        if (e / N < 1.0e-5f) continue;                       // skip silence
        win.multiplyWithWindowingTable (f.data(), N);
        fft.performFrequencyOnlyForwardTransform (f.data());
        for (int b = 0; b <= N / 2; ++b) sum[b] += f[b] * f[b];
    }
    return sum;
}

static float saturate (float x, float drive)
{
    const float g = 1.0f + drive * 8.0f;
    return std::tanh (x * g) / std::sqrt (g);
}

struct Tight   // 120 Hz high-pass before the distortion keeps the low end defined
{
    float lp = 0;
    float process (float x, double sr)
    {
        lp += (1.0f - std::exp (float (-750.0 / sr))) * (x - lp);
        return x - lp;
    }
};

struct Octaver   // one octave down: two crossfading delay taps
{
    std::vector<float> buf; int w = 0; float pos = 0, window = 1, lp1 = 0, lp2 = 0, k = 0;
    void prepare (double sr)
    {
        window = float (0.04 * sr); buf.assign ((size_t) window + 4, 0.0f); w = 0; pos = 0;
        k = 1.0f - std::exp (float (-juce::MathConstants<double>::twoPi * 500.0 / sr));
    }
    float process (float x)
    {
        lp1 += k * (x - lp1); lp2 += k * (lp1 - lp2);        // keep mainly fundamentals
        const int size = (int) buf.size();
        buf[(size_t) w] = lp2;
        float out = 0;
        for (float off : { 0.0f, 0.5f })
        {
            const float d = std::fmod (pos + off * window, window);
            float r = float (w) - d; if (r < 0) r += float (size);
            const int i = int (r); const float fr = r - float (i);
            const float s = buf[(size_t) (i % size)] * (1 - fr) + buf[(size_t) ((i + 1) % size)] * fr;
            const float a = std::sin (juce::MathConstants<float>::pi * d / window);
            out += s * a * a;
        }
        w = (w + 1) % size;
        pos = std::fmod (pos + 0.5f, window);
        return out;
    }
};

static juce::AudioBuffer<float> minPhase (const Spec& mag)   // magnitude -> latency free impulse response
{
    juce::dsp::FFT fft (order);
    std::vector<juce::dsp::Complex<float>> a (N), c (N);
    for (int k = 0; k < N; ++k) a[k] = std::log (juce::jmax (1.0e-3f, mag[k <= N / 2 ? k : N - k]));
    fft.perform (a.data(), c.data(), true);
    for (int n = 1; n < N; ++n) c[n] *= n < N / 2 ? 2.0f : (n == N / 2 ? 1.0f : 0.0f);
    fft.perform (c.data(), a.data(), false);
    for (auto& v : a) v = std::exp (v);
    fft.perform (a.data(), c.data(), true);
    juce::AudioBuffer<float> ir (1, N);
    for (int n = 0; n < N; ++n) ir.setSample (0, n, c[n].real());
    return ir;
}

static juce::AudioBuffer<float> builtInCab (int type, double sr)
{
    // low cut, resonance, presence, high cut (Hz): modern 4x12, vintage 4x12, open 2x12
    const double p[3][4] = { { 85, 120, 2800, 5500 }, { 80, 100, 2200, 4500 }, { 110, 160, 3200, 6200 } };
    const auto& c = p[type];
    Spec mag (N / 2 + 1);
    auto bump = [] (double f, double at, double db) { const double o = std::log2 (f / at); return std::pow (10.0, db / 20.0 * std::exp (-o * o * 3.0)); };
    for (int b = 0; b <= N / 2; ++b)
    {
        const double f = juce::jmax (10.0, b * sr / N);
        mag[b] = float (bump (f, c[1], 4.0) * bump (f, 450.0, -3.0) * bump (f, c[2], 5.0)
                        / std::sqrt ((1.0 + std::pow (c[0] / f, 6.0)) * (1.0 + std::pow (f / c[3], 8.0))));
    }
    return minPhase (mag);
}

static float preamp (float x, float gain)   // two tube-like stages
{
    const float a = std::tanh (x * (1.0f + gain * gain * 60.0f) + 0.15f) - 0.1489f;
    return std::tanh (a * (1.0f + gain * 6.0f));
}

static Spec bands (const Spec& p, double sr)   // 24 log spaced bands in dB, 90 Hz to 7 kHz
{
    Spec out (24);
    for (int i = 0; i < 24; ++i)
    {
        const double f = 90.0 * std::pow (7000.0 / 90.0, i / 23.0);
        const int lo = juce::roundToInt (f / 1.12 * N / sr), hi = juce::jmin (N / 2, juce::roundToInt (f * 1.12 * N / sr));
        double e = 0; for (int b = lo; b <= hi; ++b) e += p[b];
        out[i] = float (10.0 * std::log10 (e / (hi - lo + 1) + 1.0e-12));
    }
    return out;
}

static float crestDb (const std::vector<float>& v)
{
    double e = 0; float peak = 0;
    for (float x : v) { e += x * x; peak = juce::jmax (peak, std::abs (x)); }
    return float (20.0 * std::log10 (peak / std::sqrt (e / juce::jmax (1, (int) v.size()) + 1.0e-12) + 1.0e-9));
}

// median crest factor over short blocks: a robust measure of how hard the signal is distorted
static float blockCrestDb (const std::vector<float>& v)
{
    std::vector<float> c;
    for (size_t p = 0; p + 2048 <= v.size(); p += 1024)
    {
        double e = 0; float pk = 0;
        for (size_t i = p; i < p + 2048; ++i) { e += v[i] * v[i]; pk = juce::jmax (pk, std::abs (v[i])); }
        const double rms = std::sqrt (e / 2048.0);
        if (rms < 0.003) continue;
        c.push_back (float (20.0 * std::log10 (pk / rms)));
    }
    if (c.empty()) return crestDb (v);
    std::sort (c.begin(), c.end());
    return c[c.size() / 2];
}

using Shelf = juce::dsp::IIR::ArrayCoefficients<float>;
static std::array<float, 6> toneCoeffs (int band, double sr, float knob)   // knob 0..10, 5 = flat
{
    const float g = juce::Decibels::decibelsToGain ((knob - 5.0f) * 2.4f);
    if (band == 0) return Shelf::makeLowShelf (sr, 150.0f, 0.7f, g);
    if (band == 1) return Shelf::makePeakFilter (sr, 650.0f, 0.7f, g);
    return Shelf::makeHighShelf (sr, 2200.0f, 0.7f, g);
}

struct ToneClone : juce::AudioProcessor, juce::Thread, juce::AsyncUpdater
{
    std::atomic<float> drive { 0.15f }, guitarGain { 1.0f }, bassGain { 0.8f };
    std::atomic<float> guitarPan { 0.0f }, bassPan { 0.0f };
    std::vector<float> delayLine; size_t delayPos = 0;
    std::atomic<bool> bassSolo { false }, wide { false }, bassOn { false }, learning { false }, ready { false };
    std::atomic<int> captured { 0 };
    std::vector<float> di;
    Spec refG, refB, newG, newB; double refRate = 44100, rate = 44100, diRate = 44100;
    juce::dsp::Convolution guitarEq, bassEq;
    Octaver octaver; Tight tight; float envelope = 0;
    std::atomic<float> low { 5 }, mid { 5 }, treble { 5 }, trimIn { 1 }, makeup { 0.3f };
    std::atomic<int> cab { 0 }; float refCrest = 12;
    juce::AudioBuffer<float> userIr; double userIrRate = 44100; juce::String userIrPath;
    juce::dsp::Oversampling<float> os { 1, 2, juce::dsp::Oversampling<float>::filterHalfBandPolyphaseIIR };
    juce::dsp::IIR::Filter<float> tone[3];
    juce::AudioBuffer<float> bass;

    juce::AudioBuffer<float> song;
    std::atomic<float> progress { 0 };
    juce::CriticalSection textLock; juce::String text;
    void say (const char* t) { const juce::ScopedLock sl (textLock); text = juce::String::fromUTF8 (t); }
    juce::String message() { const juce::ScopedLock sl (textLock); return text; }
    ~ToneClone() override { stopThread (60000); cancelPendingUpdate(); }

    ToneClone() : Thread ("separation"), AudioProcessor (BusesProperties()
        .withInput ("In", juce::AudioChannelSet::stereo())
        .withOutput ("Out", juce::AudioChannelSet::stereo())) {}

    void loadReference (const juce::File& file)
    {
        if (isThreadRunning()) return say ("Analyse läuft noch.");
        juce::AudioFormatManager fm; fm.registerBasicFormats();
        std::unique_ptr<juce::AudioFormatReader> r (fm.createReaderFor (file));
        if (r == nullptr) return say ("Datei kann nicht gelesen werden.");
        if (r->lengthInSamples < r->sampleRate * 10) return say ("Bitte mindestens 10 Sekunden laden.");
        const int len = (int) std::min<juce::int64> (r->lengthInSamples, juce::int64 (r->sampleRate * 60));
        juce::AudioBuffer<float> in (2, len + 8); in.clear();
        r->read (&in, 0, len, 0, true, true);
        const double ratio = r->sampleRate / 44100.0;
        song.setSize (2, int (len / ratio));
        for (int c = 0; c < 2; ++c)
        {
            juce::LagrangeInterpolator resampler;
            resampler.process (ratio, in.getReadPointer (c), song.getWritePointer (c), song.getNumSamples());
        }
        progress = 0; say ("Trenne Instrumente");
        startThread();
    }

    void run() override
    {
        try
        {
            auto stems = separate (song, *this, progress);
            const int len = (int) stems.guitar.size();
            auto level = [len] (const std::vector<float>& v)
            { double e = 0; for (float x : v) e += x * x; return (float) std::sqrt (e / len); };
            const float rms = level (stems.guitar);
            if (rms < 0.003f) return say ("Keine Gitarre im Ausschnitt gefunden.");
            float peak = 0; for (float x : stems.guitar) peak = juce::jmax (peak, std::abs (x));
            const bool hasBass = level (stems.bass) >= 0.003f;
            {
                const juce::ScopedLock sl (textLock);
                newG = spectrum (stems.guitar.data(), len);
                newB = spectrum ((hasBass ? stems.bass : stems.guitar).data(), len);
            }
            juce::ignoreUnused (peak); refCrest = blockCrestDb (stems.guitar);
            say (hasBass ? "Gitarre und Bass getrennt." : "Kein Bass gefunden, nutze Gitarre für den Basston.");
            triggerAsyncUpdate();
        }
        catch (const std::exception& e) { say (e.what()); }
    }

    void handleAsyncUpdate() override
    {
        { const juce::ScopedLock sl (textLock); refG = newG; refB = newB; refRate = 44100.0; }
        match(); build();
    }

    void startLearning()
    {
        const juce::ScopedLock sl (getCallbackLock());
        diRate = rate; di.assign ((size_t) (rate * 15), 0.0f); captured = 0; learning = true;
    }

    // minimum phase filter (no added latency) turning "src" into "target"
    juce::AudioBuffer<float> design (const Spec& src, bool isBass)
    {
        const Spec& ref = isBass ? refB : refG;
        Spec target (N / 2 + 1), gain (N / 2 + 1);
        for (int b = 0; b <= N / 2; ++b)
        {
            const double hz = b * rate / N, pos = juce::jmin (hz * N / refRate, double (N / 2 - 1));
            const int i = (int) pos; const float fr = float (pos - i);
            const float weight = isBass ? float (1.0 / (1.0 + std::pow (hz / 2500.0, 4.0) + std::pow (40.0 / (hz + 1.0), 4.0)))
                                        : float (1.0 / (1.0 + std::pow (90.0 / (hz + 1.0), 4.0)));
            target[b] = (ref[i] * (1 - fr) + ref[i + 1] * fr) * weight;
        }
        double in = 0, out = 0;
        for (int b = 0; b <= N / 2; ++b)
        {
            const int lo = int (b * 0.85f), hi = juce::jmin (N / 2, int (b * 1.18f) + 1);
            double t = 0, s = 0;
            for (int j = lo; j <= hi; ++j) { t += target[j]; s += src[j]; }
            gain[b] = (float) std::sqrt (t / s);
        }
        for (int b = 0; b <= N / 2; ++b) { in += src[b]; out += src[b] * gain[b] * gain[b]; }
        float norm = (float) std::sqrt (in / (out + 1.0e-12));
        double limited = 0;   // level check again with the boost limit applied
        for (int b = 0; b <= N / 2; ++b)
        {
            const float h = juce::jlimit (0.06f, 4.0f, gain[b] * norm);
            limited += src[b] * h * h;
        }
        const float trim = juce::jmin (1.0f, (float) std::sqrt (in / (limited + 1.0e-12)));

        Spec h (N / 2 + 1);
        for (int b = 0; b <= N / 2; ++b) h[b] = juce::jlimit (0.06f, 4.0f, gain[b] * norm) * trim;
        return minPhase (h);
    }

    juce::AudioBuffer<float> cabIr (int type, double& sr)
    {
        if (type == 3 && userIr.getNumSamples() > 0) { sr = userIrRate; return userIr; }
        sr = rate; return builtInCab (juce::jlimit (0, 2, type), rate);
    }
    void loadCab()
    {
        double sr; auto ir = cabIr (cab, sr);
        using C = juce::dsp::Convolution;
        guitarEq.loadImpulseResponse (std::move (ir), sr, C::Stereo::no, C::Trim::no, C::Normalise::no);
    }
    bool loadUserIr (const juce::File& file)
    {
        juce::AudioFormatManager fm; fm.registerBasicFormats();
        std::unique_ptr<juce::AudioFormatReader> r (fm.createReaderFor (file));
        if (r == nullptr) return false;
        const int len = (int) std::min<juce::int64> (r->lengthInSamples, 8192);
        userIr.setSize (1, len); r->read (&userIr, 0, len, 0, true, false);
        userIrRate = r->sampleRate; userIrPath = file.getFullPathName();
        // level the IR to about 0 dB
        std::vector<float> t (2 * 8192);
        std::copy_n (userIr.getReadPointer (0), len, t.begin());
        juce::dsp::FFT fft (13); fft.performFrequencyOnlyForwardTransform (t.data());
        const int lo = int (200 * 8192 / userIrRate), hi = int (3000 * 8192 / userIrRate);
        float sum = 0; for (int b = lo; b < hi; ++b) sum += t[b];
        if (sum > 0) userIr.applyGain ((hi - lo) / sum);
        return true;
    }

    // set gain, EQ and cab so that the learned DI comes close to the song's guitar
    void match()
    {
        const int len = captured;
        if (refG.empty() || len < N * 4) return;
        double e = 0; int cnt = 0;
        for (int i = 0; i < len; ++i) if (std::abs (di[i]) > 0.005f) { e += di[i] * di[i]; ++cnt; }
        if (cnt < N) return say ("DI zu leise, bitte Eingangspegel prüfen.");
        trimIn = juce::jlimit (0.2f, 40.0f, 0.125f / (float) std::sqrt (e / cnt));
        int start = 0; while (start < len - N && std::abs (di[start]) < 0.02f) ++start;
        const int part = juce::jmin (len - start, (int) (diRate * 3));

        const Spec target = bands (refG, refRate);
        Spec basis[3], cabs[4]; juce::AudioBuffer<float> irs[4];
        const int numCabs = userIr.getNumSamples() > 0 ? 4 : 3;
        for (int c = 0; c < numCabs; ++c)
        {
            double sr; irs[c] = cabIr (c, sr);
            std::vector<float> pad (N, 0.0f);
            std::copy_n (irs[c].getReadPointer (0), juce::jmin (N, irs[c].getNumSamples()), pad.begin());
            juce::dsp::FFT fft (order); std::vector<float> t (2 * N);
            std::copy (pad.begin(), pad.end(), t.begin()); fft.performFrequencyOnlyForwardTransform (t.data());
            Spec pw (N / 2 + 1); for (int b = 0; b <= N / 2; ++b) pw[b] = t[b] * t[b];
            cabs[c] = bands (pw, sr);
        }
        for (int k = 0; k < 3; ++k)
        {
            juce::dsp::IIR::Coefficients<float> co (toneCoeffs (k, diRate, 10.0f));
            basis[k].resize (24);
            for (int i = 0; i < 24; ++i)
                basis[k][i] = (float) juce::Decibels::gainToDecibels (co.getMagnitudeForFrequency (90.0 * std::pow (7000.0 / 90.0, i / 23.0), diRate)) / 5.0f;
        }

        float best = 1.0e9f;
        std::vector<float> out ((size_t) len);
        for (float g = 0.04f; g < 1.0f; g += 0.08f)
        {
            Tight hp;
            for (int i = 0; i < len; ++i) out[i] = preamp (hp.process (di[i], diRate) * trimIn, g);
            const Spec pre = bands (spectrum (out.data(), len), diRate);
            for (int c = 0; c < numCabs; ++c)
            {
                float knob[3] = { 5, 5, 5 };
                Spec err (24); float offset = 0;
                for (int i = 0; i < 24; ++i) { err[i] = target[i] - pre[i] - cabs[c][i]; offset += err[i] / 24; }
                for (int it = 0; it < 30; ++it)   // least squares by coordinate descent
                    for (int k = 0; k < 3; ++k)
                    {
                        float num = 0, den = 0.5f;
                        for (int i = 0; i < 24; ++i)
                        {
                            float rest = err[i] - offset;
                            for (int j = 0; j < 3; ++j) if (j != k) rest -= (knob[j] - 5) * basis[j][i];
                            num += rest * basis[k][i]; den += basis[k][i] * basis[k][i];
                        }
                        knob[k] = juce::jlimit (0.0f, 10.0f, 5 + num / den);
                        offset = 0;
                        for (int i = 0; i < 24; ++i)
                            offset += (err[i] - (knob[0] - 5) * basis[0][i] - (knob[1] - 5) * basis[1][i] - (knob[2] - 5) * basis[2][i]) / 24;
                    }
                float miss = 0;
                for (int i = 0; i < 24; ++i)
                {
                    const float d = err[i] - offset - (knob[0] - 5) * basis[0][i] - (knob[1] - 5) * basis[1][i] - (knob[2] - 5) * basis[2][i];
                    miss += d * d / 24;
                }
                std::vector<float> y ((size_t) part, 0.0f);
                const int taps = juce::jmin (384, irs[c].getNumSamples());
                const float* h = irs[c].getReadPointer (0);
                for (int i = 0; i < part; ++i)
                    for (int t = 0; t < taps && t <= i; ++t) y[i] += h[t] * out[start + i - t];
                // tone error (dB) + distortion error: block crest of the song's guitar vs. ours
                const float score = std::sqrt (miss) + 0.5f * juce::jmin (std::abs (blockCrestDb (y) - refCrest), 12.0f);
                if (score < best)
                {
                    best = score; drive = g; cab = c; low = knob[0]; mid = knob[1]; treble = knob[2];
                    double q = 0; for (float v : y) q += v * v;
                    makeup = juce::jlimit (0.05f, 4.0f, 0.16f / (float) std::sqrt (q / part + 1.0e-9));
                }
            }
        }
        ready = true; say ("Ton geklont. Regler sind frei einstellbar.");
    }

    void build()
    {
        loadCab();
        const int len = captured;
        if (refB.empty() || len < N * 4) return;
        std::vector<float> o ((size_t) len);
        Octaver oct; oct.prepare (diRate);
        for (int i = 0; i < len; ++i) o[i] = saturate (oct.process (di[i]), 0.05f);
        using C = juce::dsp::Convolution;
        bassEq.loadImpulseResponse (design (spectrum (o.data(), len), true), rate, C::Stereo::no, C::Trim::no, C::Normalise::no);
        ready = true;
    }

    void prepareToPlay (double sr, int block) override
    {
        rate = sr;
        const juce::dsp::ProcessSpec spec { sr, (juce::uint32) block, 1 };
        guitarEq.prepare (spec); bassEq.prepare (spec); octaver.prepare (sr);
        bass.setSize (1, block);
        os.initProcessing ((size_t) block); os.reset();
        for (int k = 0; k < 3; ++k)
        {
            tone[k].coefficients = new juce::dsp::IIR::Coefficients<float> (toneCoeffs (k, sr, 5.0f));
            tone[k].reset();
        }
        delayLine.assign ((size_t) (sr * 0.018), 0.0f); delayPos = 0;   // 18 ms for the doubled side
        build();
    }
    void releaseResources() override {}
    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        const auto out = l.getMainOutputChannelSet();
        return out == l.getMainInputChannelSet()
            && (out == juce::AudioChannelSet::mono() || out == juce::AudioChannelSet::stereo());
    }

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals nd;
        const int n = juce::jmin (buffer.getNumSamples(), bass.getNumSamples());
        auto* x = buffer.getWritePointer (0);   // guitar DI = left / mono input
        auto* y = bass.getWritePointer (0);
        for (int i = 0; i < n; ++i)
        {
            if (learning && captured < (int) di.size()) di[(size_t) captured++] = x[i];
            y[i] = saturate (octaver.process (x[i]), 0.05f);
            x[i] = tight.process (x[i], rate) * trimIn;
        }
        juce::dsp::AudioBlock<float> gb (&x, 1, (size_t) n), bb (&y, 1, (size_t) n);
        auto up = os.processSamplesUp (gb);
        const float gain = drive;
        for (size_t i = 0; i < up.getNumSamples(); ++i)
            up.setSample (0, (int) i, preamp (up.getSample (0, (int) i), gain));
        os.processSamplesDown (gb);
        const float knobs[] = { low, mid, treble };
        for (int k = 0; k < 3; ++k)
        {
            *tone[k].coefficients = toneCoeffs (k, rate, knobs[k]);
            for (int i = 0; i < n; ++i) x[i] = tone[k].processSample (x[i]);
        }
        guitarEq.process (juce::dsp::ProcessContextReplacing<float> (gb));
        buffer.applyGain (0, 0, n, makeup);
        if (ready) bassEq.process (juce::dsp::ProcessContextReplacing<float> (bb));
        const bool stereo = buffer.getNumChannels() > 1;
        const float gv = (bassOn && bassSolo) ? 0.0f : guitarGain.load(), bv = bassOn ? bassGain.load() : 0.0f;
        const float gp = guitarPan, bp = bassPan;
        auto* right = stereo ? buffer.getWritePointer (1) : nullptr;
        for (int i = 0; i < n; ++i)
        {
            const float g = x[i] * gv, b = y[i] * bv;
            const float late = delayLine[delayPos];
            delayLine[delayPos] = g;
            delayPos = (delayPos + 1) % delayLine.size();
            if (! stereo) { x[i] = limit (0.5f * (g + b), 0.0f).first; continue; }
            const float gl = wide ? g    : g * (1.0f - juce::jmax (0.0f, gp));
            const float gr = wide ? late : g * (1.0f + juce::jmin (0.0f, gp));
            const auto lr = limit (0.5f * (gl + b * (1.0f - juce::jmax (0.0f, bp))),
                                   0.5f * (gr + b * (1.0f + juce::jmin (0.0f, bp))));
            x[i] = lr.first; right[i] = lr.second;
        }
    }

    // peak limiter: the output never goes above -1 dBFS
    std::pair<float, float> limit (float l, float r)
    {
        const float release = std::exp (float (-1.0 / (0.15 * rate)));
        envelope = juce::jmax (std::abs (l), std::abs (r), envelope * release);
        const float k = envelope > 0.89f ? 0.89f / envelope : 1.0f;
        return { l * k, r * k };
    }

    void getStateInformation (juce::MemoryBlock& dest) override
    {
        juce::MemoryOutputStream s (dest, false);
        s.writeFloat (drive); s.writeFloat (guitarGain); s.writeFloat (bassGain); s.writeBool (bassOn);
        s.writeDouble (refRate); s.writeDouble (diRate);
        const int r = (int) refG.size(), d = captured;
        s.writeInt (r); s.write (refG.data(), r * sizeof (float)); s.write (refB.data(), r * sizeof (float));
        s.writeInt (d); s.write (di.data(), d * sizeof (float));
        s.writeFloat (guitarPan); s.writeFloat (bassPan); s.writeBool (wide); s.writeBool (bassSolo);
        s.writeFloat (low); s.writeFloat (mid); s.writeFloat (treble); s.writeFloat (trimIn); s.writeFloat (makeup);
        s.writeInt (cab); s.writeFloat (refCrest); s.writeString (userIrPath);
    }
    void setStateInformation (const void* data, int size) override
    {
        juce::MemoryInputStream s (data, (size_t) size, false);
        drive = s.readFloat(); guitarGain = s.readFloat(); bassGain = s.readFloat(); bassOn = s.readBool();
        refRate = s.readDouble(); diRate = s.readDouble();
        const int r = s.readInt(); if (r != 0 && r != N / 2 + 1) return;
        refG.resize (r); s.read (refG.data(), r * (int) sizeof (float));
        refB.resize (r); s.read (refB.data(), r * (int) sizeof (float));
        const int d = s.readInt(); if (d < 0 || d > size / 4) return;
        const juce::ScopedLock sl (getCallbackLock());
        di.resize (d); s.read (di.data(), d * (int) sizeof (float)); captured = d;
        if (! s.isExhausted()) { guitarPan = s.readFloat(); bassPan = s.readFloat(); wide = s.readBool(); bassSolo = s.readBool(); }
        if (! s.isExhausted())
        {
            low = s.readFloat(); mid = s.readFloat(); treble = s.readFloat(); trimIn = s.readFloat(); makeup = s.readFloat();
            cab = s.readInt(); refCrest = s.readFloat();
            const auto path = s.readString(); if (path.isNotEmpty()) loadUserIr (juce::File (path));
        }
        build();
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "ToneClone"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.1; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
};

struct Editor : juce::AudioProcessorEditor, juce::Timer
{
    ToneClone& p;
    juce::TextButton load { "1. Song laden (.wav/.mp3)" }, learn { "2. DI lernen: Start" };
    juce::ToggleButton solo { "Bass Solo" }, bass { "Bass Mode" }, wide { "Gitarre doppeln (ganz links + ganz rechts)" };
    juce::Slider s[8]; juce::Label l[8], status;
    juce::ComboBox cabBox; juce::TextButton irButton { "Eigene IR laden" };
    std::unique_ptr<juce::FileChooser> chooser;

    explicit Editor (ToneClone& t) : AudioProcessorEditor (t), p (t)
    {
        std::atomic<float>* values[] = { &p.drive, &p.guitarGain, &p.bassGain, &p.guitarPan, &p.bassPan, &p.low, &p.mid, &p.treble };
        const char* names[] = { "Gain", "Gitarre", "Bass-Pegel", "Pan Git.", "Pan Bass", "Bass", "Middle", "Treble" };
        for (int i = 0; i < 8; ++i)
        {
            auto* v = values[i];
            s[i].setRange (i == 3 || i == 4 ? -1.0 : 0.0, i > 4 ? 10.0 : (i == 1 || i == 2 ? 2.0 : 1.0), 0.01);
            if (i > 2) s[i].setDoubleClickReturnValue (true, i > 4 ? 5.0 : 0.0);
            s[i].setValue (v->load(), juce::dontSendNotification);
            s[i].onValueChange = [this, i, v] { *v = (float) s[i].getValue(); };
            l[i].setText (names[i], juce::dontSendNotification);
            addAndMakeVisible (s[i]); addAndMakeVisible (l[i]);
        }
        wide.setToggleState (p.wide, juce::dontSendNotification);
        s[3].setEnabled (! p.wide);
        wide.onClick = [this] { p.wide = wide.getToggleState(); s[3].setEnabled (! p.wide); };
        addAndMakeVisible (wide);
        solo.setToggleState (p.bassSolo, juce::dontSendNotification);
        solo.onClick = [this] { p.bassSolo = solo.getToggleState(); };
        addAndMakeVisible (solo);
        cabBox.addItemList ({ "Cab: 4x12 Modern", "Cab: 4x12 Vintage", "Cab: 2x12 Offen", "Cab: Eigene IR" }, 1);
        cabBox.setSelectedId (p.cab + 1, juce::dontSendNotification);
        cabBox.onChange = [this] { p.cab = cabBox.getSelectedId() - 1; p.loadCab(); };
        irButton.onClick = [this]
        {
            chooser = std::make_unique<juce::FileChooser> ("Cab IR", juce::File(), "*.wav");
            chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                [this] (const juce::FileChooser& c)
                {
                    if (c.getResult() != juce::File() && p.loadUserIr (c.getResult())) { p.cab = 3; p.loadCab(); }
                });
        };
        addAndMakeVisible (cabBox); addAndMakeVisible (irButton);
        bass.setToggleState (p.bassOn, juce::dontSendNotification);
        solo.setEnabled (p.bassOn);
        bass.onClick = [this]
        {
            p.bassOn = bass.getToggleState();
            solo.setEnabled (p.bassOn);
            if (! p.bassOn) { p.bassSolo = false; solo.setToggleState (false, juce::dontSendNotification); }
        };
        load.onClick = [this]
        {
            chooser = std::make_unique<juce::FileChooser> ("Song", juce::File(), "*.wav;*.mp3");
            chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                [this] (const juce::FileChooser& c)
                {
                    if (c.getResult() == juce::File()) return;
                    p.loadReference (c.getResult());
                });
        };
        learn.onClick = [this]
        {
            if (! p.learning) { p.startLearning(); learn.setButtonText ("2. DI lernen: Stopp"); return; }
            p.learning = false; learn.setButtonText ("2. DI lernen: Start"); p.match(); p.build();
            if (! p.ready) p.say ("Erst Song laden und etwas spielen.");
        };
        for (auto* c : std::initializer_list<juce::Component*> { &load, &learn, &bass, &status }) addAndMakeVisible (c);
        if (p.learning) learn.setButtonText ("2. DI lernen: Stopp");
        setSize (640, 570);
        startTimerHz (5);
    }
    void timerCallback() override
    {
        auto t = p.message();
        if (p.isThreadRunning()) t << " " << int (p.progress * 100) << " %";
        else
        {
            const float v[] = { p.drive, p.low, p.mid, p.treble };
            const int at[] = { 0, 5, 6, 7 };
            for (int i = 0; i < 4; ++i) if (! s[at[i]].isMouseButtonDown()) s[at[i]].setValue (v[i], juce::dontSendNotification);
            cabBox.setSelectedId (p.cab + 1, juce::dontSendNotification);
        }
        status.setText (t, juce::dontSendNotification);
    }
    void paint (juce::Graphics& g) override { g.fillAll (juce::Colour (0xff202328)); }
    void resized() override
    {
        auto a = getLocalBounds().reduced (18);
        auto row = [&a] { return a.removeFromTop (38).reduced (0, 3); };
        load.setBounds (row()); learn.setBounds (row()); { auto r = row(); bass.setBounds (r.removeFromLeft (r.getWidth() / 2)); solo.setBounds (r); }
        wide.setBounds (row());
        { auto r = row(); cabBox.setBounds (r.removeFromLeft (r.getWidth() / 2)); irButton.setBounds (r); }
        for (int i : { 0, 5, 6, 7, 1, 2, 3, 4 }) { auto r = row(); l[i].setBounds (r.removeFromLeft (100)); s[i].setBounds (r); }
        status.setBounds (row());
    }
};

juce::AudioProcessorEditor* ToneClone::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new ToneClone(); }
