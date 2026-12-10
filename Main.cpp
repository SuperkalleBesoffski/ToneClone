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
            drive = juce::jlimit (0.0f, 0.6f, (17.0f - juce::Decibels::gainToDecibels (peak / rms)) / 14.0f);
            say (hasBass ? "Gitarre und Bass getrennt." : "Kein Bass gefunden, nutze Gitarre für den Basston.");
            triggerAsyncUpdate();
        }
        catch (const std::exception& e) { say (e.what()); }
    }

    void handleAsyncUpdate() override
    {
        { const juce::ScopedLock sl (textLock); refG = newG; refB = newB; refRate = 44100.0; }
        build();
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

        juce::dsp::FFT fft (order);
        std::vector<juce::dsp::Complex<float>> a (N), c (N);
        for (int k = 0; k < N; ++k)
            a[k] = std::log (juce::jlimit (0.06f, 4.0f, gain[k <= N / 2 ? k : N - k] * norm) * trim);
        fft.perform (a.data(), c.data(), true);
        for (int n = 1; n < N; ++n) c[n] *= n < N / 2 ? 2.0f : (n == N / 2 ? 1.0f : 0.0f);
        fft.perform (c.data(), a.data(), false);
        for (auto& v : a) v = std::exp (v);
        fft.perform (a.data(), c.data(), true);
        juce::AudioBuffer<float> ir (1, N);
        for (int n = 0; n < N; ++n) ir.setSample (0, n, c[n].real());
        return ir;
    }

    void build()
    {
        int len = captured;
        if (refG.empty() || len < N * 4) return;
        // bring the learned DI to the current project sample rate
        std::vector<float> src (di.begin(), di.begin() + len);
        if (diRate != rate)
        {
            std::vector<float> in (src);
            in.resize ((size_t) len + 8, 0.0f);
            src.assign ((size_t) (len * rate / diRate), 0.0f);
            juce::LagrangeInterpolator resampler;
            resampler.process (diRate / rate, in.data(), src.data(), (int) src.size());
            len = (int) src.size();
        }
        std::vector<float> g ((size_t) len), o ((size_t) len);
        Octaver oct; oct.prepare (rate); Tight hp;
        for (int i = 0; i < len; ++i)
        {
            g[i] = saturate (hp.process (src[(size_t) i], rate), drive);
            o[i] = saturate (oct.process (src[(size_t) i]), drive * 0.15f);
        }
        using C = juce::dsp::Convolution;
        guitarEq.loadImpulseResponse (design (spectrum (g.data(), len), false), rate, C::Stereo::no, C::Trim::no, C::Normalise::no);
        bassEq.loadImpulseResponse (design (spectrum (o.data(), len), true), rate, C::Stereo::no, C::Trim::no, C::Normalise::no);
        ready = true;
    }

    void prepareToPlay (double sr, int block) override
    {
        rate = sr;
        const juce::dsp::ProcessSpec spec { sr, (juce::uint32) block, 1 };
        guitarEq.prepare (spec); bassEq.prepare (spec); octaver.prepare (sr);
        bass.setSize (1, block);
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
            y[i] = saturate (octaver.process (x[i]), drive * 0.15f);
            x[i] = saturate (tight.process (x[i], rate), drive);
        }
        if (ready)
        {
            juce::dsp::AudioBlock<float> gb (&x, 1, (size_t) n), bb (&y, 1, (size_t) n);
            guitarEq.process (juce::dsp::ProcessContextReplacing<float> (gb));
            bassEq.process (juce::dsp::ProcessContextReplacing<float> (bb));
        }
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
    juce::Slider s[5]; juce::Label l[5], status;
    std::unique_ptr<juce::FileChooser> chooser;

    explicit Editor (ToneClone& t) : AudioProcessorEditor (t), p (t)
    {
        std::atomic<float>* values[] = { &p.drive, &p.guitarGain, &p.bassGain, &p.guitarPan, &p.bassPan };
        const char* names[] = { "Drive", "Gitarre", "Bass", "Pan Git.", "Pan Bass" };
        for (int i = 0; i < 5; ++i)
        {
            auto* v = values[i];
            s[i].setRange (i > 2 ? -1.0 : 0.0, i == 1 || i == 2 ? 2.0 : 1.0, 0.01);
            if (i > 2) s[i].setDoubleClickReturnValue (true, 0.0);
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
        s[0].onDragEnd = [this] { p.build(); };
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
            p.learning = false; learn.setButtonText ("2. DI lernen: Start"); p.build();
            p.say (p.ready ? "Ton angepasst." : "Erst Song laden und etwas spielen.");
        };
        for (auto* c : std::initializer_list<juce::Component*> { &load, &learn, &bass, &status }) addAndMakeVisible (c);
        if (p.learning) learn.setButtonText ("2. DI lernen: Stopp");
        setSize (640, 480);
        startTimerHz (5);
    }
    void timerCallback() override
    {
        auto t = p.message();
        if (p.isThreadRunning()) t << " " << int (p.progress * 100) << " %";
        else if (! s[0].isMouseButtonDown()) s[0].setValue (p.drive.load(), juce::dontSendNotification);
        status.setText (t, juce::dontSendNotification);
    }
    void paint (juce::Graphics& g) override { g.fillAll (juce::Colour (0xff202328)); }
    void resized() override
    {
        auto a = getLocalBounds().reduced (18);
        auto row = [&a] { return a.removeFromTop (44).reduced (0, 4); };
        load.setBounds (row()); learn.setBounds (row()); { auto r = row(); bass.setBounds (r.removeFromLeft (r.getWidth() / 2)); solo.setBounds (r); }
        wide.setBounds (row());
        for (int i = 0; i < 5; ++i) { auto r = row(); l[i].setBounds (r.removeFromLeft (100)); s[i].setBounds (r); }
        status.setBounds (row());
    }
};

juce::AudioProcessorEditor* ToneClone::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new ToneClone(); }
