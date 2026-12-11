#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include "Separator.h"

constexpr int order = 11, N = 1 << order;
constexpr int numBands24 = 24;    // analysis bands, used by BandSet, eqBandShape and bandGain()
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

struct Tight   // in front of the distortion: adjustable low cut and mid boost
{
    float lp = 0, w = 750.0f;
    juce::dsp::IIR::Filter<float> boost;
    void set (float tightKnob, float boostKnob, double sr)   // knobs 0..10; 3.3 is about 120 Hz
    {
        w = float (juce::MathConstants<double>::twoPi * 60.0 * std::pow (2.0, tightKnob / 3.3));
        const auto c = juce::dsp::IIR::ArrayCoefficients<float>::makePeakFilter (sr, 800.0f, 0.7f,
                           juce::Decibels::decibelsToGain (boostKnob * 1.2f));
        if (boost.coefficients->coefficients.size() != 5) boost.coefficients = new juce::dsp::IIR::Coefficients<float> (c);
        else *boost.coefficients = c;
    }
    float process (float x, double sr)
    {
        lp += (1.0f - std::exp (float (-w / sr))) * (x - lp);
        return boost.processSample (x - lp);
    }
};

struct Octaver   // compressor -> pitch detection -> pitch synchronous octave down
{
    std::vector<float> buf, low, frame, diff;
    size_t w = 0, lw = 0; int dec = 4, count = 0, hop = 480, tick = 0;
    float phase = 0, window = 1000, wanted = 1000, env = 0, lp1 = 0, lp2 = 0, k = 0, att = 0, rel = 0;
    double fs = 48000;
    void prepare (double sr)
    {
        fs = sr; dec = std::max (1, int (sr / 12000.0 + 0.5)); hop = int (sr * 0.01);
        buf.assign (size_t (sr * 0.1), 0.0f); low.assign (512, 0.0f); frame.assign (512, 0.0f); diff.assign (256, 0.0f);
        w = lw = 0; count = tick = 0; phase = env = lp1 = lp2 = 0; window = wanted = float (sr * 0.04);
        k = 1.0f - std::exp (float (-6.2831853 * 700.0 / sr));
        att = 1.0f - std::exp (float (-1.0 / (0.002 * sr))); rel = std::exp (float (-1.0 / (0.12 * sr)));
    }
    void detect()   // YIN on the decimated signal, 65 to 700 Hz
    {
        for (size_t i = 0; i < 512; ++i) frame[i] = low[(lw + i) & 511];
        const double rate = fs / dec;
        const int lo = int (rate / 700.0), hi = std::min (250, int (rate / 65.0)), len = 256;
        double sum = 0; int found = 0;
        for (int lag = 1; lag <= hi; ++lag)
        {
            float d = 0;
            for (int i = 512 - len; i < 512; ++i) { const float e = frame[(size_t) i] - frame[(size_t) (i - lag)]; d += e * e; }
            sum += d;
            diff[(size_t) lag] = sum > 0 ? float (d * lag / sum) : 1.0f;
            if (lag > lo + 1 && diff[(size_t) lag - 1] < 0.15f && diff[(size_t) lag] > diff[(size_t) lag - 1]) { found = lag - 1; break; }
        }
        if (found == 0) return;   // unclear (chord, noise): keep the last note
        const float a = diff[(size_t) found - 1], b = diff[(size_t) found], c = diff[(size_t) found + 1];
        const float bend = a - 2 * b + c;
        const float period = (float (found) + (bend > 1.0e-9f ? 0.5f * (a - c) / bend : 0.0f)) * float (dec);
        // both taps are half a window apart, so a window of 2 * n periods keeps them in phase
        const float n = std::max (1.0f, std::floor (float (fs * 0.036) / (2.0f * period) + 0.5f));
        wanted = 2.0f * n * period;
    }
    float process (float x)
    {
        // even out the picking before shifting; very quiet input (noise) is not lifted
        const float a = std::abs (x);
        env = a > env ? env + att * (a - env) : a + rel * (env - a);
        float g = std::pow (0.1f / std::max (env, 0.01f), 0.65f);
        if (env < 0.006f) g *= env / 0.006f;
        lp1 += k * (x * g - lp1); lp2 += k * (lp1 - lp2);
        if (++count >= dec) { count = 0; low[lw & 511] = lp2; ++lw; }
        if (++tick >= hop) { tick = 0; detect(); }

        window += std::max (-0.5f, std::min (0.5f, wanted - window));
        const size_t size = buf.size();
        buf[w] = lp2;
        float out = 0;
        for (float off : { 0.0f, 0.5f })
        {
            float p = phase + off; if (p >= 1.0f) p -= 1.0f;
            float r = float (w) - p * window - 1.0f; if (r < 0) r += float (size);
            const size_t i = size_t (r); const float fr = r - float (i);
            const float s = buf[i % size] * (1 - fr) + buf[(i + 1) % size] * fr;
            const float h = std::sin (3.14159265f * p);
            out += s * h * h;
        }
        w = (w + 1) % size;
        phase += 0.5f / window; if (phase >= 1.0f) phase -= 1.0f;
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

static juce::AudioBuffer<float> builtInBassCab (int type, double sr)
{
    // low cut, low resonance, presence, high cut (Hz): modern, vintage, warm
    const double p[3][4] = { { 38, 80, 2500, 5500 }, { 45, 100, 1500, 3500 }, { 35, 70, 900, 2500 } };
    const auto& c = p[type];
    Spec mag (N / 2 + 1);
    auto bump = [] (double f, double at, double db) { const double o = std::log2 (f / at); return std::pow (10.0, db / 20.0 * std::exp (-o * o)); };
    for (int b = 0; b <= N / 2; ++b)
    {
        const double f = juce::jmax (10.0, b * sr / N);
        mag[b] = float (bump (f, c[1], 2.0) * bump (f, c[2], 3.0)
                        / std::sqrt ((1.0 + std::pow (c[0] / f, 4.0)) * (1.0 + std::pow (f / c[3], 6.0))));
    }
    return minPhase (mag);
}

// bass preamp: two tube stages, weight below 85 Hz and bite around 800 Hz for modern punch
struct BassPreamp
{
    juce::dsp::IIR::Filter<float> lowCut, lowShelf, bite;

    void prepare (double sr)
    {
        lowCut.coefficients   = new juce::dsp::IIR::Coefficients<float> (Shelf::makeHighPass (sr, 32.0f, 0.7f));
        lowShelf.coefficients = new juce::dsp::IIR::Coefficients<float> (Shelf::makeLowShelf (sr, 85.0f, 0.7f, 1.5f));
        bite.coefficients     = new juce::dsp::IIR::Coefficients<float> (Shelf::makePeakFilter (sr, 800.0f, 1.2f, 1.4f));
        reset();
    }

    void reset() { lowCut.reset(); lowShelf.reset(); bite.reset(); }

    float process (float x, float drive)
    {
        float v = lowCut.processSample (x);
        v = lowShelf.processSample (v);
        v *= 1.0f + drive * 1.5f;
        v = std::tanh (v);
        v = bite.processSample (v);
        v = std::tanh (v * (1.0f + drive * 1.5f));
        return v * 0.9f;
    }
};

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

// log spaced analysis bands for the bass: 40 Hz .. 8 kHz, so the low end gets its own bands
struct BandSet
{
    std::vector<float> hz;
    void buildGrid() { hz.resize (numBands24); for (int i = 0; i < numBands24; ++i) hz[i] = (float) (40.0 * std::pow (8000.0 / 40.0, i / 23.0)); }
    std::vector<float> of (const Spec& p, double sr) const
    {
        std::vector<float> out ((size_t) numBands24);
        for (int i = 0; i < numBands24; ++i)
        {
            const int lo = juce::roundToInt (hz[i] / 1.12 * N / sr), hi = juce::jmin (N / 2, juce::roundToInt (hz[i] * 1.12 * N / sr));
            double e = 0; for (int b = lo; b <= hi; ++b) e += p[b];
            out[i] = (float) (10.0 * std::log10 (e / (hi - lo + 1) + 1.0e-12));
        }
        return out;
    }
};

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

// ---------------------------------------------------------------- matching EQ
constexpr int numEq = 5;          // low shelf, 3 bells, high shelf
constexpr int numEqTone = 3;      // amp style tone stack, active only while eqOn
constexpr int numBassEq = 6;      // bass EQ: low shelf, 4 bells, high shelf
constexpr int numBassLow = 3;     // low band split for the compressor
constexpr double bassCross[2] = { 90.0, 220.0 };
constexpr double bassEqFreq[numBassEq] = { 60.0, 120.0, 320.0, 800.0, 2200.0, 4500.0 };
constexpr float  bassEqQ[numBassEq]    = { 0.7f, 1.0f,  1.0f,  1.0f,  1.1f,  0.7f  };
constexpr float  bassEqT[0 + numBassEq] = { 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 2.0f };
// one band of the bass EQ: either manual or following the clone
struct BEq { float freq = 100, q = 1.0f, gain = 0; bool autoGain = false; };

// split of the low end for the compressor: one lowpass per corner, the bands are their differences
static std::array<float, 6> bandCoeffs (double sr, float hz)
{
    return Shelf::makeLowPass (sr, juce::jlimit (40.0f, 800.0f, hz), 0.6f);
}

// what a bass band does to a frequency grid: linear in dB, so the gains add up
static void shapeOnGrid (const std::vector<float>& hz, bool shelf, float freq, float q, float gain, std::vector<float>& db)
{
    std::vector<float> dbp (hz.size());
    const double rate = 1.0e6;   // the same curve, evaluated on the analysis grid
    auto co = shelf ? Shelf::makeLowShelf (rate, juce::jlimit (20.0f, 400.0f, freq), 0.7f, 2.0f)
                    : Shelf::makePeakFilter (rate, juce::jlimit (30.0f, 12000.0f, freq), juce::jlimit (0.3f, 4.0f, q), 2.0f);
    juce::dsp::IIR::Coefficients<float> c (co);
    for (size_t i = 0; i < hz.size(); ++i)
        dbp[i] = (float) juce::Decibels::gainToDecibels (c.getMagnitudeForFrequency (hz[i], rate));
    const float sc = std::abs (gain) > 1.0e-6f ? gain / 6.02f : 0.0f;
    for (size_t i = 0; i < hz.size(); ++i) db[i] = dbp[i] * sc;
}

// frequency grid shared by eq and bandGain: 90 Hz .. 7 kHz
static double bandHz (int i) { return 90.0 * std::pow (7000.0 / 90.0, i / 23.0); }

struct EqBand { float type = 1; float freq = 500; float q = 0.9f; float gain = 0; bool autoGain = false; float clone = 0; };  // type 0 = shelf, 1 = bell

// what one band does to the analysis grid, in dB, at full gain
static void eqBandShape (const EqBand& b, double sr, std::vector<float>& out)
{
    out.assign (numBands24, 1.0f);
    const auto six = b.type < 0.5f
        ? Shelf::makeLowShelf  (sr, juce::jlimit (30.0f, 400.0f, b.freq), 0.7f, 2.0f)
        : Shelf::makePeakFilter (sr, juce::jlimit (40.0f, 12000.0f, b.freq), juce::jlimit (0.3f, 4.0f, b.q), 2.0f);
    juce::dsp::IIR::Coefficients<float> co (six);
    for (int i = 0; i < numBands24; ++i)
        out[i] = (float) juce::Decibels::gainToDecibels (co.getMagnitudeForFrequency (bandHz (i), sr));
}

static std::array<float, 6> eqCoeffs (const EqBand& b, double sr)
{
    if (b.type < 0.5f) return Shelf::makeLowShelf (sr, juce::jlimit (30.0f, 400.0f, b.freq), 0.7f,
                                                   juce::Decibels::decibelsToGain (b.gain));
    if (b.type > 1.5f) return Shelf::makeHighShelf (sr, juce::jlimit (1000.0f, 9000.0f, b.freq), 0.7f,
                                                    juce::Decibels::decibelsToGain (b.gain));
    return Shelf::makePeakFilter (sr, juce::jlimit (40.0f, 12000.0f, b.freq), juce::jlimit (0.3f, 4.0f, b.q),
                                  juce::Decibels::decibelsToGain (b.gain));
}

static std::array<float, 6> bassEqCoeffs (int b, const BEq& v, double sr)
{
    const float freq = v.freq > 0 ? v.freq : (float) bassEqFreq[b];
    if (b == 0) return Shelf::makeLowShelf (sr, juce::jlimit (30.0f, 200.0f, freq), 0.7f, juce::Decibels::decibelsToGain (v.gain));
    if (b == numBassEq - 1) return Shelf::makeHighShelf (sr, juce::jlimit (2000.0f, 9000.0f, freq), 0.7f, juce::Decibels::decibelsToGain (v.gain));
    return Shelf::makePeakFilter (sr, juce::jlimit (40.0f, 12000.0f, freq), juce::jlimit (0.3f, 4.0f, v.q), juce::Decibels::decibelsToGain (v.gain));
}

// gentle voicing of the bass rig: +4 dB below 80 Hz, +3 dB around 900 Hz
static std::vector<float> bassVoicing (const std::vector<float>& hz)
{
    std::vector<float> out (hz.size());
    for (size_t i = 0; i < hz.size(); ++i)
    {
        const double f = hz[i];
        out[i] = (float) (4.0 / (1.0 + std::pow (f / 80.0, 2.0))
                        + 3.0 * std::exp (-std::pow (std::log2 (juce::jmax (20.0, f) / 900.0) * 1.2, 2.0)));
    }
    return out;
}

struct ToneClone : juce::AudioProcessor, juce::Thread, juce::AsyncUpdater
{
    std::atomic<float> drive { 0.15f }, guitarGain { 1.0f }, bassGain { 0.8f };
    std::atomic<float> guitarPan { 0.0f }, bassPan { 0.0f };
    std::vector<float> delayLine; size_t delayPos = 0;
    std::atomic<bool> bassSolo { false }, wide { false }, bassOn { false }, learning { false }, ready { false };
    std::atomic<int> captured { 0 };
    std::vector<float> di;
    Spec refG, refB, newG, newB; std::vector<float> newBb; BandSet bassBands;
    double refRate = 44100, rate = 44100, diRate = 44100;
    juce::dsp::Convolution guitarEq, bassEq;
    Octaver octaver, octBass; Tight tight; BassPreamp bassPre; float envelope = 0;
    std::atomic<float> tightKnob { 3.3f }, boostKnob { 0.0f }, gateDb { -80.0f };
    float gateEnv = 0, gateGain = 1; std::vector<float> gateBuf;
    std::atomic<float> low { 5 }, mid { 5 }, treble { 5 }, trimIn { 1 }, makeup { 0.3f };
    std::atomic<int> cab { 0 }; float refCrest = 12;
    juce::AudioBuffer<float> userIr; double userIrRate = 44100; juce::String userIrPath;
    juce::AudioBuffer<float> cloneIr; double cloneRate = 44100;   // IR computed from the song
    juce::dsp::Oversampling<float> os { 1, 2, juce::dsp::Oversampling<float>::filterHalfBandPolyphaseIIR };
    juce::dsp::IIR::Filter<float> tone[3];
    // integrated EQ: first an amp-style tone stack, then five parametric bands set while cloning
    EqBand eq[numEq]; bool eqActive = false, eqOn = false;   // only the band gains go through the message thread
    juce::dsp::IIR::Filter<float> eqF[numEq], eqHp;   // designed for a single sample rate
    // ---------------- bass rig: one chain, set from the song's bass line ----------------
    BEq beq[numBassEq]; juce::dsp::IIR::Filter<float> beqF[numBassEq], bassHp, bassTone[3];
    juce::dsp::IIR::Filter<float> compLow[numBassLow], compBand[numBassLow];
    juce::dsp::Oversampling<float> bassOs { 1, 2, juce::dsp::Oversampling<float>::filterHalfBandPolyphaseIIR };
    std::atomic<float> bassDrive { 0.35f }, bassMakeup { 0.5f };
    std::atomic<float> bTone[3] { { 5 }, { 5 }, { 5 } };
    std::atomic<float> bAttack { 12 }, bRelease { 140 }, bRatio { 3.5f };
    float envBand[numBassLow] = {}; std::atomic<float> gBand[numBassLow] { { 1 }, { 1 }, { 1 } };
    std::atomic<float> bLevel { 0 }, gReduce[numBassLow];
    float trimBass = 1, bassThr = 0.2f;
    const float bassRes[numBassLow] = { 130.0f, 330.0f, 900.0f };
    juce::dsp::Convolution bassCab; std::atomic<int> bCab { 0 };
    std::vector<float> refBFull; std::vector<float> bassMix;
    juce::dsp::IIR::Filter<float> bassResF[2];
    juce::AudioBuffer<float> bass;

    juce::AudioBuffer<float> song;
    std::atomic<float> progress { 0 };
    juce::CriticalSection textLock; juce::String text;
    void say (const juce::String& t) { const juce::ScopedLock sl (textLock); text = t; }
    void say (const char* t) { say (juce::String::fromUTF8 (t)); }   // keeps umlauts intact
    juce::String message() { const juce::ScopedLock sl (textLock); return text; }
    ~ToneClone() override { stopThread (60000); cancelPendingUpdate(); }

    ToneClone() : Thread ("separation"), AudioProcessor (BusesProperties()
        .withInput ("In", juce::AudioChannelSet::stereo())
        .withOutput ("Out", juce::AudioChannelSet::stereo())) {}

    // short report so the panel shows where the analysis stands
    juce::String analyseState()
    {
        juce::String r;
        if (refG.empty()) r << "Kein Song analysiert. ";
        else r << "Song analysiert. ";
        const int n = captured.load();
        const int secs = n / juce::jmax (1, (int) diRate);
        r << "DI: " << juce::String (secs) << " s, ";
        double e = 0; int cnt = 0;
        for (int i = 0; i < n; ++i) if (std::abs (di[i]) > 0.005f) { e += di[i] * di[i]; ++cnt; }
        r << "Pegel " << juce::String (cnt) << " Werte";
        if (cnt < N) r << " -> zu leise. Eingang aufdrehen.";
        else r << " -> reicht.";
        return r;
    }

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
        progress = 0; say ("Trenne Instrumente: laeuft...");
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
            if (rms < 0.003f) { say ("Keine Gitarre im Ausschnitt gefunden."); return; }
            float peak = 0; for (float x : stems.guitar) peak = juce::jmax (peak, std::abs (x));
            const bool hasBass = level (stems.bass) >= 0.003f;
            {
                const juce::ScopedLock sl (textLock);
                newG = spectrum (stems.guitar.data(), len);
                newB = spectrum ((hasBass ? stems.bass : stems.guitar).data(), len);
                newBb.assign (numBands24, 0.0f);
            }
            juce::ignoreUnused (peak); refCrest = blockCrestDb (stems.guitar);
            refBFull = hasBass ? stems.bass : stems.guitar;
            {   // report the band levels of the song's bass line
                const Spec bg = spectrum (stems.bass.data(), (int) stems.bass.size());
                bassBands.buildGrid();
                auto bb = bassBands.of (bg, 44100.0);
                for (int i = 0; i < numBands24; ++i) newBb[i] = bb[i];
            }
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
        if (type == 4 && cloneIr.getNumSamples() > 0) { sr = cloneRate; return cloneIr; }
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
        const int len = captured.load();
        if (refG.empty()) return say ("Erst Song laden, dann DI lernen.");
        if (len < N * 4) return say ("Song getrennt. Jetzt DI lernen (mindestens ein paar Sekunden spielen).");
        double e = 0; int cnt = 0;
        for (int i = 0; i < len; ++i) if (std::abs (di[i]) > 0.005f) { e += di[i] * di[i]; ++cnt; }
        if (cnt < N) return say ("DI zu leise: Eingangspegel pruefen, dann neu lernen.");
        trimIn.store (juce::jlimit (0.2f, 40.0f, 0.125f / (float) std::sqrt (e / cnt)));
        int start = 0; while (start < len - N && std::abs (di[start]) < 0.02f) ++start;
        {
            std::vector<float> levels;
            for (int p = 0; p + 1024 <= len; p += 1024)
            {
                double q = 0; for (int i = p; i < p + 1024; ++i) q += di[i] * di[i];
                levels.push_back ((float) juce::Decibels::gainToDecibels (std::sqrt (q / 1024.0), -100.0));
            }
            std::sort (levels.begin(), levels.end());
            gateDb = juce::jlimit (-75.0f, -48.0f, levels[levels.size() / 20] + 8.0f);
        }
        const int part = juce::jmin (len - start, (int) (diRate * 3));

        // rough estimate of the pedal in front of the amp, from the shape of the song's guitar
        {
            auto db = [this] (double lo, double hi)
            {
                const int a = int (lo * N / refRate), b = int (hi * N / refRate);
                double e = 0; for (int i = a; i <= b; ++i) e += refG[i];
                return (float) (10.0 * std::log10 (e / (b - a + 1) + 1.0e-12));
            };
            const float body = db (200, 500);
            tightKnob = juce::jlimit (1.5f, 7.0f, 3.3f - (db (70, 140) - body + 3.0f) * 0.35f);   // little low end = tight
            boostKnob = juce::jlimit (0.0f, 7.0f, 3.0f + (db (600, 1200) - 0.5f * (body + db (1800, 3500))) * 0.5f);
        }

        const Spec target = bands (refG, refRate);
        Spec basis[3], cabs[4]; juce::AudioBuffer<float> irs[5];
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
        // the winner is collected here and written to the controls once, at the end
        float pickDrive = drive.load(), pickLow = low.load(), pickMid = mid.load(), pickTreble = treble.load();
        int pickCab = cab.load(); float pickMakeup = makeup.load();
        std::vector<float> out ((size_t) len);
        for (float g = 0.04f; g < 1.0f; g += 0.08f)
        {
            Tight hp; hp.set (tightKnob, boostKnob, diRate);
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
                    best = score;
                    pickDrive = g; pickCab = c;
                    pickLow = knob[0]; pickMid = knob[1]; pickTreble = knob[2];
                    double q = 0; for (float v : y) q += v * v;
                    pickMakeup = juce::jlimit (0.05f, 4.0f, 0.16f / (float) std::sqrt (q / part + 1.0e-9));
                }
            }
        }
        {
            Tight hp; hp.set (tightKnob, boostKnob, diRate);
            juce::dsp::IIR::Filter<float> stack[3];
            const float knob[3] = { pickLow, pickMid, pickTreble };
            for (int k = 0; k < 3; ++k)
                stack[k].coefficients = new juce::dsp::IIR::Coefficients<float> (toneCoeffs (k, diRate, knob[k]));
            for (int i = 0; i < len; ++i)
            {
                float v = preamp (hp.process (di[i], diRate) * trimIn, pickDrive);
                for (auto& f : stack) v = f.processSample (v);
                out[i] = v;
            }
            const Spec src = spectrum (out.data(), len);
            Spec mag (N / 2 + 1);
            for (int b = 0; b <= N / 2; ++b)
            {
                const int lo = int (b * 0.92f), hi = juce::jmin (N / 2, int (b * 1.09f) + 1);
                double t = 0, q = 0;
                for (int j = lo; j <= hi; ++j)
                {
                    const double pos = juce::jmin (j * diRate / refRate, double (N / 2 - 1));
                    const int i = (int) pos; const double fr = pos - i;
                    t += refG[i] * (1 - fr) + refG[i + 1] * fr;
                    q += src[j];
                }
                mag[b] = (float) std::sqrt (t / q);
            }
            double sum = 0; int num = 0;
            for (int b = int (150 * N / diRate); b <= int (4000 * N / diRate); ++b) { sum += std::log (mag[b] + 1.0e-9f); ++num; }
            const float level = (float) std::exp (sum / num);
            for (int b = 0; b <= N / 2; ++b)
            {
                const double f = juce::jmax (10.0, b * diRate / N);
                mag[b] = juce::jlimit (0.03f, 8.0f, mag[b] / level)
                       * (float) (1.0 / std::sqrt ((1.0 + std::pow (70.0 / f, 6.0)) * (1.0 + std::pow (f / 9000.0, 8.0))));
            }
            auto ir = minPhase (mag);
            {
                const juce::ScopedLock sl (getCallbackLock());
                cloneIr = ir; cloneRate = diRate;
            }
            irs[4] = ir; pickCab = 4;
        }

        // fixed band layout: low shelf at 100 Hz, three bells, high shelf at 4 kHz
        {
            const double f[numEq] = { 100.0, 240.0, 750.0, 2000.0, 4000.0 };
            const float  t[numEq] = { 0.0f, 1.0f, 1.0f, 1.0f, 2.0f };
            const float  q[numEq] = { 0.7f, 1.1f, 1.0f, 1.0f, 0.7f };
            for (int b = 0; b < numEq; ++b)
            { eq[b].type = t[b]; eq[b].freq = float (f[b]); eq[b].q = q[b]; eq[b].gain = 0.0f; eq[b].autoGain = true; }
        }

        {
            Tight hp; hp.set (tightKnob, boostKnob, diRate);
            juce::dsp::IIR::Filter<float> stack[3];
            const float knob[3] = { pickLow, pickMid, pickTreble };
            for (int k = 0; k < 3; ++k)
                stack[k].coefficients = new juce::dsp::IIR::Coefficients<float> (toneCoeffs (k, diRate, knob[k]));
            for (int i = 0; i < len; ++i)
            {
                float v = preamp (hp.process (di[i], diRate) * trimIn, pickDrive);
                for (auto& f : stack) v = f.processSample (v);
                out[i] = v;
            }
            std::vector<float> y ((size_t) part, 0.0f);
            const int taps = juce::jmin (1024, irs[pickCab].getNumSamples());
            const float* h = irs[pickCab].getReadPointer (0);
            for (int i = 0; i < part; ++i)
                for (int t = 0; t < taps && t <= i; ++t) y[i] += h[t] * out[start + i - t];

            const Spec got = bands (spectrum (y.data(), part), diRate);
            Spec want (numBands24);
            float mean = 0;
            for (int i = 0; i < numBands24; ++i) { want[i] = target[i] - got[i]; mean += want[i] / numBands24; }
            for (auto& w : want) w -= mean;          // only the shape matters, not the level

            std::vector<float> perDb[numEq];         // effect of each band per dB of gain
            for (int b = 0; b < numEq; ++b)
            {
                EqBand probe = eq[b]; probe.gain = 6.0f;
                juce::dsp::IIR::Coefficients<float> co (eqCoeffs (probe, diRate));
                for (int i = 0; i < numBands24; ++i)
                    perDb[b].push_back ((float) juce::Decibels::gainToDecibels (co.getMagnitudeForFrequency (bandHz (i), diRate)) / 6.0f);
            }
            float g[numEq] = {};
            for (int it = 0; it < 120; ++it)
                for (int b = 0; b < numEq; ++b)
                {
                    float num = 0, den = 0.5f;
                    for (int i = 0; i < numBands24; ++i)
                    {
                        float rest = want[i];
                        for (int j = 0; j < numEq; ++j) if (j != b) rest -= g[j] * perDb[j][i];
                        num += rest * perDb[b][i]; den += perDb[b][i] * perDb[b][i];
                    }
                    g[b] = juce::jlimit (-9.0f, 9.0f, num / den);
                }
            for (int b = 0; b < numEq; ++b) eq[b].gain = eq[b].clone = g[b];

            juce::dsp::IIR::Filter<float> f[numEq];  // loudness including the EQ
            for (int b = 0; b < numEq; ++b)
                f[b].coefficients = new juce::dsp::IIR::Coefficients<float> (eqCoeffs (eq[b], diRate));
            double q = 0;
            for (float v : y) { for (auto& e1 : f) v = e1.processSample (v); q += v * v; }
            pickMakeup = juce::jlimit (0.05f, 4.0f, 0.16f / (float) std::sqrt (q / part + 1.0e-9));
        }

        // hand the result over to the controls, now that the search is done
        drive.store (pickDrive); cab.store (pickCab);
        low.store (pickLow); mid.store (pickMid); treble.store (pickTreble);
        makeup.store (pickMakeup);

        eqActive = true; eqOn = true;

        // ------------------------------------------------------------------ bass rig
        designBass();

        ready = true; say ("Ton geklont. EQ steht, Regler sind frei einstellbar.");
    }


    // ------------------------------------------------------------ offline check
    // Measures the bands of our own tone against the song's guitar through the
    // same analysis, so the fit can be judged without guessing by ear.
    juce::String verify()
    {
        const int len = captured.load();
        if (refG.empty() || len < N * 4) return "Erst Ton klonen.";
        const Spec ref = bands (refG, refRate);
        const int part = juce::jmin (len, (int) (diRate * 3));
        std::vector<float> y ((size_t) part, 0.0f);
        std::vector<float> tmp ((size_t) part);
        Tight front; front.set (tightKnob, boostKnob, diRate);
        for (int i = 0; i < part; ++i) tmp[i] = front.process (di[i], diRate) * trimIn;
        juce::dsp::Oversampling<float> osp (1, 2, juce::dsp::Oversampling<float>::filterHalfBandPolyphaseIIR);
        osp.initProcessing ((size_t) part);
        {
            float* chans[1] = { tmp.data() };
            juce::dsp::AudioBlock<float> blk (chans, 1, (size_t) part);
            auto up = osp.processSamplesUp (blk);
            for (size_t i = 0; i < up.getNumSamples(); ++i) up.setSample (0, (int) i, preamp (up.getSample (0, (int) i), drive));
            osp.processSamplesDown (blk);
        }
        const float knobs[] = { low, mid, treble };
        juce::dsp::IIR::Filter<float> t[3];
        for (int k = 0; k < 3; ++k)
        {
            t[k].coefficients = new juce::dsp::IIR::Coefficients<float> (toneCoeffs (k, diRate, knobs[k]));
            t[k].reset();
        }
        for (int i = 0; i < part; ++i)
        {
            float v = tmp[i];
            for (int k = 0; k < 3; ++k) v = t[k].processSample (v);
            y[i] = v;
        }
        if (eqOn)
        {
            juce::dsp::IIR::Filter<float> f[numEq];
            for (int b = 0; b < numEq; ++b)
            {
                f[b].coefficients = new juce::dsp::IIR::Coefficients<float> (eqCoeffs (eq[b], diRate));
                f[b].reset();
            }
            for (int i = 0; i < part; ++i)
                for (int b = 0; b < numEq; ++b) y[i] = f[b].processSample (y[i]);
        }
        {   // cab of the chosen type, straight from the design data
            double sr; auto ir = cabIr (cab, sr);
            const int taps = juce::jmin (1024, ir.getNumSamples());
            const float* h = ir.getReadPointer (0);
            std::vector<float> z ((size_t) part, 0.0f);
            for (int i = 0; i < part; ++i)
                for (int tt = 0; tt < taps && tt <= i; ++tt) z[i] += h[tt] * y[i - tt];
            y.swap (z);
        }
        const Spec got = bands (spectrum (y.data(), part), diRate);
        float e = 0, gmax = 0, worst = -1, s = -1, c = -1;
        for (int i = 0; i < numBands24; ++i)
        {
            const float d = got[i] + 18.0f - ref[i];      // bands() is level free; 18 dB is only a rough offset
            e += d * d; gmax = juce::jmax (gmax, std::abs (d)); if (gmax == std::abs (d)) worst = bandHz (i);
            s += d * d * (i + 1) / numBands24;
            c += d * d * (numBands24 - i) / numBands24;
        }
        juce::String r;
        r << "Check: Abweichung " << juce::String (std::sqrt (e / numBands24), 1) << " dB (Mittel), "
          << juce::String (gmax, 1) << " dB max bei " << juce::String (worst, 0) << " Hz. ";
        r << (s / numBands24 < c / numBands24 ? "Zu hell geraten." : "Zu dunkel geraten.");
        return r;
    }

    // ------------------------------- bass rig: tuned for modern rock and metal bass
    void designBass()
    {
        if (refB.empty() || captured.load() < N * 4) return;

        // 1. octaver, input trim and peak level
        std::vector<float> oct ((size_t) captured, 0.0f);
        {
            Octaver o; o.prepare (diRate);
            for (int i = 0; i < captured; ++i) oct[i] = o.process (di[i]);
        }
        double e = 0; int cnt = 0;
        for (int i = 0; i < captured; ++i) if (std::abs (di[i]) > 0.005f) { e += di[i] * di[i]; ++cnt; }
        if (cnt < N) return;
        trimBass = juce::jlimit (0.2f, 40.0f, 0.125f / (float) std::sqrt (e / cnt));
        float pk = 0; for (int i = 0; i < captured.load(); ++i) pk = juce::jmax (pk, std::abs (oct[i] * trimBass));
        bLevel.store (juce::jmax (1.0e-6f, pk));

        // 2. analyse the song's bass and our own signal on the same grid
        bassBands.buildGrid();
        const int have = captured.load();
        const int part = juce::jmin (have, (int) (diRate * 5));
        std::vector<float> pre ((size_t) part, 0.0f);
        for (int i = 0; i < part; ++i) pre[i] = oct[i] * trimBass;
        const Spec ref = bassBands.of (refB, refRate);
        Spec src = bassBands.of (spectrum (pre.data(), part), diRate);
        {
            float m = 0; for (int i = 0; i < numBands24; ++i) m += src[i]; m /= numBands24;
            for (int i = 0; i < numBands24; ++i) src[i] -= m;
        }

        // 3. drive: as much grit as the song's bass has, worked out from the low band's crest
        const float refC = blockCrestDb (stemsBass());
        float bestD = 0.35f, bestScore = 1.0e9f;
        std::vector<float> test ((size_t) part);
        for (float d = 0.05f; d < 1.0f; d += 0.07f)
        {
            for (int i = 0; i < part; ++i) test[i] = bassPre (pre[i], d);
            const float sc = std::abs (blockCrestDb (test) - refC);
            if (sc < bestScore) { bestScore = sc; bestD = d; }
        }
        bassDrive.store (bestD);
        for (int i = 0; i < part; ++i) test[i] = bassPre (pre[i], bestD);

        // 4. tone stack, fixed voicing: the low stays tight, the mids carry the definition
        {
            const float v[3] = { 3.2f, 6.4f, 5.4f };
            for (int k = 0; k < 3; ++k) bTone[k].store (v[k]);
        }
        std::vector<float> voiced ((size_t) part);
        {
            juce::dsp::IIR::Filter<float> f[3];
            for (int k = 0; k < 3; ++k)
            { f[k].coefficients = new juce::dsp::IIR::Coefficients<float> (toneCoeffs (k, diRate, bTone[k])); f[k].reset(); }
            for (int i = 0; i < part; ++i) { float v = test[i]; for (int k = 0; k < 3; ++k) v = f[k].processSample (v); voiced[i] = v; }
        }

        // 5. cab: pick the one that gets closest to the song, with the EQ switched off
        int bestCab = 0; float bestCabScore = 1.0e9f; std::vector<float> bestIr;
        { double sr0; auto ir0 = bassCabIr (0, sr0);
          bestIr.assign (ir0.getReadPointer (0), ir0.getReadPointer (0) + ir0.getNumSamples()); }
        const int numCabs = userIr.getNumSamples() > 0 ? 4 : 3;
        for (int c = 0; c < numCabs; ++c)
        {
            double sr; auto ir = bassCabIr (c, sr);
            const int taps = juce::jmin (512, ir.getNumSamples());
            const float* h = ir.getReadPointer (0);
            std::vector<float> y ((size_t) part, 0.0f);
            for (int i = 0; i < part; ++i)
                for (int t = 0; t < taps && t <= i; ++t) y[i] += h[t] * voiced[i - t];
            Spec got = bassBands.of (spectrum (y.data(), part), diRate);
            float off = 0; for (int i = 0; i < numBands24; ++i) off += (ref[i] - got[i]) / numBands24;
            float miss = 0; for (int i = 0; i < numBands24; ++i) { const float d = ref[i] - got[i] - off; miss += d * d; }
            if (miss < bestCabScore)
            {
                bestCabScore = miss; bestCab = c;
                bestIr.assign (ir.getReadPointer (0), ir.getReadPointer (0) + ir.getNumSamples());
            }
        }
        bCab = bestCab;

        // 6. EQ: flat start, then the gains that lift the low end and that push the mids forward
        {
            std::vector<float> tgt ((size_t) numBands24, 0.0f);
            const std::vector<float> sh = bassVoicing (bassBands.hz);
            {
                const int taps = juce::jmin (512, (int) bestIr.size());
                const float* h = bestIr.data();
                std::vector<float> y ((size_t) part, 0.0f);
                for (int i = 0; i < part; ++i)
                    for (int t = 0; t < taps && t <= i; ++t) y[i] += h[t] * voiced[i - t];
                Spec got = bassBands.of (spectrum (y.data(), part), diRate);
                for (int i = 0; i < numBands24; ++i) tgt[i] = ref[i] - got[i];
            }
            std::vector<float> basis[numBassEq];
            for (int b = 0; b < numBassEq; ++b)
            {
                BEq probe; probe.freq = (float) bassEqFreq[b]; probe.q = bassEqQ[b];
                shapeOnGrid (bassBands.hz, b == 0 || b == numBassEq - 1, probe.freq, probe.q, 6.0f, basis[b]);
            }
            float g[numBassEq] = {};
            for (int it = 0; it < 120; ++it)
                for (int b = 0; b < numBassEq; ++b)
                {
                    float num = 0, den = 0;
                    for (int i = 0; i < numBands24; ++i)
                    {
                        float rest = tgt[i] + sh[i];
                        for (int j = 0; j < numBassEq; ++j) if (j != b) rest -= g[j] * basis[j][i];
                        num += rest * basis[b][i]; den += basis[b][i] * basis[b][i];
                    }
                    num -= 0.02f * g[b]; den += 0.02f;
                    g[b] = juce::jlimit (-12.0f, 12.0f, num / den);
                }
            for (int b = 0; b < numBassEq; ++b)
            { beq[b].freq = (float) bassEqFreq[b]; beq[b].q = bassEqQ[b]; beq[b].gain = g[b]; beq[b].autoGain = true; }

            // 7. makeup: put the result back at the level of the input
            std::vector<float> y ((size_t) part, 0.0f);
            {
                const int taps = juce::jmin (512, (int) bestIr.size());
                const float* h = bestIr.data();
                juce::dsp::IIR::Filter<float> f[numBassEq];
                for (int b = 0; b < numBassEq; ++b)
                { f[b].coefficients = new juce::dsp::IIR::Coefficients<float> (bassEqCoeffs (b, beq[b], diRate)); f[b].reset(); }
                std::vector<float> z ((size_t) part, 0.0f);
                for (int i = 0; i < part; ++i)
                {
                    float v = voiced[i];
                    for (int b = 0; b < numBassEq; ++b) v = f[b].processSample (v);
                    z[i] = v;
                }
                for (int i = 0; i < part; ++i)
                    for (int t = 0; t < taps && t <= i; ++t) y[i] += h[t] * z[i - t];
            }
            double q = 0; for (float v : y) q += v * v;
            double s = 0; for (int i = 0; i < part; ++i) s += voiced[i] * voiced[i];
            const float g2 = (float) std::sqrt (q / (s + 1.0e-12));
            bassMakeup.store (juce::jlimit (0.05f, 8.0f, g2));
            const float loud = (float) (0.12 / std::sqrt (q / part + 1.0e-9));
            juce::ignoreUnused (loud);
            bassMakeup.store (juce::jlimit (0.05f, 6.0f, (float) (0.15 / std::sqrt (q / part + 1.0e-9))));
            bassThr = juce::jlimit (0.02f, 1.0f, (float) std::sqrt (s / part) * 1.2f);
        }

        const juce::ScopedLock sl (getCallbackLock());
        for (int b = 0; b < numBassEq; ++b)
        {
            beqF[b].coefficients = new juce::dsp::IIR::Coefficients<float> (bassEqCoeffs (b, beq[b], rate));
            beqF[b].reset();
        }
        loadBassCab();
    }

    const std::vector<float>& stemsBass() const { return refBFull; }

    juce::AudioBuffer<float> bassCabIr (int type, double& sr)
    {
        if (type == 3 && userIr.getNumSamples() > 0) { sr = userIrRate; return userIr; }
        sr = rate; return builtInBassCab (juce::jlimit (0, 2, type), rate);
    }
    void loadBassCab()
    {
        double sr; auto ir = bassCabIr (bCab, sr);
        using C = juce::dsp::Convolution;
        bassCab.loadImpulseResponse (std::move (ir), sr, C::Stereo::no, C::Trim::no, C::Normalise::no);
    }

    // ------------------------------------------------ bass rig in the audio thread
    void bassRig (float* y, int n)
    {
        for (int i = 0; i < n; ++i) y[i] = bassPre.process (y[i] * trimBass, bassDrive);

        const float aCoef = std::exp (float (-1.0 / (juce::jmax (1.0f, bAttack.load()) * 0.001 * rate)));
        const float rCoef = std::exp (float (-1.0 / (juce::jmax (1.0f, bRelease.load()) * 0.001 * rate)));
        const float slope = 1.0f - 1.0f / juce::jmax (1.0f, bRatio.load());
        const float thr = bassThr;

        if ((int) bassMix.size() < n) bassMix.assign ((size_t) n, 0.0f);
        std::fill (bassMix.begin(), bassMix.begin() + n, 0.0f);

        for (int i = 0; i < n; ++i)
        {
            const float lo = compLow[0].processSample (y[i]);     // below 90 Hz
            const float lm = compLow[1].processSample (y[i]);     // below 220 Hz
            const float band[numBassLow] = { lo, lm - lo, y[i] - lm };
            for (int k = 0; k < numBassLow; ++k)
            {
                const float a = std::abs (band[k]);
                envBand[k] = a > envBand[k] ? a + aCoef * (envBand[k] - a) : a + rCoef * (envBand[k] - a);
                const float over = envBand[k] / juce::jmax (1.0e-6f, thr);
                bassMix[(size_t) i] += band[k] * (over > 1.0f ? std::pow (over, -slope) : 1.0f);
            }
        }

        for (int i = 0; i < n; ++i) y[i] = bassMix[(size_t) i];
    }

    void build()
    {
        loadCab();
        const int len = captured.load();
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
        guitarEq.prepare (spec); bassEq.prepare (spec); bassCab.prepare (spec) ; octaver.prepare (sr); octBass.prepare (sr);
        bassPre.prepare (sr);
        bass.setSize (1, block);
        gateBuf.assign ((size_t) block, 1.0f); tight.set (tightKnob, boostKnob, sr); tight.boost.reset();
        os.initProcessing ((size_t) block); os.reset();
        for (int k = 0; k < 3; ++k)
        {
            tone[k].coefficients = new juce::dsp::IIR::Coefficients<float> (toneCoeffs (k, sr, 5.0f));
            tone[k].reset();
        }
        eqHp.coefficients = new juce::dsp::IIR::Coefficients<float> (bandCoeffs (sr, 45.0f));
        eqHp.reset();
        for (int b = 0; b < numEq; ++b)
        {
            eqF[b].coefficients = new juce::dsp::IIR::Coefficients<float> (eqCoeffs (eq[b], sr));
            eqF[b].reset();
        }
        bassOs.initProcessing ((size_t) block); bassOs.reset();
        bassHp.coefficients = new juce::dsp::IIR::Coefficients<float> (Shelf::makeLowPass (sr, 45.0f, 0.7f));
        bassHp.reset();
        for (int k = 0; k < 3; ++k)
        {
            bassTone[k].coefficients = new juce::dsp::IIR::Coefficients<float> (toneCoeffs (k, sr, 5.0f));
            bassTone[k].reset();
        }
        for (int b = 0; b < numBassEq; ++b)
        {
            beqF[b].coefficients = new juce::dsp::IIR::Coefficients<float> (bassEqCoeffs (b, beq[b], sr));
            beqF[b].reset();
        }
        // band split for the compressor: the differences of two lowpasses, so the bands sum up again
        for (int k = 0; k < 2; ++k)
        {
            compLow[k].coefficients = new juce::dsp::IIR::Coefficients<float> (Shelf::makeLowPass (sr, (float) bassCross[k], 0.7f));
            compLow[k].reset();
        }
        for (auto& v : envBand) v = 0.0f;
        bassResF[0].coefficients = new juce::dsp::IIR::Coefficients<float> (Shelf::makeLowShelf (sr, bassRes[0], 0.7f, 2.5f)); bassResF[0].reset();
        bassResF[1].coefficients = new juce::dsp::IIR::Coefficients<float> (Shelf::makeLowShelf (sr, bassRes[2], 0.7f, 2.5f)); bassResF[1].reset();
        delayLine.assign ((size_t) (sr * 0.018), 0.0f); delayPos = 0;   // 18 ms for the doubled side
        build(); loadBassCab();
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
        tight.set (tightKnob, boostKnob, rate);
        const float gateAt = gateDb > -79.5f ? juce::Decibels::decibelsToGain (gateDb.load()) : 0.0f;
        const float hold = std::exp (float (-1.0 / (0.05 * rate))), open = 1.0f - std::exp (float (-1.0 / (0.001 * rate))),
                    close = 1.0f - std::exp (float (-1.0 / (0.06 * rate)));
        for (int i = 0; i < n; ++i)
        {
            if (learning && captured < (int) di.size()) di[(size_t) captured++] = x[i];
            y[i] = octBass.process (x[i]);   // one octave down, before the bass rig
            gateEnv = juce::jmax (std::abs (x[i]), gateEnv * hold);
            const float want = gateEnv > (gateGain > 0.5f ? gateAt * 0.7f : gateAt) ? 1.0f : 0.0f;
            gateGain += (want - gateGain) * (want > gateGain ? open : close);
            gateBuf[(size_t) i] = gateAt > 0 ? gateGain : 1.0f;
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
        if (eqOn)
        {
            for (int b = 0; b < numEq; ++b) *eqF[b].coefficients = eqCoeffs (eq[b], rate);
            for (int i = 0; i < n; ++i)
                for (int b = 0; b < numEq; ++b) x[i] = eqF[b].processSample (x[i]);
        }
        buffer.applyGain (0, 0, n, makeup);
        juce::FloatVectorOperations::multiply (x, gateBuf.data(), n);
        juce::FloatVectorOperations::multiply (y, gateBuf.data(), n);
        if (ready)
        {
            bassRig (y, n);
            for (int k = 0; k < 3; ++k)
            {
                *bassTone[k].coefficients = toneCoeffs (k, rate, bTone[k].load());
                for (int i = 0; i < n; ++i) y[i] = bassTone[k].processSample (y[i]);
            }
            for (int b = 0; b < numBassEq; ++b)
            {
                *beqF[b].coefficients = bassEqCoeffs (b, beq[b], rate);
                for (int i = 0; i < n; ++i) y[i] = beqF[b].processSample (y[i]);
            }
            bassCab.process (juce::dsp::ProcessContextReplacing<float> (bb));
            bass.applyGain (0, 0, n, bassMakeup);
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
        s.writeFloat (low); s.writeFloat (mid); s.writeFloat (treble); s.writeFloat (trimIn); s.writeFloat (makeup);
        s.writeInt (cab); s.writeFloat (refCrest); s.writeString (userIrPath);
        for (int b = 0; b < numEq; ++b) { s.writeFloat (eq[b].type); s.writeFloat (eq[b].freq); s.writeFloat (eq[b].q); s.writeFloat (eq[b].gain); }
        s.writeBool (eqActive); s.writeBool (eqOn);
        for (auto& b : eq) s.writeFloat (b.clone);
        {
            std::vector<float> ir (N, 0.0f);
            if (cloneIr.getNumSamples() == N) std::copy_n (cloneIr.getReadPointer (0), N, ir.begin());
            s.writeDouble (cloneRate); s.write (ir.data(), N * sizeof (float));
        }
        s.writeFloat (tightKnob); s.writeFloat (boostKnob); s.writeFloat (gateDb);
        s.writeFloat (bassDrive); s.writeInt (bCab); s.writeFloat (bassMakeup); s.writeFloat (trimBass); s.writeFloat (bassThr);
        for (auto& v : bTone) s.writeFloat (v);
        for (auto& b : beq) { s.writeFloat (b.freq); s.writeFloat (b.q); s.writeFloat (b.gain); }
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
        if (! s.isExhausted())
            for (int b = 0; b < numEq; ++b)
            { eq[b].type = s.readFloat(); eq[b].freq = s.readFloat(); eq[b].q = s.readFloat(); eq[b].gain = s.readFloat(); }
        if (! s.isExhausted()) eqActive = s.readBool();
        for (auto& b : eq) b.clone = b.gain;
        if (! s.isExhausted()) { eqOn = s.readBool(); for (auto& b : eq) b.clone = s.readFloat(); }
        if (! s.isExhausted())
        {
            cloneRate = s.readDouble(); cloneIr.setSize (1, N);
            s.read (cloneIr.getWritePointer (0), N * (int) sizeof (float));
            if (cloneIr.getMagnitude (0, N) == 0.0f) cloneIr.setSize (0, 0);
        }
        if (! s.isExhausted())
        {
            tightKnob = s.readFloat(); boostKnob = s.readFloat(); gateDb = s.readFloat();
        }
        if (! s.isExhausted())
        {
            bassDrive = s.readFloat(); bCab = s.readInt(); bassMakeup = s.readFloat(); trimBass = s.readFloat(); bassThr = s.readFloat();
            for (auto& v : bTone) v = s.readFloat();
            for (auto& b : beq) { b.freq = s.readFloat(); b.q = s.readFloat(); b.gain = s.readFloat(); }
            loadBassCab();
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
    // bass rig knobs: drive, its own tone stack, compressor and cab
    juce::Slider bDrive, bToneS[3], bAtt, bRel, bRat; juce::Label bDriveL, bToneL[3], bAttL, bRelL, bRatL;
    juce::ComboBox bCabBox;
    juce::Slider s[8]; juce::Label l[8], status;
    juce::Slider fx[3]; juce::Label fxL[3];
    float eGain[numEq] = {};   // last manual values, kept for the on/off switch
    juce::ComboBox cabBox; juce::TextButton irButton { "Eigene IR laden" };
    // integrated EQ: 5 bands, each with a type box, frequency, Q and gain, plus a master switch
    juce::ToggleButton eqOn { "EQ aktiv" }, eqAuto { "Auto (Klon)" };
    juce::Slider eqFreq[numEq], eqQ[numEq], eqGain[numEq];
    juce::Label eqFreqL[numEq], eqQL[numEq], eqGainL[numEq];
    juce::TextButton eqFlat { "EQ flach" }, eqCheck { "EQ prüfen" };
    static juce::String eqFreqText (double v) { return v >= 1000.0 ? juce::String (v / 1000.0, 1) + " kHz" : juce::String (v, 0) + " Hz"; }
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
        std::atomic<float>* front[] = { &p.tightKnob, &p.boostKnob, &p.gateDb };
        const char* frontNames[] = { "Tight", "Mid-Boost", "Gate dB" };
        for (int i = 0; i < 3; ++i)
        {
            auto* v = front[i];
            fx[i].setRange (i == 2 ? -80.0 : 0.0, i == 2 ? -30.0 : 10.0, 0.1);
            fx[i].setValue (v->load(), juce::dontSendNotification);
            fx[i].onValueChange = [this, i, v] { *v = (float) fx[i].getValue(); };
            fxL[i].setText (frontNames[i], juce::dontSendNotification);
            addAndMakeVisible (fx[i]); addAndMakeVisible (fxL[i]);
        }
        wide.setToggleState (p.wide, juce::dontSendNotification);
        s[3].setEnabled (! p.wide);
        wide.onClick = [this] { p.wide = wide.getToggleState(); s[3].setEnabled (! p.wide); };
        addAndMakeVisible (wide);
        solo.setToggleState (p.bassSolo, juce::dontSendNotification);
        solo.onClick = [this] { p.bassSolo = solo.getToggleState(); };
        addAndMakeVisible (solo);
        cabBox.addItemList ({ "Cab: 4x12 Modern", "Cab: 4x12 Vintage", "Cab: 2x12 Offen", "Cab: Eigene IR", "Cab: Klon-IR (aus Song)" }, 1);
        cabBox.setItemEnabled (5, p.cloneIr.getNumSamples() > 0);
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
            if (! p.learning)
            {
                p.startLearning();
                learn.setButtonText ("2. DI lernen: Stopp");
                p.say ("Aufnahme startet: jetzt spielen, dann Stopp druecken.");
                return;
            }
            p.learning = false; learn.setButtonText ("2. DI lernen: Start");
            p.say (p.analyseState());
            p.match(); p.build();
        };
        eqOn.setToggleState (p.eqOn, juce::dontSendNotification);
        eqOn.onClick = [this] { p.eqOn = eqOn.getToggleState(); };
        addAndMakeVisible (eqOn);

        for (int b = 0; b < numEq; ++b)
        {
            auto& band = p.eq[b];
            eqFreq[b].setRange (30.0, 12000.0, 1.0);
            eqFreq[b].setSkewFactorFromMidPoint (800.0);
            eqFreq[b].setValue (band.freq, juce::dontSendNotification);
            eqFreq[b].onValueChange = [this, b] { const juce::ScopedLock sl (p.getCallbackLock()); p.eq[b].freq = (float) eqFreq[b].getValue(); };
            eqQ[b].setRange (0.3, 4.0, 0.01);
            eqQ[b].setValue (band.q, juce::dontSendNotification);
            eqQ[b].onValueChange = [this, b] { const juce::ScopedLock sl (p.getCallbackLock()); p.eq[b].q = (float) eqQ[b].getValue(); };
            eqGain[b].setRange (-12.0, 12.0, 0.1);
            eqGain[b].setValue (band.gain, juce::dontSendNotification);
            eqGain[b].onValueChange = [this, b]
            {
                const juce::ScopedLock sl (p.getCallbackLock());
                p.eq[b].autoGain = false;
                p.eq[b].gain = (float) eqGain[b].getValue();
            };
            eqFreqL[b].setText (b == 0 ? "EQ Low" : (b == numEq - 1 ? "EQ High" : "EQ " + juce::String (b)), juce::dontSendNotification);
            eqQL[b].setText ("Q", juce::dontSendNotification);
            eqGainL[b].setText ("dB", juce::dontSendNotification);
            addAndMakeVisible (eqFreq[b]); addAndMakeVisible (eqQ[b]); addAndMakeVisible (eqGain[b]);
            addAndMakeVisible (eqFreqL[b]); addAndMakeVisible (eqQL[b]); addAndMakeVisible (eqGainL[b]);
        }
        for (int b = 0; b < numEq; ++b) eqFreq[b].textFromValueFunction = eqFreqText;

        eqCheck.onClick = [this]
        {
            const juce::ScopedLock sl (p.getCallbackLock());
            p.say (p.verify());
        };
        addAndMakeVisible (eqCheck);

        eqAuto.setToggleState (true, juce::dontSendNotification);
        eqAuto.onClick = [this]
        {
            const juce::ScopedLock sl (p.getCallbackLock());
            for (int b = 0; b < numEq; ++b)
            {
                p.eq[b].autoGain = eqAuto.getToggleState();
                if (p.eq[b].autoGain) p.eq[b].gain = p.eq[b].clone;
                eqGain[b].setValue (p.eq[b].gain, juce::dontSendNotification);
            }
        };
        addAndMakeVisible (eqAuto);

        eqFlat.onClick = [this]
        {
            const juce::ScopedLock sl (p.getCallbackLock());
            for (int b = 0; b < numEq; ++b) { p.eq[b].autoGain = false; p.eq[b].gain = 0.0f; }
            eqAuto.setToggleState (false, juce::dontSendNotification);
            for (int b = 0; b < numEq; ++b) eqGain[b].setValue (0.0, juce::dontSendNotification);
        };
        addAndMakeVisible (eqFlat);

        bDrive.setRange (0.0, 1.0, 0.01); bDrive.setValue (p.bassDrive, juce::dontSendNotification);
        bDrive.onValueChange = [this] { p.bassDrive = (float) bDrive.getValue(); };
        bDriveL.setText ("Bass Drive", juce::dontSendNotification);
        for (int k = 0; k < 3; ++k)
        {
            bToneS[k].setRange (0.0, 10.0, 0.01); bToneS[k].setDoubleClickReturnValue (true, 5.0);
            bToneS[k].setValue (p.bTone[k], juce::dontSendNotification);
            bToneS[k].onValueChange = [this, k] { p.bTone[k] = (float) bToneS[k].getValue(); };
            bToneL[k].setText (k == 0 ? "Bass Low" : (k == 1 ? "Bass Mid" : "Bass High"), juce::dontSendNotification);
            addAndMakeVisible (bToneS[k]); addAndMakeVisible (bToneL[k]);
        }
        bAtt.setRange (1.0, 100.0, 0.5); bAtt.setValue (p.bAttack, juce::dontSendNotification);
        bAtt.onValueChange = [this] { p.bAttack = (float) bAtt.getValue(); };
        bAttL.setText ("Att ms", juce::dontSendNotification);
        bRel.setRange (20.0, 800.0, 1.0); bRel.setValue (p.bRelease, juce::dontSendNotification);
        bRel.onValueChange = [this] { p.bRelease = (float) bRel.getValue(); };
        bRelL.setText ("Rel ms", juce::dontSendNotification);
        bRat.setRange (1.0, 10.0, 0.1); bRat.setValue (p.bRatio, juce::dontSendNotification);
        bRat.onValueChange = [this] { p.bRatio = (float) bRat.getValue(); };
        bRatL.setText ("Ratio", juce::dontSendNotification);
        bCabBox.addItemList ({ "Bass Cab: Modern", "Bass Cab: Vintage", "Bass Cab: Warm", "Bass Cab: Eigene IR" }, 1);
        bCabBox.setSelectedId (p.bCab + 1, juce::dontSendNotification);
        bCabBox.onChange = [this] { p.bCab = bCabBox.getSelectedId() - 1; p.loadBassCab(); };
        addAndMakeVisible (bDrive); addAndMakeVisible (bDriveL);
        addAndMakeVisible (bAtt); addAndMakeVisible (bAttL);
        addAndMakeVisible (bRel); addAndMakeVisible (bRelL);
        addAndMakeVisible (bRat); addAndMakeVisible (bRatL);
        addAndMakeVisible (bCabBox);

        for (auto* c : std::initializer_list<juce::Component*> { &load, &learn, &bass, &status }) addAndMakeVisible (c);
        if (p.learning) learn.setButtonText ("2. DI lernen: Stopp");
        status.setMinimumHorizontalScale (0.7f);
        setSize (1100, 630);
        startTimerHz (5);
    }
    void timerCallback() override
    {
        auto t = p.message();
        if (p.isThreadRunning()) t << "  " << int (p.progress * 100) << " %";
        else
        {
            const float v[] = { p.drive, p.low, p.mid, p.treble };
            const int at[] = { 0, 5, 6, 7 };
            for (int i = 0; i < 4; ++i) if (! s[at[i]].isMouseButtonDown()) s[at[i]].setValue (v[i], juce::dontSendNotification);
            const float front[] = { p.tightKnob, p.boostKnob, p.gateDb };
            for (int i = 0; i < 3; ++i) if (! fx[i].isMouseButtonDown()) fx[i].setValue (front[i], juce::dontSendNotification);
            cabBox.setItemEnabled (5, p.cloneIr.getNumSamples() > 0);
            cabBox.setSelectedId (p.cab + 1, juce::dontSendNotification);
            if (p.eqActive)
            {
                for (int b = 0; b < numEq; ++b)
                {
                    eGain[b] = p.eq[b].gain;
                    if (! eqGain[b].isMouseButtonDown()) eqGain[b].setValue (p.eq[b].gain, juce::dontSendNotification);
                    if (! eqFreq[b].isMouseButtonDown()) eqFreq[b].setValue (p.eq[b].freq, juce::dontSendNotification);
                    if (! eqQ[b].isMouseButtonDown())    eqQ[b].setValue (p.eq[b].q, juce::dontSendNotification);
                }
                eqAuto.setToggleState (p.eq[0].autoGain, juce::dontSendNotification);
                eqOn.setToggleState (p.eqOn, juce::dontSendNotification);
                if (! bDrive.isMouseButtonDown()) bDrive.setValue (p.bassDrive, juce::dontSendNotification);
                for (int k = 0; k < 3; ++k) if (! bToneS[k].isMouseButtonDown()) bToneS[k].setValue (p.bTone[k], juce::dontSendNotification);
                if (! bCabBox.isMouseButtonDown()) bCabBox.setSelectedId (p.bCab + 1, juce::dontSendNotification);
            }
        }
        status.setText (t, juce::dontSendNotification);
    }
    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff202328));
        auto r = status.getBounds().expanded (6, 2);
        g.setColour (juce::Colour (0xff2c3038));
        g.fillRoundedRectangle (r.toFloat(), 4.0f);
    }
    void resized() override
    {
        auto a = getLocalBounds().reduced (18);
        status.setBounds (a.removeFromTop (44).reduced (6, 4));   // always visible, at the top
        a.removeFromTop (8);
        auto left = a.removeFromLeft (a.getWidth() / 2 - 10);
        a.removeFromLeft (20);
        auto cut = [] (juce::Rectangle<int>& col) { return col.removeFromTop (38).reduced (0, 3); };

        // left column: cloning and guitar
        load.setBounds (cut (left)); learn.setBounds (cut (left));
        { auto r = cut (left); bass.setBounds (r.removeFromLeft (r.getWidth() / 2)); solo.setBounds (r); }
        wide.setBounds (cut (left));
        { auto r = cut (left); cabBox.setBounds (r.removeFromLeft (r.getWidth() / 2)); irButton.setBounds (r); }
        for (int i : { 0, 5, 6, 7, 1, 2, 3, 4 }) { auto r = cut (left); l[i].setBounds (r.removeFromLeft (100)); s[i].setBounds (r); }

        // right column: guitar front end, bass rig and EQ
        for (int i = 0; i < 3; ++i) { auto r = cut (a); fxL[i].setBounds (r.removeFromLeft (100)); fx[i].setBounds (r); }
        { auto r = cut (a); bDriveL.setBounds (r.removeFromLeft (100)); bDrive.setBounds (r.removeFromLeft (200)); bCabBox.setBounds (r); }
        for (int k = 0; k < 3; ++k) { auto r = cut (a); bToneL[k].setBounds (r.removeFromLeft (100)); bToneS[k].setBounds (r); }
        { auto r = cut (a); const int w = r.getWidth() / 3;
          auto c = r.removeFromLeft (w); bAttL.setBounds (c.removeFromLeft (50)); bAtt.setBounds (c);
          c = r.removeFromLeft (w); bRelL.setBounds (c.removeFromLeft (50)); bRel.setBounds (c);
          bRatL.setBounds (r.removeFromLeft (50)); bRat.setBounds (r); }
        { auto r = cut (a); const int w = r.getWidth() / 4;
          eqOn.setBounds (r.removeFromLeft (w)); eqAuto.setBounds (r.removeFromLeft (w));
          eqFlat.setBounds (r.removeFromLeft (w)); eqCheck.setBounds (r); }
        for (int b = 0; b < numEq; ++b)
        {
            auto r = cut (a);
            eqFreqL[b].setBounds (r.removeFromLeft (60));
            eqFreq[b].setBounds (r.removeFromLeft (170));
            eqQL[b].setBounds (r.removeFromLeft (20));
            eqQ[b].setBounds (r.removeFromLeft (120));
            eqGainL[b].setBounds (r.removeFromLeft (28));
            eqGain[b].setBounds (r);
        }
    }
};

juce::AudioProcessorEditor* ToneClone::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new ToneClone(); }
