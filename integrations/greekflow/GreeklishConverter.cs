// Drop-in Greeklish -> Greek conversion for GreekFlow's word-boundary hook.
//
// NuGet: Microsoft.ML.OnnxRuntime        (CPU is plenty: ~1 ms per word)
// Files: exports/greeklish_mono_int8.onnx + exports/mono_vocab.json
//
// Usage, inside the existing low-level hook instead of the el.txt lookup:
//
//     private readonly GreeklishConverter _converter = GreeklishConverter.Load(
//         Path.Combine(AppContext.BaseDirectory, "models"));
//
//     void OnWordCompleted(string word) {
//         // The two words before and (optionally) after the word being converted.
//         // Context is what decides τη vs τι and στις vs στης.
//         var before = LastTypedWords(2);
//         if (!_converter.TryConvert(word, before, out var greek)) return;  // leave as typed
//         ReplaceLastToken(greek);
//     }
//
// Lookahead is optional: when the next word has not been typed yet, pass an empty
// right context and the model falls back to left context only. If the app wants the
// best answer it can re-convert the previous word once the next one arrives.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace GreekFlow.Greeklish;

public sealed class GreeklishConverter : IDisposable
{
    private readonly InferenceSession _session;
    private readonly Dictionary<char, int> _srcStoi;
    private readonly string[] _labels;
    private readonly int _unk;
    private readonly int _sep, _lt, _gt;
    private readonly double _minConfidence;
    private const int MaxSrc = 64;
    private const float AccentBonus = 1.0f;

    private GreeklishConverter(InferenceSession session, Dictionary<char, int> srcStoi,
                               string[] labels, int unk, double minConfidence)
    {
        _session = session;
        _srcStoi = srcStoi;
        _labels = labels;
        _unk = unk;
        _minConfidence = minConfidence;
        _sep = srcStoi['|'];
        _lt = srcStoi['<'];
        _gt = srcStoi['>'];
    }

    public static GreeklishConverter Load(string modelDir, string modelFile = "greeklish_mono_int8.onnx",
                                          double minConfidence = 0.55)
    {
        var vocab = JsonDocument.Parse(File.ReadAllText(Path.Combine(modelDir, "mono_vocab.json"))).RootElement;
        var stoi = vocab.GetProperty("src_stoi").EnumerateObject()
                        .ToDictionary(p => p.Name[0], p => p.Value.GetInt32());
        var labels = vocab.GetProperty("labels").EnumerateArray().Select(e => e.GetString()!).ToArray();

        var options = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL };
        options.IntraOpNumThreads = 1;  // one word is not worth more; keeps idle CPU flat
        var session = new InferenceSession(Path.Combine(modelDir, modelFile), options);
        return new GreeklishConverter(session, stoi, labels, vocab.GetProperty("unk").GetInt32(), minConfidence);
    }

    /// <summary>Converts one word with no context; returns false when the model is unsure.</summary>
    public bool TryConvert(string greeklish, out string greek) =>
        TryConvert(greeklish, Array.Empty<string>(), Array.Empty<string>(), out greek);

    /// <summary>
    /// Converts one word given the words typed before and after it (Greeklish, as
    /// typed). Fewer than two on either side is fine; empty means "not typed yet".
    /// </summary>
    public bool TryConvert(string greeklish, IEnumerable<string> before, out string greek) =>
        TryConvert(greeklish, before, Array.Empty<string>(), out greek);

    public bool TryConvert(string greeklish, IEnumerable<string> before, IEnumerable<string> after, out string greek)
    {
        greek = greeklish;
        if (string.IsNullOrEmpty(greeklish)) return false;

        var ids = new List<long>(MaxSrc);
        foreach (var w in before)
        {
            foreach (var ch in w) ids.Add(Id(ch));
            ids.Add(_sep);
        }
        ids.Add(_lt);
        var start = ids.Count;
        foreach (var ch in greeklish) ids.Add(Id(ch));
        var end = ids.Count;
        ids.Add(_gt);
        foreach (var w in after)
        {
            ids.Add(_sep);
            foreach (var ch in w) ids.Add(Id(ch));
        }
        while (ids.Count > MaxSrc && start > 0) { ids.RemoveAt(0); start--; end--; if (ids.Count <= MaxSrc) break; }
        if (ids.Count > MaxSrc) { ids.RemoveRange(MaxSrc, ids.Count - MaxSrc); end = Math.Min(end, MaxSrc); start = Math.Min(start, end); }
        if (end <= start) return false;

        var input = new DenseTensor<long>(ids.ToArray(), new[] { 1, ids.Count });
        using var results = _session.Run(new[] { NamedOnnxValue.CreateFromTensor("src_ids", input) });
        var logits = results.First().AsEnumerable<float>().ToArray();
        var nLabels = _labels.Length;
        var len = end - start;

        // Viterbi over the word's labels: at most one tonos, and ς only word-finally.
        var backLabel = new int[2, len];
        var backPrev = new int[2, len];
        var logZ = new double[len];
        double dp0 = 0, dp1 = double.NegativeInfinity;

        for (var k = 0; k < len; k++)
        {
            var offset = (start + k) * nLabels;
            var maxLogit = float.NegativeInfinity;
            for (var l = 0; l < nLabels; l++) maxLogit = Math.Max(maxLogit, logits[offset + l]);
            double sum = 0;
            for (var l = 0; l < nLabels; l++) sum += Math.Exp(logits[offset + l] - maxLogit);
            logZ[k] = maxLogit + Math.Log(sum);

            double bestNo = double.NegativeInfinity, bestOne = double.NegativeInfinity;
            var labNo = 0; var labOne = 0;
            for (var l = 0; l < nLabels; l++)
            {
                var lp = logits[offset + l] - logZ[k];
                switch (AccentCount(l))
                {
                    case 0: if (lp > bestNo) { bestNo = lp; labNo = l; } break;
                    case 1: if (lp > bestOne) { bestOne = lp; labOne = l; } break;
                }
            }

            var move = dp0 + bestOne;
            var keep = dp1 + bestNo;
            var take = move > keep;
            backLabel[1, k] = take ? labOne : labNo;
            backPrev[1, k] = take ? 0 : 1;
            backLabel[0, k] = labNo;
            backPrev[0, k] = 0;
            var nextDp1 = take ? move : keep;
            dp0 += bestNo;
            dp1 = nextDp1;
        }

        var state = dp1 + AccentBonus > dp0 ? 1 : 0;
        var chosen = new int[len];
        double confidence = 0;
        for (var k = len - 1; k >= 0; k--)
        {
            var lab = backLabel[state, k];
            chosen[k] = lab;
            confidence += Math.Exp(logits[(start + k) * nLabels + lab] - logZ[k]);
            state = backPrev[state, k];
        }

        var sb = new System.Text.StringBuilder();
        for (var k = 0; k < len; k++) sb.Append(_labels[chosen[k]]);
        var text = sb.ToString();
        if (text.Length == 0) return false;

        if (text.EndsWith("σ", StringComparison.Ordinal))
            text = text.Substring(0, text.Length - 1) + "ς";

        // Keep the typist's capitalisation even if the model dropped it.
        if (char.IsUpper(greeklish[0]) && !char.IsUpper(text[0]))
            text = char.ToUpperInvariant(text[0]) + text.Substring(1);

        if (confidence / len < _minConfidence) return false;
        greek = text;
        return true;
    }

    private long Id(char ch) => _srcStoi.TryGetValue(ch, out var id) ? id : _unk;

    private int AccentCount(int labelIndex)
    {
        var n = 0;
        foreach (var ch in _labels[labelIndex])
            if ("άέήίόύώΆΈΉΊΌΎΏ".IndexOf(ch) >= 0) n++;
        return n;
    }

    public void Dispose() => _session.Dispose();
}
