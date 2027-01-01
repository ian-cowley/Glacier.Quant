namespace Glacier.Quant.Tests;

using System;
using System.IO;
using Glacier.Quant.Kernels;
using Xunit;

public sealed class LittleBit2QwenRunnerTests
{
    [Fact]
    public void Lb2mBundle_RoundTripsBitExact_AndMatchesReferenceTransformerForward()
    {
        var cfg = new LittleBit2ModelConfig(
            VocabSize: 128,
            HiddenSize: 64,
            IntermediateSize: 128,
            NumLayers: 2,
            NumHeads: 4,
            NumKvHeads: 2,
            HeadDim: 16,
            EosTokenId: 0,
            RmsNormEps: 1e-6f,
            RopeTheta: 1_000_000.0f,
            TieWordEmbeddings: true);

        LittleBit2ModelBundle bundle = CreateSyntheticBundle(cfg, seed: 2026);

        // Save and reload via .lb2m binary container
        string tmpModel = Path.Combine(Path.GetTempPath(), $"glacier_test_{Guid.NewGuid():N}.lb2m");
        string tmpVocab = Path.Combine(Path.GetTempPath(), $"glacier_test_{Guid.NewGuid():N}.vocab.bin");
        try
        {
            bundle.SaveLb2m(tmpModel);
            LittleBit2ModelBundle reloaded = LittleBit2ModelBundle.LoadLb2m(tmpModel);

            Assert.Equal(cfg, reloaded.Config);
            Assert.Equal(bundle.TotalLinearPackedBytes, reloaded.TotalLinearPackedBytes);

            string[] pieces = new string[cfg.VocabSize];
            for (int i = 0; i < cfg.VocabSize; i++) pieces[i] = $" tok{i}";
            var vocab = new LittleBit2VocabTable(pieces);
            vocab.Save(tmpVocab);
            LittleBit2VocabTable vocabReloaded = LittleBit2VocabTable.Load(tmpVocab);
            Assert.Equal(cfg.VocabSize, vocabReloaded.VocabSize);
            Assert.Equal(" tok7 tok11", vocabReloaded.Decode([7, 11]));

            var runnerA = new LittleBit2QwenRunner(bundle, vocab, maxSeqLen: 64);
            var runnerB = new LittleBit2QwenRunner(reloaded, vocabReloaded, maxSeqLen: 64);

            int[] prompt = [3, 17, 42, 9];
            LittleBit2GenerationResult resA = runnerA.GenerateGreedy(prompt, maxNewTokens: 8, LittleBit2InferenceKernelMode.SignXor);
            LittleBit2GenerationResult resB = runnerB.GenerateGreedy(prompt, maxNewTokens: 8, LittleBit2InferenceKernelMode.SignXor);

            Assert.Equal(resA.GeneratedTokenIds, resB.GeneratedTokenIds);
            Assert.Equal(resA.Step0TopIds, resB.Step0TopIds);
            for (int i = 0; i < resA.Step0TopLogits.Length; i++)
                Assert.Equal(resA.Step0TopLogits[i], resB.Step0TopLogits[i]);

            // Verify 10-bit Bit-Plane XNOR-popcount kernel produces near-identical logits (cos >= 0.9999)
            float[] logitsSign = new float[cfg.VocabSize];
            float[] logitsBp10 = new float[cfg.VocabSize];
            runnerB.ResetKvCache();
            for (int i = 0; i < prompt.Length; i++)
                runnerB.ForwardToken(prompt[i], i, logitsSign, computeLogits: i == prompt.Length - 1, kernelMode: LittleBit2InferenceKernelMode.SignXor);

            runnerB.ResetKvCache();
            for (int i = 0; i < prompt.Length; i++)
                runnerB.ForwardToken(prompt[i], i, logitsBp10, computeLogits: i == prompt.Length - 1, kernelMode: LittleBit2InferenceKernelMode.BitPlane10Xnor);

            double cos = ComputeCosine(logitsSign, logitsBp10);
            Assert.True(cos >= 0.9999, $"Expected BP10-XNOR runner logit cosine >= 0.9999, got {cos:F6}");

            // Verify deterministic sampled generation with repetition penalty
            var samp1 = runnerB.GenerateSampled(prompt, maxNewTokens: 8, temperature: 0.7f, topP: 0.9f, repetitionPenalty: 1.2f, seed: 42);
            var samp2 = runnerB.GenerateSampled(prompt, maxNewTokens: 8, temperature: 0.7f, topP: 0.9f, repetitionPenalty: 1.2f, seed: 42);
            Assert.Equal(samp1.GeneratedTokenIds, samp2.GeneratedTokenIds);
            Assert.True(samp1.GeneratedTokenIds.Length > 0);
        }
        finally
        {
            if (File.Exists(tmpModel)) File.Delete(tmpModel);
            if (File.Exists(tmpVocab)) File.Delete(tmpVocab);
        }
    }

    [Fact]
    public void Lb2mBundle_RejectsBadMagicAndTruncation()
    {
        byte[] garbage = new byte[64];
        using var ms = new MemoryStream(garbage);
        Assert.Throws<InvalidDataException>(() => LittleBit2ModelBundle.ReadLb2m(ms));

        using var shortMs = new MemoryStream(new byte[12]);
        Assert.Throws<InvalidDataException>(() => LittleBit2ModelBundle.ReadLb2m(shortMs));
    }

    private static LittleBit2ModelBundle CreateSyntheticBundle(LittleBit2ModelConfig cfg, int seed)
    {
        var rng = new Random(seed);
        Half[] embed = new Half[cfg.VocabSize * cfg.HiddenSize];
        for (int i = 0; i < embed.Length; i++) embed[i] = (Half)((rng.NextDouble() * 2.0 - 1.0) * 0.2);

        float[] finalNorm = new float[cfg.HiddenSize];
        Array.Fill(finalNorm, 1.0f);

        var layers = new LittleBit2TransformerLayer[cfg.NumLayers];
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            float[] inNorm = new float[cfg.HiddenSize];
            float[] postNorm = new float[cfg.HiddenSize];
            Array.Fill(inNorm, 1.0f);
            Array.Fill(postNorm, 1.0f);

            layers[l] = new LittleBit2TransformerLayer(
                inNorm,
                postNorm,
                MakeLinear(cfg.HiddenSize, cfg.HiddenSize, 12, withBias: true, rng),
                MakeLinear(cfg.KvDim, cfg.HiddenSize, 8, withBias: true, rng),
                MakeLinear(cfg.KvDim, cfg.HiddenSize, 8, withBias: true, rng),
                MakeLinear(cfg.HiddenSize, cfg.HiddenSize, 12, withBias: false, rng),
                MakeLinear(cfg.IntermediateSize, cfg.HiddenSize, 16, withBias: false, rng),
                MakeLinear(cfg.IntermediateSize, cfg.HiddenSize, 16, withBias: false, rng),
                MakeLinear(cfg.HiddenSize, cfg.IntermediateSize, 16, withBias: false, rng));
        }
        return new LittleBit2ModelBundle(cfg, embed, finalNorm, layers);
    }

    private static LittleBit2Linear MakeLinear(int rows, int cols, int rank, bool withBias, Random rng)
    {
        LittleBit2Path p1 = MakePath(rows, cols, rank, rng);
        LittleBit2Path p2 = MakePath(rows, cols, rank, rng);
        float[]? bias = null;
        if (withBias)
        {
            bias = new float[rows];
            for (int i = 0; i < rows; i++) bias[i] = (float)(rng.NextDouble() * 0.1 - 0.05);
        }
        return new LittleBit2Linear(new LittleBit2Tensor(rows, cols, p1, p2), bias, LittleBit2Lb2RotationTag.QatLearned);
    }

    private static LittleBit2Path MakePath(int rows, int cols, int rank, Random rng)
    {
        int uStride = (rank + 63) >> 6;
        int vStride = (cols + 63) >> 6;
        ulong[] uBits = new ulong[rows * uStride];
        ulong[] vBits = new ulong[rank * vStride];
        for (int i = 0; i < uBits.Length; i++) uBits[i] = ((ulong)(uint)rng.Next() << 32) | (uint)rng.Next();
        for (int i = 0; i < vBits.Length; i++) vBits[i] = ((ulong)(uint)rng.Next() << 32) | (uint)rng.Next();

        Half[] sr = new Half[rows];
        Half[] sc = new Half[cols];
        Half[] ell = new Half[rank];
        for (int i = 0; i < rows; i++) sr[i] = (Half)(0.05 + rng.NextDouble() * 0.1);
        for (int j = 0; j < cols; j++) sc[j] = (Half)(0.05 + rng.NextDouble() * 0.1);
        for (int k = 0; k < rank; k++) ell[k] = (Half)(0.02 + rng.NextDouble() * 0.05);
        return new LittleBit2Path(rows, cols, rank, uBits, vBits, sr, sc, ell);
    }

    private static double ComputeCosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double va = a[i], vb = b[i];
            dot += va * vb; na += va * va; nb += vb * vb;
        }
        return dot / (Math.Sqrt(na) * Math.Sqrt(nb));
    }
}
