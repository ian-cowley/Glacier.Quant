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

    [Fact]
    public void Lb2mV2_Q8PerRowEmbeddings_HalvesPayload_RoundTripsBitExact_AndPreservesLogitParity()
    {
        var cfg = new LittleBit2ModelConfig(
            VocabSize: 1280,
            HiddenSize: 128,
            IntermediateSize: 256,
            NumLayers: 2,
            NumHeads: 4,
            NumKvHeads: 2,
            HeadDim: 32,
            EosTokenId: 0,
            RmsNormEps: 1e-6f,
            RopeTheta: 1_000_000.0f,
            TieWordEmbeddings: true);

        LittleBit2ModelBundle v1Bundle = CreateSyntheticBundle(cfg, seed: 2027);
        LittleBit2ModelBundle v2Bundle = v1Bundle.ToQ8Embeddings();

        Assert.Equal(LittleBit2EmbeddingFormat.Fp16, v1Bundle.EmbeddingFormat);
        Assert.Equal(LittleBit2EmbeddingFormat.Q8PerRow, v2Bundle.EmbeddingFormat);
        Assert.NotNull(v2Bundle.QuantizedEmbeddings);

        long expectedQ8Bytes = (long)cfg.VocabSize * (cfg.HiddenSize + 2);
        Assert.Equal(expectedQ8Bytes, v2Bundle.EmbeddingPackedBytes);
        double embedRatio = (double)v1Bundle.EmbeddingPackedBytes / v2Bundle.EmbeddingPackedBytes;
        Assert.True(embedRatio > 1.95, $"Expected ~2x embedding compression, got {embedRatio:F3}x");

        string tmpV1 = Path.Combine(Path.GetTempPath(), $"glacier_v1_{Guid.NewGuid():N}.lb2m");
        string tmpV2 = Path.Combine(Path.GetTempPath(), $"glacier_v2_{Guid.NewGuid():N}.lb2m");
        try
        {
            v1Bundle.SaveLb2m(tmpV1);
            v2Bundle.SaveLb2m(tmpV2);

            long v1Size = new FileInfo(tmpV1).Length;
            long v2Size = new FileInfo(tmpV2).Length;
            Assert.True(v2Size < v1Size - (v1Bundle.EmbeddingPackedBytes / 3),
                $"Expected v2 file ({v2Size} B) to be significantly smaller than v1 ({v1Size} B).");

            LittleBit2ModelBundle reloadedV2 = LittleBit2ModelBundle.LoadLb2m(tmpV2);
            Assert.Equal(cfg, reloadedV2.Config);
            Assert.Equal(LittleBit2EmbeddingFormat.Q8PerRow, reloadedV2.EmbeddingFormat);
            Assert.Equal(v2Bundle.EmbeddingPackedBytes, reloadedV2.EmbeddingPackedBytes);
            Assert.Equal(v2Bundle.TotalLinearPackedBytes, reloadedV2.TotalLinearPackedBytes);

            // End-to-end transformer forward parity vs FP16 v1 (both parallel LM-head path & lookup!)
            var runnerV1 = new LittleBit2QwenRunner(v1Bundle, vocab: null, maxSeqLen: 64);
            var runnerV2 = new LittleBit2QwenRunner(reloadedV2, vocab: null, maxSeqLen: 64);

            int[] prompt = [5, 19, 102, 777];
            float[] logitsV1 = new float[cfg.VocabSize];
            float[] logitsV2 = new float[cfg.VocabSize];

            for (int i = 0; i < prompt.Length; i++)
                runnerV1.ForwardToken(prompt[i], i, logitsV1, computeLogits: i == prompt.Length - 1);
            for (int i = 0; i < prompt.Length; i++)
                runnerV2.ForwardToken(prompt[i], i, logitsV2, computeLogits: i == prompt.Length - 1);

            double cos = ComputeCosine(logitsV1, logitsV2);
            Assert.True(cos >= 0.9999, $"Expected v2 Q8PerRow logit cosine >= 0.9999 vs FP16 v1, got {cos:F6}");

            var genV1 = runnerV1.GenerateGreedy(prompt, maxNewTokens: 6);
            var genV2 = runnerV2.GenerateGreedy(prompt, maxNewTokens: 6);
            Assert.Equal(genV1.Step0TopIds[0], genV2.Step0TopIds[0]);
        }
        finally
        {
            if (File.Exists(tmpV1)) File.Delete(tmpV1);
            if (File.Exists(tmpV2)) File.Delete(tmpV2);
        }
    }

    [Fact]
    public void Lb2mV2_RejectsUnsupportedEmbeddingFormatAndNonFiniteScales()
    {
        byte[] badHeader = new byte[LittleBit2ModelBundle.HeaderByteSize];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(badHeader.AsSpan(0, 4), LittleBit2ModelBundle.Lb2mMagic);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(badHeader.AsSpan(4, 4), LittleBit2ModelBundle.Lb2mVersionV2);
        System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(badHeader.AsSpan(52, 4), 99);
        using var ms = new MemoryStream(badHeader);
        Assert.Throws<InvalidDataException>(() => LittleBit2ModelBundle.ReadLb2m(ms));

        Assert.Throws<InvalidDataException>(() =>
            new LittleBit2QuantizedEmbeddings(2, 4, new sbyte[8], [Half.NaN, (Half)1.0f]));
        Assert.Throws<InvalidDataException>(() =>
            new LittleBit2QuantizedEmbeddings(2, 4, new sbyte[8], [(Half)(-0.5f), (Half)1.0f]));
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
