namespace Glacier.Quant.Tests.Calibration;

using System;
using System.IO;
using Glacier.Quant.Calibration;
using Glacier.Quant.Formats;
using Xunit;

public class TriAttentionCalibratorTests
{
    [Fact]
    public void Calibrate_ComputesQCenterAndMeanResultantLength_WithGqaAndPartialRope()
    {
        const int numTokens = 128;
        const int numLayers = 2;
        const int numKvHeads = 2;
        const int numQHeads = 4; // 2 Q heads per KV head
        const int headDim = 16;
        const int ropeDim = 8; // Partial RoPE (4 freq pairs) + 8 NoPE dims

        float[] qBatch = new float[numTokens * numLayers * numQHeads * headDim];
        var rng = new Random(42);

        for (int t = 0; t < numTokens; t++)
        {
            for (int l = 0; l < numLayers; l++)
            {
                for (int qh = 0; qh < numQHeads; qh++)
                {
                    int off = ((t * numLayers + l) * numQHeads + qh) * headDim;
                    // Freq 0: strongly concentrated around phase (1, 0) -> high R_f ~ 1.0
                    qBatch[off + 0] = 2.0f + (float)(rng.NextDouble() * 0.1 - 0.05);
                    qBatch[off + 4] = 0.02f * (float)(rng.NextDouble() - 0.5);

                    // Freq 1: uniformly rotating around unit circle -> low R_f ~ 0.0
                    double angle = 2.0 * Math.PI * t / numTokens;
                    qBatch[off + 1] = (float)Math.Cos(angle);
                    qBatch[off + 5] = (float)Math.Sin(angle);

                    // Freq 2 & 3: moderately concentrated
                    qBatch[off + 2] = 0.5f;
                    qBatch[off + 6] = 0.5f;
                    qBatch[off + 3] = -1.0f;
                    qBatch[off + 7] = 0.0f;

                    // NoPE dims (8..15) should be ignored by TriAttention
                    for (int d = ropeDim; d < headDim; d++)
                        qBatch[off + d] = 999.0f;
                }
            }
        }

        TriAttentionCalibrationResult result = TriAttentionCalibrator.Calibrate(
            qBatch, numTokens, numLayers, numKvHeads, numQHeads, headDim, ropeDim, TriAttentionRopeLayout.SplitHalf);

        Assert.Equal(numLayers, result.NumLayers);
        Assert.Equal(numKvHeads, result.NumKvHeads);
        Assert.Equal(numQHeads, result.NumQHeads);
        Assert.Equal(headDim, result.HeadDim);
        Assert.Equal(ropeDim, result.RopeDim);
        Assert.Equal(4, result.FreqCount);

        ReadOnlySpan<float> qc = result.GetQCenter(0, 1);
        ReadOnlySpan<float> rf = result.GetMeanResultantLength(0, 1);

        Assert.Equal(ropeDim, qc.Length);
        Assert.Equal(4, rf.Length);
        Assert.InRange(qc[0], 1.9f, 2.1f);
        Assert.InRange(rf[0], 0.99f, 1.0f);  // concentrated freq 0
        Assert.InRange(rf[1], 0.0f, 0.05f);  // uniform rotating freq 1
        Assert.InRange(rf[2], 0.999f, 1.0f); // constant phase freq 2
        Assert.InRange(rf[3], 0.999f, 1.0f); // constant phase freq 3
    }

    [Fact]
    public void SidecarBinary_GgufMetadata_AndJson_RoundtripExact()
    {
        const int numTokens = 16;
        const int numLayers = 2;
        const int numKvHeads = 2;
        const int numQHeads = 4;
        const int headDim = 8;
        const int ropeDim = 4;

        float[] qBatch = new float[numTokens * numLayers * numQHeads * headDim];
        var rng = new Random(123);
        for (int i = 0; i < qBatch.Length; i++)
            qBatch[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        TriAttentionCalibrationResult orig = TriAttentionCalibrator.Calibrate(
            qBatch, numTokens, numLayers, numKvHeads, numQHeads, headDim, ropeDim, TriAttentionRopeLayout.Interleaved);

        // 1. Binary GLTRIA01 roundtrip
        using var ms = new MemoryStream();
        orig.WriteSidecar(ms);
        Assert.Equal(
            TriAttentionCalibrationResult.BinaryHeaderBytes +
            (orig.QCenter.Length + orig.MeanResultantLength.Length) * sizeof(float),
            ms.Length);

        ms.Position = 0;
        TriAttentionCalibrationResult fromBin = TriAttentionCalibrationResult.ReadSidecar(ms);
        Assert.Equal(orig.NumLayers, fromBin.NumLayers);
        Assert.Equal(orig.NumKvHeads, fromBin.NumKvHeads);
        Assert.Equal(orig.NumQHeads, fromBin.NumQHeads);
        Assert.Equal(orig.HeadDim, fromBin.HeadDim);
        Assert.Equal(orig.RopeDim, fromBin.RopeDim);
        Assert.Equal(orig.QCenter, fromBin.QCenter);
        Assert.Equal(orig.MeanResultantLength, fromBin.MeanResultantLength);

        // 2. JSON roundtrip (NativeAOT-compatible)
        string json = orig.ToJson(indented: true);
        TriAttentionCalibrationResult fromJson = TriAttentionCalibrationResult.FromJson(json);
        Assert.Equal(orig.QCenter.Length, fromJson.QCenter.Length);
        for (int i = 0; i < orig.QCenter.Length; i++)
            Assert.True(MathF.Abs(orig.QCenter[i] - fromJson.QCenter[i]) < 1e-6f);
        for (int i = 0; i < orig.MeanResultantLength.Length; i++)
            Assert.True(MathF.Abs(orig.MeanResultantLength[i] - fromJson.MeanResultantLength[i]) < 1e-6f);

        // 3. GGUF KV metadata export
        string tmpGguf = Path.Combine(Path.GetTempPath(), $"tri_meta_{Guid.NewGuid():N}.gguf");
        try
        {
            orig.ExportGgufMetadataFile(tmpGguf);
            byte[] ggufBytes = File.ReadAllBytes(tmpGguf);
            Assert.True(ggufBytes.Length > 64);
            Assert.Equal((byte)'G', ggufBytes[0]);
            Assert.Equal((byte)'G', ggufBytes[1]);
            Assert.Equal((byte)'U', ggufBytes[2]);
            Assert.Equal((byte)'F', ggufBytes[3]);

            var meta = orig.ToGgufMetadata();
            Assert.Equal(1u, meta["triattention.version"]);
            Assert.Equal((uint)ropeDim, meta["triattention.rope_dim"]);
            Assert.Equal(orig.QCenter, (float[])meta["triattention.q_center"]);
            Assert.Equal(orig.MeanResultantLength, (float[])meta["triattention.r_freq"]);
        }
        finally
        {
            if (File.Exists(tmpGguf)) File.Delete(tmpGguf);
        }
    }

    [Fact]
    public void ScoreKey_MatchesTrueAttentionRanking_OnConcentratedQueries()
    {
        const int ropeDim = 8;
        const int numTokens = 32;
        float[] qBatch = new float[numTokens * 1 * 1 * ropeDim];
        for (int t = 0; t < numTokens; t++)
        {
            int off = t * ropeDim;
            qBatch[off + 0] = 3.0f;
            qBatch[off + 4] = 0.0f;
            qBatch[off + 1] = 2.0f;
            qBatch[off + 5] = 1.0f;
        }

        var cal = TriAttentionCalibrator.Calibrate(qBatch, numTokens, 1, 1, 1, ropeDim, ropeDim);
        float[] invFreq = TriAttentionCalibrator.BuildRopeInverseFrequencies(ropeDim);
        ReadOnlySpan<float> qc = cal.GetQCenter(0, 0);
        ReadOnlySpan<float> rf = cal.GetMeanResultantLength(0, 0);

        float[] alignedKey = [1.0f, 1.0f, 0, 0, 0.0f, 0.5f, 0, 0];
        float[] opposedKey = [-1.0f, -1.0f, 0, 0, 0.0f, -0.5f, 0, 0];

        float sAligned = TriAttentionCalibrator.ScoreKey(qc, rf, invFreq, alignedKey, delta: 0);
        float sOpposed = TriAttentionCalibrator.ScoreKey(qc, rf, invFreq, opposedKey, delta: 0);
        Assert.True(sAligned > sOpposed + 5.0f, $"Aligned={sAligned} should strongly exceed opposed={sOpposed}");
    }
}
