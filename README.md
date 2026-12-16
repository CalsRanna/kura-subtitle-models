# kura-subtitle-models

供 [Kura](https://github.com/CalsRanna) 离线日文听译字幕功能使用的 **OPUS-MT ja→zh** 裁剪量化 ONNX 模型分发仓库。

基于 [Helsinki-NLP/opus-mt-ja-zh](https://huggingface.co/Helsinki-NLP/opus-mt-ja-zh)（MarianMT）导出并优化，原模型及本仓库产物均采用 [CC-BY-4.0](LICENSE) 许可（见 [NOTICE.md](NOTICE.md)）。

## 下载

文件通过 GitHub Releases 托管（不放在 git 历史中）：

| 文件 | 大小 | 说明 |
| --- | ---: | --- |
| [`encoder_model.onnx`](https://github.com/CalsRanna/kura-subtitle-models/releases/download/v1/encoder_model.onnx) | 52,721,418 B | 编码器，动态 int8 量化 |
| [`decoder_model.onnx`](https://github.com/CalsRanna/kura-subtitle-models/releases/download/v1/decoder_model.onnx) | 92,841,311 B | 解码器，动态 int8 量化，仅输出末位 logits |
| [`source.spm`](https://github.com/CalsRanna/kura-subtitle-models/releases/download/v1/source.spm) | 1,312,134 B | 源语言（日文）SentencePiece 分词模型 |
| [`target.spm`](https://github.com/CalsRanna/kura-subtitle-models/releases/download/v1/target.spm) | 1,312,134 B | 目标语言（中文）SentencePiece 分词模型 |

文件夹 `encoder_model.onnx` + `decoder_model.onnx` 合计约 **138.5 MB**（未量化导出约 577 MB）。

校验和见 [SHA256SUMS](SHA256SUMS)：

```text
401b48788854bf4646fb26783b721ce25531b2330bee9f69bb7d9617dcdc50ec  encoder_model.onnx
b8782e4b9b07192476f38b2328d840bf2ff97bd252e8e007bae8c383db7ca537  decoder_model.onnx
25103859c8bbbe317e69b07551c55c53dc7943eebf078c56fbf5bc7f96d63289  source.spm
fe81460cde65383464718c26789ff8c5d818719c3f2c2c3cd36f42532579c56e  target.spm
```

```bash
curl -L -O https://github.com/CalsRanna/kura-subtitle-models/releases/download/v1/encoder_model.onnx
curl -L -O https://github.com/CalsRanna/kura-subtitle-models/releases/download/v1/decoder_model.onnx
```

## 模型规格

- 来源：`Helsinki-NLP/opus-mt-ja-zh`（MarianMT，ja→zh）
- 导出：`optimum-cli export onnx --task translation --opset 17`
- 裁剪：在 `decoder_model.onnx` 的 logits 输出前插入 `Gather(axis=1, indices=[-1])` 并把图输出替换为末位 logits，因此每步解码只输出 `[batch, 1, 65001]` 而非完整序列，大幅减少读取开销。
- 量化：`onnxruntime.quantization.quantize_dynamic(..., weight_type=QUInt8)` 动态 int8 量化。
- 分词：SentencePiece **BPE**（模型类型 BPE，非 Unigram），词表大小 65001；`pad/decoder_start = 65000`，`eos = 0`，`unk = 1`。
- 推荐解码：贪心解码（argmax），源序列上限 112 token，最多生成 64 token，遇 EOS 停止。

图输入/输出名（ONNX Runtime）：

- `encoder_model.onnx`
  - 输入：`input_ids: int64 [batch, seq]`、`attention_mask: int64 [batch, seq]`
  - 输出：`last_hidden_state: float32 [batch, seq, 512]`
- `decoder_model.onnx`
  - 输入：`input_ids: int64 [batch, seq]`、`encoder_attention_mask: int64 [batch, enc_seq]`、`encoder_hidden_states: float32 [batch, enc_seq, 512]`
  - 输出：`logits: float32 [batch, 1, 65001]`

## 复现导出步骤

```bash
# 1. 获取原始模型（Helsinki-NLP/opus-mt-ja-zh 或其镜像）
# 2. 导出 ONNX
optimum-cli export onnx --model opus-mt-ja-zh --task translation --opset 17 opus-mt-ja-zh-onnx

# 3. 用 onnx 修改 decoder_model.onnx，在 logits 前插入 Gather(axis=1, indices=[-1]) 并替换输出
# 4. int8 动态量化
python - <<'PY'
from onnxruntime.quantization import quantize_dynamic, QuantType
for name in ("encoder_model.onnx", "decoder_model.onnx"):
    quantize_dynamic(f"opus-mt-ja-zh-onnx/{name}", f"out/{name}", weight_type=QuantType.QUInt8)
PY
```

## 许可

原始翻译模型来自 Helsinki-NLP / OPUS-MT，采用 CC-BY-4.0。再分发或使用请保留 [NOTICE.md](NOTICE.md) 中的署名信息。
