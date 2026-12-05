# Qwen4-35B-A3B-ja-oQ4e-mtp-v2

日本語出力の品質（中国語・不自然な英語の混入抑止）をチューニングした
**Qwen4-35B-A3B** の MLX 融合済みモデル＋LoRAアダプタ公開用リポジトリです。

> **Hugging Face モデル**: `https://huggingface.co/nihongo-mlx-TiRO/Qwen4-35B-A3B-Japanese-MLX-oQ4e-mtp`
> （プレースホルダー — 実際のアップロード後に確定します）

## 概要 / Overview

**日本語**: 本モデルは、Qwen4-35B-A3B を MLX 4-bit 量子化ベース
（`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`）上で QLoRA チューニングし、
日本語応答に紛れ込みがちな中国語語彙・簡体字・不自然な英語 discourse marker を
抑止するために作りました。LoRA は full attention (`self_attn`) と
shared expert MLP のみ適応させ、**`linear_attn`（GatedDeltaNet 再帰状態）は
一切凍結**しています。これにより 100K トークン級long-context エージェント
セッションでの安定性（反復ループなし）を維持しています。

**English**: A Japanese-output-quality tuned variant of Qwen4-35B-A3B, built with
MLX 4-bit QLoRA on top of `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`. The tuning
targets leakage of Chinese vocabulary / simplified characters / unnatural English
discourse markers into Japanese responses. LoRA adapts **only** full-attention
(`self_attn`) and `mlp.shared_expert` layers; the **`linear_attn` (GatedDeltaNet
recurrent state) is fully frozen**, preserving stability for 100K+ token
long-context agentic sessions (no repetition loops).

## クレジット / Credits

- ベースモデル / Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- 量子化ベース / Quantized base: [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp)
- 評価スクリプトは ja-patch 系のリファレンスロジック（JIS X 0213 / 簡体字判定）を流用しています。

## なぜ `linear_attn` を凍結したか / Why `linear_attn` is frozen

Qwen4 MoE は `linear_attn`（GatedDeltaNet）層を持ち、再帰状態が long-context
の挙動を直接支配します。この層を LoRA で適応させると、長文コンテキストの
エージェント運用で**反復ループ・文脈崩壊**が観測されたため、v2 では
full attention と shared expert MLP に的を絞りました。短contextの日本語品質改善と
長context安定性を両立させるための設計判断です。

The GatedDeltaNet recurrent layers directly govern long-context behavior.
Adapting them with LoRA was observed to cause repetition loops and context
degradation in long agentic sessions, so v2 restricts adaptation to full
attention + shared expert MLP only.

## ベンチマーク / Benchmark

26問の日本語プロンプト（中国語トリガー / 英語トリガー / 技術 / エージェント / 日常）
に対する最終出力スキャン。検出項目: 非JIS X 0213漢字（簡体字等）、ハングル、
中国語専用語、不自然な英語句・ discourse 語。

| Stage | 中国語混入 | 英語混入 | クリーン率 |
|---|---|---|---|
| ベースライン（元モデル・GGUF UD-Q4_K_XL） | 6/26 | 6/26 | 57.7% |
| ＋ja LoRA v1（4bitテキストベース） | 7/26 | 4/26 | 65.4% |
| ＋lm_head 禁止トークン行ゼロ化 | 1/26 | 6/26 | 76.9% |
| **本モデル（oQ4e-mtp フュージョン v2）** | **3/26** | **3/26** | **76.9%** |

※ 残存する「混入」は翻訳タスクでの正当な英語引用（固有名詞を含む）など、
   検出器の偽陽性を一部含みます。詳細は `scripts/eval_leakage.py` で再現できます。

## 推奨サンプリング / Recommended sampling

```
top_k = 20
min_p = 0.05
presence_penalty = 0.5
```

## 実行例 / Usage

### Splash（OpenAI 互換ローカル推論サーバー）

モデルディレクトリを Splash に読み込ませた後:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local/Qwen4-35B-A3B-ja-oQ4e-mtp-v2",
    "messages": [{"role": "user", "content": "日本語で自己紹介して"}],
    "max_tokens": 512,
    "temperature": 0.6
  }'
```

### mlx-lm

```bash
mlx_lm.generate \
  --model /path/to/Qwen4-35B-A3B-ja-oQ4e-mtp-v2 \
  --prompt "日本語で自己紹介して" \
  --max-tokens 512 \
  --temp 0.6 \
  --top-k 20 --min-p 0.05
```

LoRAアダプタ単体を再利用する場合（ベースは `mlx-community/Qwen4-35B-A3B-4bit-text`）:

```bash
mlx_lm.generate --model mlx-community/Qwen4-35B-A3B-4bit-text \
  --adapter-path adapters/qwen4-ja-v2 --prompt "..." 
```

## リポジトリ構成 / Repository layout

```
├── LICENSE                        # Apache 2.0
├── README.md                      # 本ファイル
├── scripts/
│   ├── eval_leakage.py            # 26問リークベンチマーク（OpenAI互換エンドポイント向け）
│   ├── patch_mlx_lm_head_nozh.py  # lm_head 禁止トークン行ゼロ化パッチ
│   ├── lora_config_v2.yaml        # QLoRA v2 設定（linear_attn 凍結）
│   └── build_sft_dataset.py       # SFT データセット構築
└── adapters/
    └── qwen4-ja-v2/               # LoRA アダプタ単体（rank 8）
        ├── adapter_config.json
        └── adapters.safetensors
```

## ライセンス / License

Apache License 2.0 — 詳細は [LICENSE](LICENSE) を参照。
ベースモデルのライセンス（Qwen_license 等）は上流リポジトリの条件に従ってください。