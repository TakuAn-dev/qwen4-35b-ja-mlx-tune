# Qwen4-35B-A3B-ja-oQ4e-mtp-v3

日本語出力の品質（中国語・簡体字・ハングル・不自然な英語の混入抑止）をチューニングした
**Qwen4-35B-A3B** の MLX 融合済みモデル＋LoRAアダプタ公開用リポジトリです。

> **Hugging Face モデル**: https://huggingface.co/nihongo-mlx-TiRO/Qwen4-35B-A3B-Japanese-MLX-oQ4e-mtp

## 概要 / Overview

**日本語**: 本モデルは、`mlx-community/Qwen4-35B-A3B-oQ4e-mtp` をベースに QLoRA
チューニングした日本語特化モデルです。v3 では `num_layers=36`（全層）、`rank=16`、
1,558件の厳密フィルタ済み日本語 SFT データで学習した `iter=100` アダプタを使用し、
**`linear_attn`（GatedDeltaNet 再帰状態）は凍結**して 10万トークン超の長文安定性を
維持しています。融合には Surgical Fuse を用い、元の Qwen4 の丁寧で詳しい回答スタイルを
損なわない `scale=12.0` を採用しました。

**English**: A Japanese-output-quality tuned variant of Qwen4-35B-A3B, built with
QLoRA on top of `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`. v3 uses an iter=100 adapter
trained on 1,558 strictly filtered Japanese SFT pairs (`num_layers=36`, `rank=16`),
with **`linear_attn` fully frozen** to preserve 100K+ token long-context stability.
Fusion uses Surgical Fuse at `scale=12.0` to preserve the original model's polite,
detailed answering style.

## Surgical Fuse ワークフロー（`scripts/surgical_fuse_oq4e.py`）

`mlx-community/Qwen4-35B-A3B-oQ4e-mtp` の無加工チェックポイント上に、
LoRA アダプタと clean nozh パッチを外科的に融合します：

1. ベースチェックポイント（`base_oq4e_tok`）から各 shard を読み込む
2. `language_model.*` プレフィックスの LoRA ターゲットのみ、対応する shard を
   デ量子化 → `scale * (lora_a @ lora_b)^T` を加算 → 元の bits / group_size で
   再量子化（Vision / MTP / n-gram テーブルは一切変更しない）
3. `lm_head` に clean nozh パッチを適用（最終 `tokenizer.json` に合わせて
   29,386 個の非JIS漢字・ハングル・簡体字・中国語機能語トークンをゼロ化。
   日本語常用漢字は完全保持）
4. 変更のなかった shard はハードリンクで再利用し、キー・形状・dtype を 100% 保持

```bash
# 環境変数または CLI 引数でパスを指定
export QWEN4_JA_TUNE_ROOT=/path/to/qwen4-ja-tune
python scripts/surgical_fuse_oq4e.py \
  --base-dir "$QWEN4_JA_TUNE_ROOT/base_oq4e_tok" \
  --adapter-dir "$QWEN4_JA_TUNE_ROOT/adapters/qwen4-ja-v3-iter100" \
  --out-dir "$QWEN4_JA_TUNE_ROOT/fused/Qwen4-35B-A3B-ja-oQ4e-mtp-v3" \
  --scale 12.0
```

## scale のトレードオフ / Scale trade-off

| scale | 特徴 |
|---|---|
| **12.0（本モデル）** | 元の Qwen4 の丁寧で詳しい回答スタイルを維持。長文説明・解説で好都合 |
| 32.0 | より簡潔な回答寄り。英語混入をさらに抑止できるが、回答の詳しさは落ちる |

用途に応じて `--scale` を変更して再融合できます。

## 厳密ベンチマーク / Strict benchmark

26問の日本語プロンプト（中国語トリガー / 英語トリガー / 技術 / エージェント / 日常）
に対する最終出力スキャン（`max_tokens=2048`）。検出項目: 非JIS X 0213漢字（簡体字等）、
ハングル、中国語専用語、不自然な英語句・ discourse 語。

| 指標 | 結果 |
|---|---|
| 有効回答 | **26 / 26**（空回答 0） |
| 中国語・簡体字・ハングル混入 | **0 / 26**（0%） |
| 英語検知 | 13 / 26 |

※ 英語検知の大半は技術用語・固有名詞・正当な引用であり、不自然な英語の混入は
   4〜5 件程度です。検出器は厳しめに設定しているため、表の数字は
   「検知」であって「品質劣化」を意味するものではありません。
   再現は `scripts/eval_leakage.py` で行えます。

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
    "model": "local/Qwen4-35B-A3B-ja-oQ4e-mtp-v3",
    "messages": [{"role": "user", "content": "日本語で自己紹介して"}],
    "max_tokens": 512,
    "temperature": 0.6
  }'
```

### mlx-lm

```bash
mlx_lm.generate \
  --model /path/to/Qwen4-35B-A3B-ja-oQ4e-mtp-v3 \
  --prompt "日本語で自己紹介して" \
  --max-tokens 512 \
  --temp 0.6 \
  --top-k 20 --min-p 0.05
```

LoRAアダプタ単体を再利用する場合（ベースは `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`）:

```bash
mlx_lm.generate --model mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --adapter-path adapters/qwen4-ja-v3-iter100 --prompt "..."
```

## リポジトリ構成 / Repository layout

```
├── LICENSE                        # Apache 2.0
├── README.md                      # 本ファイル
├── scripts/
│   ├── surgical_fuse_oq4e.py      # Surgical Fuse（LoRA融合＋clean nozh パッチ）
│   ├── eval_leakage.py            # 26問厳密リークベンチマーク（OpenAI互換エンドポイント向け）
│   ├── lora_config_v3.yaml        # QLoRA v3 設定（全層・rank16・linear_attn 凍結）
│   ├── build_v3_dataset.py        # v3 SFT データセット構築（厳密フィルタ）
│   ├── lora_config_v2.yaml        # （参考）QLoRA v2 設定
│   ├── build_sft_dataset.py       # （参考）v2 SFT データセット構築
│   └── patch_mlx_lm_head_nozh.py  # （参考）lm_head ゼロ化パッチ単体
└── adapters/
    └── qwen4-ja-v3-iter100/       # LoRA アダプタ単体（rank 16・全36層）
        ├── adapter_config.json
        └── adapters.safetensors
```

## クレジット / Credits

- ベースモデル / Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- 量子化ベース / Quantized base: [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp)
- 評価スクリプトは ja-patch 系のリファレンスロジック（JIS X 0213 / 簡体字判定）を流用しています。

## ライセンス / License

Apache License 2.0 — 詳細は [LICENSE](LICENSE) を参照。
ベースモデルのライセンス（Qwen_license 等）は上流リポジトリの条件に従ってください。