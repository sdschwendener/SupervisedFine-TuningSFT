# Supervised fine-tuning (SFT) in Rust

`rust-sft` is a Rust CLI for fine-tuning local language models with
[Candle](https://github.com/huggingface/candle). Train on examples, evaluate
on held-out data, and generate text with the resulting model.

## How it works

Each line of a UTF-8 JSONL file pairs a prompt with its expected completion.

```json
{"prompt":"2+2=","completion":"4"}
```

The prompt provides context. The trainer computes loss only on the completion
and end-of-sequence token, then uses AdamW to make those tokens more likely.

- **Full fine-tuning** updates the model weights directly and is the default.
- **Low-rank adaptation (LoRA)** freezes the base weights and trains small matrices in
  selected layers. Save the adapter separately or merge it into the model.

## Try it on CPU

Install Rust with [rustup](https://rustup.rs/), then run this demo from the
repository root. It trains a tiny Transformer from scratch on
[three arithmetic examples](examples/arithmetic.jsonl) without downloading a model.

```sh
run=$(mktemp -d)
cargo run --locked -- init --output "$run/base.safetensors"
cargo run --locked -- train --base "$run/base.safetensors" \
  --data examples/arithmetic.jsonl --epochs 100 --learning-rate 0.003 \
  --output "$run/trained.safetensors"
cargo run --locked -- generate --model "$run/trained.safetensors" --prompt '2+2='
```

The expected output is `4`, one of the answers in the training data.

## Fine-tune a pretrained model

Place a Hugging Face checkpoint in `./base-model`. The directory needs
`config.json`, `tokenizer.json`, and `model.safetensors` or indexed shards.
Prepare `train.jsonl` and a separate `valid.jsonl` in the format above.
For chat models, apply the model's chat template to your prompts first.

```sh
cargo run --locked -- hf train --model ./base-model --data train.jsonl \
  --eval-data valid.jsonl --lora-rank 8 --adapter-only --output ./adapter
cargo run --locked -- hf generate --model ./base-model --adapter ./adapter \
  --prompt '2+2='
cargo run --locked -- hf merge --model ./base-model --adapter ./adapter \
  --output ./merged
```

The trainer reports validation loss before and after training. Lower loss means
the model assigns higher probability to the expected tokens on average.

- For **full fine-tuning**, omit both `--lora-rank` and `--adapter-only`.
- Use new output directories and reload adapters with the original base checkpoint.
- To **resume training**, save state at epoch boundaries with `--checkpoint state.safetensors`.
  Restart with `--resume-from state.safetensors` and the same data and settings.
  `--epochs` includes completed epochs.

Run `cargo run --locked -- hf train --help` for all training options.

## Model compatibility

| Input | Supported text architectures |
| --- | --- |
| Safetensors | Llama, Mistral, Mixtral, Phi-3, Gemma 1 and 2, Qwen2, dense Qwen3 and Qwen3.5, DeepSeek V3 and V3.2, Kimi K2 and Kimi Linear |
| GGUF | Llama, Mistral, Mixtral, Phi-3, Gemma 1 and 2, Qwen2 and dense Qwen3 |

For GGUF, add `--gguf ./base.gguf` and point `--model` at the matching Hugging
Face config and tokenizer. Quantized weights expand in memory before training.
Use `hf export-gguf` with llama.cpp's converter to export a merged model.

Tests cover small checkpoints on CPU in FP32. CUDA and 9B-scale training
remain unverified.

<details>
<summary>Run the tests</summary>

Run `cargo test --locked` for the standard suite. To also compare logits and
gradients against Transformers, use CPU PyTorch, Transformers 5.27.0 and gguf 0.19.0.

```sh
export SFT_REFERENCE_DIR="$(mktemp -d)"
HF_HUB_OFFLINE=1 python tests/reference_models.py "$SFT_REFERENCE_DIR"
cargo test --locked transformers_parity_and_lora -- --ignored
```

</details>
