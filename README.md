# Rust supervised fine-tuning

A Rust and Candle trainer for completion-only supervised fine-tuning with
optional LoRA. The `hf` commands train supported local Hugging Face checkpoints
and GGUF weights. The standalone example uses a two-block causal Transformer,
byte tokens, and a 128-token context.

## Run locally

With rustup installed, Cargo uses the toolchain pinned in `rust-toolchain.toml`:

```sh
cargo test --locked
cargo run --locked -- init --output /tmp/sft-base.safetensors
cargo run --locked -- train --base /tmp/sft-base.safetensors \
  --data examples/arithmetic.jsonl --epochs 100 --learning-rate 0.003 --output /tmp/sft-full.safetensors
cargo run --locked -- train --base /tmp/sft-base.safetensors \
  --data examples/arithmetic.jsonl --epochs 100 --learning-rate 0.003 \
  --lora-rank 4 --output /tmp/sft-lora.safetensors
cargo run --locked -- generate --model /tmp/sft-full.safetensors --prompt '2+2='
cargo run --locked -- generate --model /tmp/sft-lora.safetensors --prompt '2+2='
```

The example starts from random weights to demonstrate the pipeline on a few
examples. To continue training the standalone model, pass its checkpoint with
`--base`. For external pretrained checkpoints, use the [Hugging Face commands](#local-hugging-face-checkpoints).

## Training data and modes

Supply a UTF-8 JSONL file with one prompt and completion per line:

```json
{"prompt":"2+2=","completion":"4"}
```

Include any desired separators in the prompt or completion strings. The combined
strings must fit in 127 bytes. Training minimizes next-token cross-entropy on the
completion bytes and end-of-sequence token. Prompt bytes provide context and are
excluded from the loss.

By default AdamW updates all model parameters. With `--lora-rank`, it updates
only low-rank adapters on the attention, feed-forward, and output projections.
`--lora-alpha` defaults to the rank. The output checkpoint merges the adapter
updates into the base weights so generation and later fine-tuning use the same
checkpoint format in both modes.

## Local Hugging Face checkpoints

The `hf` commands accept a local directory containing `config.json`,
`tokenizer.json`, and either `model.safetensors` or
`model.safetensors.index.json` with its shards. Supply a checkpoint obtained
through your normal Hugging Face access. The CLI reads local files.

```sh
cargo run --locked -- hf train --model ./base-model --data train.jsonl \
  --eval-data held-out.jsonl --lora-rank 8 --adapter-only --output ./adapter
cargo run --locked -- hf evaluate --model ./base-model --adapter ./adapter \
  --data held-out.jsonl
cargo run --locked -- hf generate --model ./base-model --adapter ./adapter \
  --prompt 'Your formatted prompt'
cargo run --locked -- hf merge --model ./base-model --adapter ./adapter \
  --output ./merged
```

Omit `--adapter-only` to save a merged model directly after training, or omit
`--lora-rank` to update all parameters. Output directories must be new. Reload
adapters against the exact checkpoint used for training. The adapter format is
plain PEFT LoRA. Merging inside the Rust CLI is covered by the tests.

Use the same prompt format for training and generation. Render instruction/chat
templates before passing text to the CLI. Prompt and completion are tokenized
separately to keep the inference prefix identical to the training prefix. EOS
comes from the model's generation config or model config. Use `--eos-token-id`
to select a different terminator, and `--add-bos` when the checkpoint expects a
BOS token. Examples exceeding `--max-length` are rejected with their line
number. The default is 512 tokens.

| Configuration | Implemented coverage |
| --- | --- |
| Llama | Dense decoder, grouped-query attention, default, linear, and Llama 3 RoPE |
| Mistral | Dense decoder including a uniform sliding window |
| Qwen2 and dense Qwen3 | Qwen2 projection biases and dense Qwen3 query/key normalization |
| Gemma 1 | Offset RMS norm, embedding scale, GELU |
| Gemma 2 | Alternating local and global causal attention, query scaling, attention and output soft caps, and post-sublayer normalization |
| Phi-3 | Packed attention and MLP projections, short- and long-context LongRoPE tables, and legacy `su`/`yarn` spellings |
| Dense Qwen3.5 text | Gated delta rule, causal depthwise convolution, grouped value heads, partial rotary embeddings, gated full attention. Accepts the text-only checkpoint or the text decoder inside the multimodal checkpoint. |
| DeepSeek V3 and MoonshotAI Kimi K2 text | Multi-head latent attention, direct or compressed queries, grouped sigmoid routing with correction bias, routed and shared experts, and YaRN. Accepts floating-point or block-scaled E4M3 FP8 Safetensors with floating-point inverse scales. |
| DeepSeek V3.2 | Learned causal top-k token selection over multi-head latent attention. The discrete indexer stays frozen during SFT. |
| Kimi Linear | Per-channel delta recurrence, sigmoid output gating, latent attention without rotary positions, and configurable dense/expert layer schedules |
| Mixtral | Grouped-query attention, optional sliding window, top-k softmax routing, and per-expert SwiGLU projections. |

The Qwen3.5 implementation trains on text. The V3 and K2 backends cover the
MLA decoder with the sigmoid group-limited router. V3.2 applies a learned
top-k mask with dense Candle attention operations. Memory use for attention
therefore grows quadratically with sequence length. FP8 weights are expanded before training.
Routing uses discrete expert selection and differentiable mixture weights.
The training objective is completion cross-entropy.

CPU FP32 is the tested path. A CUDA build is available via
`cargo run --locked --features cuda -- hf … --device cuda --dtype bf16`
with a CUDA toolkit and compatible GPU. GPU execution and 9B-scale training
remain unverified. This implementation uses one example per optimizer step and
an unfused backward pass. Sequence length, model size, and available memory limit training.

### GGUF export

Install the dependencies for your llama.cpp checkout's
`convert_hf_to_gguf.py`. Convert a merged Hugging Face checkpoint to F16 GGUF:

```sh
cargo run --locked -- hf export-gguf --model ./merged \
  --converter /path/to/llama.cpp/convert_hf_to_gguf.py --output ./model.gguf
```

Conversion requires architecture and tokenizer support in that version of
llama.cpp. For quantized deployment, run llama.cpp's quantizer on the exported
GGUF.

### Training with GGUF weights

Pass a single GGUF file and the matching Hugging Face config and tokenizer
directory. The directory can contain only metadata. The importer handles the
llama.cpp Llama/Mistral, Mixtral, Qwen2, dense Qwen3, Gemma 2, and Phi-3 layouts. It expands
weights into the chosen training dtype, restores query/key row ordering where
required, and separates packed Mixtral experts. Plan memory for expanded
weights and activations. The importer reverses Gemma 2's RMSNorm offset and
accepts Phi-3 packed or split QKV projections. Phi-3 LongRoPE factor tensors,
when present, must match the Hugging Face configuration. Supply the same GGUF
file when reloading an adapter.

```sh
cargo run --locked -- hf train --model ./metadata --gguf ./base.gguf \
  --data train.jsonl --lora-rank 4 --adapter-only --output ./adapter
cargo run --locked -- hf evaluate --model ./metadata --gguf ./base.gguf \
  --adapter ./adapter --data held-out.jsonl
```

### Reproduce the architecture checks

The optional reference suite creates small randomly initialized checkpoints,
computes logits and embedding gradients in Transformers, and compares them
with Candle. It trains rank-4 adapters for 12 steps and checks merged
predictions against the live adapters. Cases include the Qwen3.5 text
decoder in both checkpoint layouts, V3, the V3-based K2 configuration,
Mixtral, sharded FP8 V3 with YaRN, Kimi Linear, DeepSeek V3.2, Gemma 2,
and Phi-3 LongRoPE. Mixtral, Gemma 2, and Phi-3 also have Q8_0 GGUF tests.
V3.2 uses a two-token index budget on
seven-token examples. The Phi-3 check crosses its original context boundary
and verifies the short table again on a subsequent forward pass.

With CPU PyTorch, Transformers 5.27.0 and gguf 0.19.0 available to Python:

```sh
export SFT_REFERENCE_DIR="$(mktemp -d)"
HF_HUB_OFFLINE=1 python tests/reference_models.py "$SFT_REFERENCE_DIR"
cargo test --locked transformers_parity_and_lora -- --ignored --nocapture
```
