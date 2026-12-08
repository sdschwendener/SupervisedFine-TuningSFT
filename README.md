# Rust supervised fine-tuning

A small CPU reference implementation of completion-only supervised fine-tuning
for a causal Transformer. It uses Candle, byte tokens, two decoder blocks, four
attention heads, and a 128-token context.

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
examples. For fine-tuning, supply a previously trained checkpoint from this
implementation with `--base`. The checkpoint architecture and tokenizer are
specific to this project. Importing external pretrained checkpoints and running
on accelerators are outside the scope of this initial CPU implementation.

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
