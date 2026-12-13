mod hf;
mod hf_model;
mod model;

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::{loss, AdamW, Optimizer, VarBuilder, VarMap};
use clap::{Parser, Subcommand};
use model::{Model, BOS, CONTEXT, EOS, WIDTH};
use serde::Deserialize;

#[derive(Parser)]
#[command(about = "Rust implementation of supervised causal language model fine-tuning")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Train, evaluate or generate with a local Hugging Face model.
    #[command(subcommand)]
    Hf(hf::Command),
    /// Create a randomly initialized base checkpoint.
    Init {
        #[arg(long)]
        output: PathBuf,
    },
    /// Fine-tune a base checkpoint and save a standalone checkpoint.
    Train {
        #[arg(long)]
        base: PathBuf,
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 10)]
        epochs: usize,
        #[arg(long, default_value_t = 0.001)]
        learning_rate: f64,
        /// Enable LoRA with this rank. By default all weights are trained.
        #[arg(long)]
        lora_rank: Option<usize>,
        #[arg(long, requires = "lora_rank")]
        lora_alpha: Option<f64>,
    },
    /// Generate a completion by greedy decoding.
    Generate {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        max_new_tokens: usize,
    },
}

#[derive(Deserialize)]
struct Example {
    prompt: String,
    completion: String,
}

#[derive(Hash)]
struct Sequence {
    inputs: Vec<u32>,
    targets: Vec<u32>,
    completion_start: usize,
}

fn encode(example: Example) -> Result<Sequence> {
    ensure!(
        !example.completion.is_empty(),
        "completion must contain at least one byte"
    );
    let mut inputs = prompt_tokens(&example.prompt);
    let completion_start = inputs.len() - 1;
    inputs.extend(example.completion.bytes().map(u32::from));
    ensure!(
        inputs.len() <= CONTEXT,
        "prompt and completion together must fit in {} bytes",
        CONTEXT - 1
    );
    let mut targets: Vec<_> = inputs[completion_start + 1..].to_vec();
    targets.push(EOS);
    Ok(Sequence {
        inputs,
        targets,
        completion_start,
    })
}

fn prompt_tokens(prompt: &str) -> Vec<u32> {
    std::iter::once(BOS)
        .chain(prompt.bytes().map(u32::from))
        .collect()
}

fn read_data(path: &Path) -> Result<Vec<Sequence>> {
    read_data_with(path, encode)
}

fn read_data_with(
    path: &Path,
    encode: impl Fn(Example) -> Result<Sequence>,
) -> Result<Vec<Sequence>> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut examples = Vec::new();
    for (index, line) in BufReader::new(file).lines().enumerate() {
        let line = line?;
        if !line.trim().is_empty() {
            let example = (|| encode(serde_json::from_str(&line)?))()
                .with_context(|| format!("{} line {}", path.display(), index + 1))?;
            examples.push(example);
        }
    }
    ensure!(
        !examples.is_empty(),
        "dataset must contain at least one example"
    );
    Ok(examples)
}

fn build(base: &VarMap, adapter: Option<&VarMap>, rank: usize, alpha: f64) -> Result<Model> {
    let builder = |map| VarBuilder::from_varmap(map, DType::F32, &Device::Cpu);
    let weights = if adapter.is_some() {
        let tensors = base
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(name, value)| (name.clone(), value.detach()))
            .collect();
        VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu)
    } else {
        builder(base)
    };
    Ok(Model::new(weights, adapter.map(builder), rank, alpha)?)
}

fn save_checkpoint(base: &VarMap, adapter: &VarMap, scale: f64, path: &Path) -> Result<()> {
    let mut weights: HashMap<_, _> = base
        .data()
        .lock()
        .unwrap()
        .iter()
        .map(|(name, value)| (name.clone(), value.as_tensor().clone()))
        .collect();
    let adapters = adapter.data().lock().unwrap();
    for (name, a) in adapters.iter() {
        if let Some(projection) = name.strip_suffix(".a.weight") {
            let base_name = format!("{projection}.weight");
            let b = &adapters[&format!("{projection}.b.weight")];
            let merged = (&weights[&base_name] + (b.matmul(a)? * scale)?)?;
            weights.insert(base_name, merged);
        }
    }
    Ok(candle_core::safetensors::save(&weights, path)?)
}

fn sequence_loss(model: &Model, sequence: &Sequence) -> Result<Tensor> {
    let logits = model.forward(&sequence.inputs)?;
    let logits = logits.narrow(0, sequence.completion_start, sequence.targets.len())?;
    completion_loss(&logits, &sequence.targets)
}

fn completion_loss(logits: &Tensor, targets: &[u32]) -> Result<Tensor> {
    Ok(loss::cross_entropy(
        logits,
        &Tensor::new(targets, logits.device())?,
    )?)
}

fn run(command: Command) -> Result<()> {
    match command {
        Command::Hf(command) => hf::run(command)?,
        Command::Init { output } => {
            let base = VarMap::new();
            build(&base, None, 0, 0.)?;
            base.save(output)?;
        }
        Command::Train {
            base: input,
            data,
            output,
            epochs,
            learning_rate,
            lora_rank,
            lora_alpha,
        } => {
            ensure!(epochs > 0, "epochs must be positive");
            ensure!(
                learning_rate.is_finite() && learning_rate > 0.,
                "learning rate must be positive and finite"
            );
            let rank = lora_rank.unwrap_or(0);
            if lora_rank.is_some() {
                ensure!(
                    (1..=WIDTH).contains(&rank),
                    "LoRA rank must be in 1..={WIDTH}"
                );
            }
            let alpha = lora_alpha.unwrap_or(rank as f64);
            if lora_rank.is_some() {
                ensure!(
                    alpha.is_finite() && alpha > 0.,
                    "LoRA alpha must be positive and finite"
                );
            }
            let examples = read_data(&data)?;
            let mut base = VarMap::new();
            let adapter = VarMap::new();
            let mut model = build(&base, None, 0, 0.)?;
            base.load(&input)
                .with_context(|| format!("load {}", input.display()))?;
            if lora_rank.is_some() {
                model = build(&base, Some(&adapter), rank, alpha)?;
            }
            let variables = if lora_rank.is_some() {
                adapter.all_vars()
            } else {
                base.all_vars()
            };
            let mut optimizer = AdamW::new_lr(variables, learning_rate)?;
            for epoch in 1..=epochs {
                let mut total = 0.;
                let mut tokens = 0;
                for example in &examples {
                    let loss = sequence_loss(&model, example)?;
                    let value = loss.to_scalar::<f32>()? as f64;
                    ensure!(value.is_finite(), "non-finite loss at epoch {epoch}");
                    optimizer.backward_step(&loss)?;
                    total += value * example.targets.len() as f64;
                    tokens += example.targets.len();
                }
                println!(
                    "epoch {epoch}/{epochs} completion loss {:.4}",
                    total / tokens as f64
                );
            }
            let scale = if rank == 0 { 0. } else { alpha / rank as f64 };
            save_checkpoint(&base, &adapter, scale, &output)?;
        }
        Command::Generate {
            model: path,
            prompt,
            max_new_tokens,
        } => {
            let mut ids = prompt_tokens(&prompt);
            ensure!(
                ids.len() <= CONTEXT,
                "prompt must fit in {} bytes",
                CONTEXT - 1
            );
            let mut base = VarMap::new();
            let model = build(&base, None, 0, 0.)?;
            base.load(&path)
                .with_context(|| format!("load {}", path.display()))?;
            let mut completion = Vec::new();
            for _ in 0..max_new_tokens.min(CONTEXT - ids.len() + 1) {
                let scores = model.forward(&ids)?.get(ids.len() - 1)?;
                // Exclude BOS from the sampling vocabulary.
                let token = scores
                    .narrow(0, 0, BOS as usize)?
                    .argmax(0)?
                    .to_scalar::<u32>()?;
                if scores.get(EOS as usize)?.to_scalar::<f32>()?
                    >= scores.get(token as usize)?.to_scalar::<f32>()?
                {
                    break;
                }
                completion.push(token as u8);
                ids.push(token);
            }
            println!("{}", String::from_utf8_lossy(&completion));
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    run(Cli::parse().command)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_cover_completion_and_eos_only() -> Result<()> {
        let example = encode(Example {
            prompt: "Q:".into(),
            completion: "A".into(),
        })?;
        assert_eq!(example.inputs, [BOS, 81, 58, 65]);
        assert_eq!(example.completion_start, 2);
        assert_eq!(example.targets, [65, EOS]);
        Ok(())
    }

    #[test]
    fn attention_is_causal() -> Result<()> {
        let vars = VarMap::new();
        let model = build(&vars, None, 0, 0.)?;
        let first = model.forward(&[BOS, 1, 2])?.get(1)?;
        let second = model.forward(&[BOS, 1, 3])?.get(1)?;
        let delta = (&first - &second)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            delta < 1e-5,
            "future token changed earlier logits by {delta}"
        );
        Ok(())
    }

    #[test]
    fn both_modes_learn_and_lora_leaves_base_frozen() -> Result<()> {
        for lora in [false, true] {
            let base = VarMap::new();
            let adapter = VarMap::new();
            let mut model = build(&base, None, 0, 0.)?;
            if lora {
                model = build(&base, Some(&adapter), 4, 4.)?;
            }
            let example = encode(Example {
                prompt: "2+2=".into(),
                completion: "4".into(),
            })?;
            let weight = base.data().lock().unwrap()["head.weight"].clone();
            let before = weight.to_vec2::<f32>()?;
            let initial = sequence_loss(&model, &example)?.to_scalar::<f32>()?;
            let vars = if lora {
                adapter.all_vars()
            } else {
                base.all_vars()
            };
            let mut optimizer = AdamW::new_lr(vars, 0.003)?;
            for _ in 0..8 {
                optimizer.backward_step(&sequence_loss(&model, &example)?)?;
            }
            let after = sequence_loss(&model, &example)?.to_scalar::<f32>()?;
            assert!(after < initial, "lora={lora}: {initial} -> {after}");
            assert_eq!(weight.to_vec2::<f32>()? == before, lora);
            if lora {
                let path = std::env::temp_dir()
                    .join(format!("rust-sft-merge-{}.safetensors", std::process::id()));
                save_checkpoint(&base, &adapter, 1., &path)?;
                let mut merged = VarMap::new();
                let standalone = build(&merged, None, 0, 0.)?;
                let loaded = merged.load(&path);
                std::fs::remove_file(path)?;
                loaded?;
                let delta = (model.forward(&example.inputs)?
                    - standalone.forward(&example.inputs)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
                assert!(delta < 1e-4, "merging adapters changed logits by {delta}");
            }
        }
        Ok(())
    }
}
