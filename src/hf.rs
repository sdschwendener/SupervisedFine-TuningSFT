use std::fs::{self, File};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, ensure, Context, Result};
use candle_core::{DType, Device};
use candle_nn::{AdamW, Optimizer};
use clap::{Args, Subcommand, ValueEnum};
use tokenizers::Tokenizer;

use crate::hf_model::{self, Config, Model, TokenIds, Training};
use crate::{completion_loss, read_data_with, Example, Sequence};

#[derive(Subcommand)]
pub enum Command {
    /// Merge a saved LoRA adapter into its base checkpoint without training.
    Merge {
        #[command(flatten)]
        model: ModelArgs,
        #[arg(long)]
        output: PathBuf,
    },
    /// Convert a local Hugging Face checkpoint with llama.cpp's Python converter.
    ExportGguf {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        converter: PathBuf,
        #[arg(long, default_value = "python3")]
        python: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Fine-tune and write a standalone Hugging Face checkpoint directory.
    Train {
        #[command(flatten)]
        model: ModelArgs,
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        eval_data: Option<PathBuf>,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 3)]
        epochs: usize,
        #[arg(long, default_value_t = 0.0001)]
        learning_rate: f64,
        #[arg(long)]
        lora_rank: Option<usize>,
        #[arg(long, requires = "lora_rank")]
        lora_alpha: Option<f64>,
        /// Write a PEFT adapter directory instead of a merged checkpoint.
        #[arg(long, requires = "lora_rank")]
        adapter_only: bool,
    },
    /// Measure token-weighted completion cross-entropy.
    Evaluate {
        #[command(flatten)]
        model: ModelArgs,
        #[arg(long)]
        data: PathBuf,
    },
    /// Decode a completion greedily.
    Generate {
        #[command(flatten)]
        model: ModelArgs,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        max_new_tokens: usize,
    },
}

#[derive(Args)]
pub struct ModelArgs {
    /// Local directory containing config.json, tokenizer.json and Safetensors weights.
    #[arg(long)]
    model: PathBuf,
    /// Read weights from this GGUF using the matching --model config and tokenizer.
    #[arg(long)]
    gguf: Option<PathBuf>,
    /// Load a plain LoRA adapter against this exact base checkpoint.
    #[arg(long)]
    adapter: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = Backend::Cpu)]
    device: Backend,
    #[arg(long, value_enum, default_value_t = Precision::F32)]
    dtype: Precision,
    /// Limit context to bound activation and attention memory.
    #[arg(long, default_value_t = 512)]
    max_length: usize,
    /// Prepend the model's configured BOS token.
    #[arg(long)]
    add_bos: bool,
    /// Override the first configured EOS token, including the supervised EOS target.
    #[arg(long)]
    eos_token_id: Option<u32>,
}

#[derive(Clone, Copy, ValueEnum)]
enum Backend {
    Cpu,
    Cuda,
}

#[derive(Clone, Copy, ValueEnum)]
enum Precision {
    F32,
    Bf16,
}

struct Session {
    model: Model,
    tokenizer: Tokenizer,
    bos: Option<u32>,
    eos: Vec<u32>,
    length: usize,
    vocab: usize,
}

impl Session {
    fn open(args: &ModelArgs, training: Training) -> Result<Self> {
        let config = Config::load(&args.model)?;
        let device = match args.device {
            Backend::Cpu => Device::Cpu,
            Backend::Cuda => {
                ensure!(
                    cfg!(feature = "cuda"),
                    "CUDA requires a build with --features cuda"
                );
                Device::new_cuda(0)?
            }
        };
        let dtype = match args.dtype {
            Precision::F32 => DType::F32,
            Precision::Bf16 => DType::BF16,
        };
        ensure!(args.max_length > 0, "--max-length must be positive");
        let length = args.max_length.min(config.max_position_embeddings);
        let tokenizer = Tokenizer::from_file(args.model.join("tokenizer.json"))
            .map_err(|err| anyhow!("load tokenizer.json: {err}"))?;
        let eos = match args.eos_token_id {
            Some(id) => vec![id],
            None => load_eos(&args.model, &config)?,
        };
        ensure!(
            !eos.is_empty() && eos.iter().all(|id| (*id as usize) < config.vocab_size),
            "missing or invalid EOS token; pass --eos-token-id"
        );
        let bos = if args.add_bos {
            let id = config
                .bos_token_id
                .context("--add-bos requires bos_token_id in config.json")?;
            ensure!(
                (id as usize) < config.vocab_size,
                "BOS token exceeds model vocabulary"
            );
            Some(id)
        } else {
            None
        };
        let mut weights = match &args.gguf {
            Some(path) => hf_model::gguf::load(path, &config, &device, dtype)?,
            None => hf_model::load_weights(&args.model, &config, &device, dtype)?,
        };
        if let Some(adapter) = &args.adapter {
            hf_model::apply_adapter(&mut weights, adapter)?;
        }
        let model = Model::new(&config, weights, training, device, dtype)?;
        Ok(Self {
            model,
            tokenizer,
            bos,
            eos,
            length,
            vocab: config.vocab_size,
        })
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|err| anyhow!("tokenize text: {err}"))?;
        let ids = encoding.get_ids();
        ensure!(
            ids.iter().all(|id| (*id as usize) < self.vocab),
            "token exceeds model vocabulary"
        );
        Ok(ids.to_vec())
    }

    fn prompt(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids: Vec<u32> = self.bos.into_iter().collect();
        ids.extend(self.tokenize(text)?);
        ensure!(
            !ids.is_empty(),
            "prompt encodes to no tokens; supply a prompt or enable --add-bos"
        );
        ensure!(
            ids.len() <= self.length,
            "prompt exceeds the {}-token context",
            self.length
        );
        Ok(ids)
    }

    fn encode(&self, example: Example) -> Result<Sequence> {
        let mut inputs = self.prompt(&example.prompt)?;
        let completion_start = inputs.len() - 1;
        let mut targets = self.tokenize(&example.completion)?;
        ensure!(!targets.is_empty(), "completion encodes to no tokens");
        if !self.eos.contains(targets.last().unwrap()) {
            targets.push(self.eos[0]);
        }
        inputs.extend(&targets[..targets.len() - 1]);
        ensure!(
            inputs.len() <= self.length,
            "example exceeds the {}-token context",
            self.length
        );
        Ok(Sequence {
            inputs,
            targets,
            completion_start,
        })
    }

    fn average_loss(
        &self,
        examples: &[Sequence],
        mut optimizer: Option<&mut AdamW>,
    ) -> Result<f64> {
        let mut total = 0.;
        let mut count = 0;
        for example in examples {
            let logits = self
                .model
                .forward(&example.inputs, example.completion_start)?;
            let loss = completion_loss(&logits, &example.targets)?;
            let value = loss.to_scalar::<f32>()? as f64;
            ensure!(value.is_finite(), "encountered non-finite completion loss");
            if let Some(optimizer) = optimizer.as_deref_mut() {
                optimizer.backward_step(&loss)?;
            }
            total += value * example.targets.len() as f64;
            count += example.targets.len();
        }
        Ok(total / count as f64)
    }
}

fn load_eos(dir: &Path, config: &Config) -> Result<Vec<u32>> {
    #[derive(serde::Deserialize)]
    struct GenerationConfig {
        eos_token_id: Option<TokenIds>,
    }
    let path = dir.join("generation_config.json");
    if path.try_exists()? {
        let generation: GenerationConfig = serde_json::from_reader(File::open(&path)?)
            .with_context(|| format!("parse {}", path.display()))?;
        if let Some(ids) = generation.eos_token_id {
            return Ok(ids.as_slice().to_vec());
        }
    }
    Ok(config
        .eos_token_id
        .as_ref()
        .map_or_else(Vec::new, |ids| ids.as_slice().to_vec()))
}

fn output_parent(output: &Path) -> &Path {
    output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn output_available(output: &Path) -> Result<()> {
    match output.symlink_metadata() {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
        Ok(_) => Err(anyhow!("output {} already exists", output.display())),
    }
}

fn export_gguf(model: &Path, converter: &Path, python: &Path, output: &Path) -> Result<()> {
    output_available(output)?;
    ensure!(
        model.join("config.json").is_file(),
        "expected a local Hugging Face model directory"
    );
    let directory = tempfile::tempdir_in(output_parent(output))?;
    let artifact = directory.path().join("model.gguf");
    let status = std::process::Command::new(python)
        .arg(converter)
        .arg(model)
        .arg("--outtype")
        .arg("f16")
        .arg("--outfile")
        .arg(&artifact)
        .status()
        .context("start llama.cpp converter")?;
    ensure!(status.success(), "llama.cpp converter exited with {status}");
    let content = candle_core::quantized::gguf_file::Content::read(&mut std::io::BufReader::new(
        File::open(&artifact)?,
    ))?;
    ensure!(
        !content.tensor_infos.is_empty(),
        "converter output contains no tensors"
    );
    fs::hard_link(&artifact, output)
        .with_context(|| format!("publish GGUF {}", output.display()))?;
    Ok(())
}

fn save(model: &Model, args: &ModelArgs, output: &Path, adapter_only: bool) -> Result<()> {
    output_available(output)?;
    let staging = tempfile::Builder::new()
        .prefix(".rust-sft-")
        .tempdir_in(output_parent(output))?;
    let dir = staging.path();
    if adapter_only {
        model.save_adapter(args.gguf.as_ref().unwrap_or(&args.model), dir)?;
    } else {
        save_merged(model, args, dir)?;
    }
    output_available(output)?;
    fs::rename(dir, output).with_context(|| format!("publish checkpoint {}", output.display()))?;
    Ok(())
}

fn save_merged(model: &Model, args: &ModelArgs, dir: &Path) -> Result<()> {
    for name in [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "video_preprocessor_config.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
        "chat_template.jinja",
        "LICENSE",
        "LICENSE.md",
        "LICENSE.txt",
        "NOTICE",
    ] {
        let source = args.model.join(name);
        if source.is_file() {
            fs::copy(source, dir.join(name))?;
        }
    }
    let mut config: serde_json::Value =
        serde_json::from_reader(File::open(args.model.join("config.json"))?)?;
    let dtype = match args.dtype {
        Precision::F32 => "float32",
        Precision::Bf16 => "bfloat16",
    };
    if let Some(object) = config.as_object_mut() {
        object.remove("quantization_config");
    }
    config["torch_dtype"] = dtype.into();
    if config.get("dtype").is_some() {
        config["dtype"] = dtype.into();
    }
    serde_json::to_writer_pretty(File::create(dir.join("config.json"))?, &config)?;
    model.save_merged(&dir.join("model.safetensors"))?;
    Ok(())
}

pub fn run(command: Command) -> Result<()> {
    match command {
        Command::Merge { model, output } => {
            ensure!(model.adapter.is_some(), "merge requires --adapter");
            output_available(&output)?;
            let session = Session::open(&model, Training::Frozen)?;
            save(&session.model, &model, &output, false)?;
        }
        Command::ExportGguf {
            model,
            converter,
            python,
            output,
        } => export_gguf(&model, &converter, &python, &output)?,
        Command::Train {
            model,
            data,
            eval_data,
            output,
            epochs,
            learning_rate,
            lora_rank,
            lora_alpha,
            adapter_only,
        } => {
            ensure!(epochs > 0, "epochs must be positive");
            ensure!(
                learning_rate.is_finite() && learning_rate > 0.,
                "learning rate must be positive and finite"
            );
            output_available(&output)?;
            ensure!(
                !adapter_only || model.adapter.is_none(),
                "--adapter-only requires an unadapted base checkpoint"
            );
            let training = if let Some(rank) = lora_rank {
                let alpha = lora_alpha.unwrap_or(rank as f64);
                ensure!(
                    rank > 0 && alpha.is_finite() && alpha > 0.,
                    "LoRA rank and alpha must be positive"
                );
                Training::Lora {
                    rank,
                    scale: alpha / rank as f64,
                }
            } else {
                Training::Full
            };
            let session = Session::open(&model, training)?;
            let examples = read_data_with(&data, |example| session.encode(example))?;
            let eval = eval_data
                .map(|path| read_data_with(&path, |example| session.encode(example)))
                .transpose()?;
            let mut optimizer = AdamW::new_lr(session.model.parameters(), learning_rate)?;
            if let Some(eval) = &eval {
                println!(
                    "held-out completion loss before training {:.4}",
                    session.average_loss(eval, None)?
                );
            }
            for epoch in 1..=epochs {
                let loss = session.average_loss(&examples, Some(&mut optimizer))?;
                println!("epoch {epoch}/{epochs} completion loss {loss:.4}");
            }
            if let Some(eval) = &eval {
                println!(
                    "held-out completion loss after training {:.4}",
                    session.average_loss(eval, None)?
                );
            }
            save(&session.model, &model, &output, adapter_only)?;
        }
        Command::Evaluate { model, data } => {
            let session = Session::open(&model, Training::Frozen)?;
            let examples = read_data_with(&data, |example| session.encode(example))?;
            println!(
                "completion loss {:.4}",
                session.average_loss(&examples, None)?
            );
        }
        Command::Generate {
            model,
            prompt,
            max_new_tokens,
        } => {
            let session = Session::open(&model, Training::Frozen)?;
            let mut ids = session.prompt(&prompt)?;
            let mut generated = Vec::new();
            for _ in 0..max_new_tokens.min(session.length - ids.len() + 1) {
                let logits = session.model.forward(&ids, ids.len() - 1)?;
                let token = logits.get(0)?.argmax(0)?.to_scalar::<u32>()?;
                if session.eos.contains(&token) {
                    break;
                }
                generated.push(token);
                ids.push(token);
            }
            let completion = session
                .tokenizer
                .decode(&generated, true)
                .map_err(|err| anyhow!("decode text: {err}"))?;
            println!("{completion}");
        }
    }
    Ok(())
}
