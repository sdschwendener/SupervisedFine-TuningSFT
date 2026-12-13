use std::fs::{self, File};
use std::hash::Hash;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, ensure, Context, Result};
use candle_core::{DType, Device, Tensor, Var};
use candle_nn::VarMap;
use clap::{Args, Subcommand, ValueEnum};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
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
        model: Box<ModelArgs>,
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        eval_data: Option<PathBuf>,
        /// Atomically save training state to this file after each epoch.
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        /// Continue from a training state file. Epochs is the total including completed epochs.
        #[arg(long)]
        resume_from: Option<PathBuf>,
        /// Shuffle examples each epoch with this seed.
        #[arg(long)]
        shuffle_seed: Option<u64>,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 3)]
        epochs: usize,
        #[arg(long, default_value_t = 0.0001)]
        learning_rate: f64,
        /// Examples per optimizer update, weighted by supervised token count.
        #[arg(long, default_value = "1")]
        gradient_accumulation_steps: NonZeroUsize,
        /// Clip the global gradient norm once per update.
        #[arg(long)]
        max_grad_norm: Option<f64>,
        #[arg(long)]
        lora_rank: Option<usize>,
        #[arg(long, requires = "lora_rank")]
        lora_alpha: Option<f64>,
        /// Adapt only these projection names, e.g. q_proj,v_proj.
        #[arg(long, requires = "lora_rank", value_delimiter = ',')]
        lora_targets: Vec<String>,
        /// Seed LoRA initialization for repeatable runs.
        #[arg(long, requires = "lora_rank")]
        seed: Option<u64>,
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
    /// Use this token as the sole EOS and the supervised EOS target.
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
    fingerprint: String,
    tokenizer: Tokenizer,
    bos: Option<u32>,
    eos: Vec<u32>,
    length: usize,
    vocab: usize,
}

struct Parameter {
    value: Var,
    master: Var,
    first: Var,
    second: Var,
    pending: Option<Tensor>,
}

struct Trainer {
    parameters: Vec<Parameter>,
    step: usize,
    learning_rate: f64,
    accumulation: NonZeroUsize,
    max_grad_norm: Option<f64>,
}

impl Trainer {
    fn backward(&mut self, loss: &Tensor, weight: f64, update: bool) -> Result<()> {
        let mut grads = loss.backward()?;
        for param in &mut self.parameters {
            if let Some(grad) = grads.remove(&param.value) {
                let mut grad = grad.detach().to_dtype(DType::F32)?;
                if weight != 1. {
                    grad = (grad * weight)?;
                }
                if let Some(sum) = param.pending.take() {
                    grad = (sum + grad)?;
                }
                param.pending = Some(grad);
            }
        }
        if !update {
            return Ok(());
        }
        let squares = self
            .parameters
            .iter()
            .filter_map(|p| p.pending.as_ref())
            .map(|g| g.sqr()?.sum_all())
            .collect::<candle_core::Result<Vec<_>>>()?;
        let norm = Tensor::stack(&squares, 0)?
            .sum_all()?
            .to_scalar::<f32>()?
            .sqrt() as f64;
        ensure!(norm.is_finite(), "non-finite gradient norm");
        let limit = self.max_grad_norm.unwrap_or(f64::INFINITY);
        // Candle's AdamW keeps its moments private. Keep the same update and
        // defaults here so checkpoints can restore both moments and the step.
        self.step += 1;
        let lr = self.learning_rate;
        let correction = |beta: f64| 1. / (1. - beta.powi(self.step as i32));
        for p in &mut self.parameters {
            let grad = match p.pending.take() {
                Some(grad) if norm > limit => (grad * (limit / norm))?,
                Some(grad) => grad,
                // Packed MoE optimizers advance momentum even for unrouted experts.
                None => p.master.zeros_like()?,
            };
            let m = ((p.first.detach() * 0.9)? + (&grad * 0.1)?)?;
            let v = ((p.second.detach() * 0.999)? + (grad.sqr()? * 0.001)?)?;
            let update = ((&m * correction(0.9))? / ((&v * correction(0.999))?.sqrt()? + 1e-8)?)?;
            p.master
                .set(&((p.master.detach() * (1. - lr * 0.01))? - (update * lr)?)?)?;
            p.first.set(&m)?;
            p.second.set(&v)?;
        }
        self.sync_weights()
    }

    fn sync_weights(&self) -> Result<()> {
        for p in &self.parameters {
            if p.value.dtype() != DType::F32 {
                p.value.set(&p.master.to_dtype(p.value.dtype())?)?;
            }
        }
        Ok(())
    }
}

impl Session {
    fn open(args: &ModelArgs, training: Training, fingerprint: bool) -> Result<Self> {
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
        let config = Config::load(&args.model)?;
        let length = args.max_length.min(config.max_position_embeddings);
        let mut tokenizer = Tokenizer::from_file(args.model.join("tokenizer.json"))
            .map_err(|err| anyhow!("load tokenizer.json: {err}"))?;
        // Enforce length on the complete example and never supervise padding.
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(None)
            .map_err(|err| anyhow!(err))?;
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
        let mut hash = (args.adapter.is_some() || fingerprint).then(xxhash_rust::xxh3::Xxh3::new);
        if let Some(hash) = &mut hash {
            for file in ["config.json", "tokenizer.json"] {
                std::io::copy(&mut File::open(args.model.join(file))?, hash)?;
            }
            if let Some(path) = &args.gguf {
                std::io::copy(&mut File::open(path)?, hash)?;
            }
        }
        let mut weights = match &args.gguf {
            Some(path) => hf_model::gguf::load(path, &config, &device, dtype)?,
            None => hf_model::load_weights(&args.model, &config, &device, dtype, hash.as_mut())?,
        };
        let fingerprint = hash
            .map(|h| format!("{:032x}", h.digest128()))
            .unwrap_or_default();
        if let Some(adapter) = &args.adapter {
            hf_model::apply_adapter(&mut weights, adapter, &fingerprint)?;
        }
        let model = Model::new(&config, weights, training, device, dtype)?;
        Ok(Self {
            model,
            fingerprint,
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
        mut trainer: Option<&mut Trainer>,
    ) -> Result<f64> {
        let mut total = 0.;
        let mut count = 0;
        let accumulation = trainer.as_ref().map_or(1, |t| t.accumulation.get());
        for batch in examples.chunks(accumulation) {
            let tokens: usize = batch.iter().map(|e| e.targets.len()).sum();
            for (i, example) in batch.iter().enumerate() {
                let logits = self
                    .model
                    .forward(&example.inputs, example.completion_start)?;
                let loss = completion_loss(&logits, &example.targets)?;
                let value = loss.to_scalar::<f32>()? as f64;
                ensure!(value.is_finite(), "encountered non-finite completion loss");
                if let Some(trainer) = trainer.as_deref_mut() {
                    let weight = example.targets.len() as f64 / tokens as f64;
                    trainer.backward(&loss, weight, i + 1 == batch.len())?;
                }
                total += value * example.targets.len() as f64;
            }
            count += tokens;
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
    let mut reader = std::io::BufReader::new(File::open(&artifact)?);
    let content = candle_core::quantized::gguf_file::Content::read(&mut reader)?;
    ensure!(
        !content.tensor_infos.is_empty(),
        "converter output contains no tensors"
    );
    let file_size = reader.get_ref().metadata()?.len() as u128;
    for (name, info) in &content.tensor_infos {
        let elements = info.shape.elem_count();
        let block = info.ggml_dtype.block_size();
        ensure!(
            elements > 0 && elements.is_multiple_of(block),
            "invalid GGUF tensor {name}"
        );
        let size = (elements / block) as u128 * info.ggml_dtype.type_size() as u128;
        let end = content.tensor_data_offset as u128 + info.offset as u128 + size;
        ensure!(end <= file_size, "truncated GGUF tensor {name}");
    }
    fs::hard_link(&artifact, output)
        .with_context(|| format!("publish GGUF {}", output.display()))?;
    Ok(())
}

fn save(session: &Session, args: &ModelArgs, output: &Path, adapter_only: bool) -> Result<()> {
    output_available(output)?;
    let staging = tempfile::Builder::new()
        .prefix(".rust-sft-")
        .tempdir_in(output_parent(output))?;
    let dir = staging.path();
    if adapter_only {
        session.model.save_adapter(
            args.gguf.as_ref().unwrap_or(&args.model),
            dir,
            &session.fingerprint,
        )?;
    } else {
        save_merged(&session.model, args, dir)?;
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
    if let Some(text) = config.get_mut("text_config").filter(|v| v.is_object()) {
        text["dtype"] = dtype.into();
    }
    if let Some(id) = args.eos_token_id {
        let path = dir.join("generation_config.json");
        let mut generation = if path.exists() {
            serde_json::from_reader(File::open(&path)?)?
        } else {
            serde_json::json!({})
        };
        ensure!(generation.is_object(), "invalid generation_config.json");
        generation["eos_token_id"] = id.into();
        serde_json::to_writer_pretty(File::create(path)?, &generation)?;
        let text = if config["text_config"].is_object() {
            &mut config["text_config"]
        } else {
            &mut config
        };
        text["eos_token_id"] = id.into();
    }
    serde_json::to_writer_pretty(File::create(dir.join("config.json"))?, &config)?;
    model.save_merged(&dir.join("model.safetensors"))?;
    Ok(())
}

pub fn run(command: Command) -> Result<()> {
    // Merging computes the adapter update in FP32 even for BF16 output.
    let forward_model = match &command {
        Command::Train { model, .. } => Some(model.as_ref()),
        Command::Evaluate { model, .. } | Command::Generate { model, .. } => Some(model),
        _ => None,
    };
    if let Some(model) = forward_model {
        ensure!(
            !matches!((model.device, model.dtype), (Backend::Cpu, Precision::Bf16)),
            "CPU matrix multiplication requires --dtype f32"
        );
    }
    match command {
        Command::Merge { model, output } => {
            ensure!(model.adapter.is_some(), "merge requires --adapter");
            output_available(&output)?;
            let session = Session::open(&model, Training::Frozen, false)?;
            save(&session, &model, &output, false)?;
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
            checkpoint,
            resume_from,
            shuffle_seed,
            output,
            epochs,
            learning_rate,
            gradient_accumulation_steps,
            max_grad_norm,
            lora_rank,
            lora_alpha,
            lora_targets,
            seed,
            adapter_only,
        } => {
            ensure!(epochs > 0, "epochs must be positive");
            ensure!(
                max_grad_norm.is_none_or(|n| n.is_finite() && n > 0.),
                "max gradient norm must be positive and finite"
            );
            ensure!(
                learning_rate.is_finite() && learning_rate > 0.,
                "learning rate must be positive and finite"
            );
            output_available(&output)?;
            let checkpointed = checkpoint.is_some() || resume_from.is_some();
            if let Some(path) = &checkpoint {
                ensure!(path != &output, "checkpoint and output paths must differ");
                if checkpoint != resume_from {
                    output_available(path)?;
                }
            }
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
                    targets: lora_targets,
                    seed,
                }
            } else {
                Training::Full
            };
            let session = Session::open(&model, training, adapter_only || checkpointed)?;
            let mut examples = read_data_with(&data, |example| session.encode(example))?;
            let eval = eval_data
                .map(|path| read_data_with(&path, |example| session.encode(example)))
                .transpose()?;
            let mut state = VarMap::new();
            let completed = Var::new(0i64, &Device::Cpu)?;
            let mut identity = xxhash_rust::xxh3::Xxh3::new();
            if checkpointed {
                session.fingerprint.hash(&mut identity);
                if let Some(dir) = &model.adapter {
                    for file in ["adapter_config.json", "adapter_model.safetensors"] {
                        std::io::copy(&mut File::open(dir.join(file))?, &mut identity)?;
                    }
                }
                examples.hash(&mut identity);
                (
                    model.dtype as u8,
                    lora_rank,
                    lora_alpha.map(f64::to_bits),
                    learning_rate.to_bits(),
                    gradient_accumulation_steps,
                    max_grad_norm.map(f64::to_bits),
                    shuffle_seed,
                )
                    .hash(&mut identity);
            }
            let mut parameters = Vec::new();
            for (name, param) in session.model.parameters() {
                let master = Var::from_tensor(&param.to_dtype(DType::F32)?)?;
                let first = Var::zeros(param.shape(), DType::F32, param.device())?;
                let second = Var::zeros(param.shape(), DType::F32, param.device())?;
                if checkpointed {
                    name.hash(&mut identity);
                    let mut map = state.data().lock().unwrap();
                    map.insert(name.clone(), master.clone());
                    map.insert(format!("{name}.m"), first.clone());
                    map.insert(format!("{name}.v"), second.clone());
                }
                parameters.push(Parameter {
                    value: param.clone(),
                    master,
                    first,
                    second,
                    pending: None,
                });
            }
            let key = format!("epochs.v1.{:032x}", identity.digest128());
            state.data().lock().unwrap().insert(key, completed.clone());
            if let Some(path) = &resume_from {
                state
                    .load(path)
                    .context("incompatible checkpoint, base, training data or settings")?;
            }
            let done = usize::try_from(completed.to_scalar::<i64>()?)?;
            ensure!(done < epochs, "checkpoint already completed {done} epochs");
            let mut trainer = Trainer {
                learning_rate,
                step: done
                    .checked_mul(examples.len().div_ceil(gradient_accumulation_steps.get()))
                    .context("invalid checkpoint step count")?,
                parameters,
                accumulation: gradient_accumulation_steps,
                max_grad_norm,
            };
            if resume_from.is_some() {
                trainer.sync_weights()?;
            }
            if let Some(eval) = &eval {
                println!(
                    "held-out completion loss before training {:.4}",
                    session.average_loss(eval, None)?
                );
            }
            let mut rng = shuffle_seed.map(StdRng::seed_from_u64);
            for epoch in 1..=epochs {
                if let Some(rng) = &mut rng {
                    examples.shuffle(rng);
                }
                if epoch <= done {
                    continue;
                }
                let loss = session.average_loss(&examples, Some(&mut trainer))?;
                println!("epoch {epoch}/{epochs} completion loss {loss:.4}");
                if let Some(path) = &checkpoint {
                    completed.set(&Tensor::new(epoch as i64, &Device::Cpu)?)?;
                    let temp = tempfile::NamedTempFile::new_in(output_parent(path))?;
                    for (name, var) in state.data().lock().unwrap().iter() {
                        hf_model::ensure_finite(name, var)?;
                    }
                    state.save(temp.path())?;
                    if epoch == done + 1 && checkpoint != resume_from {
                        temp.persist_noclobber(path)?;
                    } else {
                        temp.persist(path)?;
                    }
                }
            }
            if let Some(eval) = &eval {
                println!(
                    "held-out completion loss after training {:.4}",
                    session.average_loss(eval, None)?
                );
            }
            save(&session, &model, &output, adapter_only)?;
        }
        Command::Evaluate { model, data } => {
            let session = Session::open(&model, Training::Frozen, false)?;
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
            let session = Session::open(&model, Training::Frozen, false)?;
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
