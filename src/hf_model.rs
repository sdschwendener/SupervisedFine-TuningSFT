mod delta;
mod experts;
pub mod gguf;
mod indexer;
mod kimi;
mod mla;
mod rotary;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path};

use anyhow::{anyhow, ensure, Context, Result};
#[cfg(feature = "cuda")]
use candle_core::CudaStorage;
use candle_core::{
    backend::BackendStorage, safetensors, CpuStorage, DType, Device, Layout, Shape, Tensor, Var, D,
};
use candle_nn::{Activation, Embedding, Linear, Module, RmsNorm};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde::Deserialize;

#[derive(Deserialize)]
pub struct Config {
    pub model_type: String,
    pub vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    pub max_position_embeddings: usize,
    rms_norm_eps: f64,
    #[serde(default = "default_theta")]
    rope_theta: f64,
    rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    #[serde(default)]
    use_sliding_window: bool,
    sliding_window: Option<usize>,
    max_window_layers: Option<usize>,
    hidden_act: Option<String>,
    hidden_activation: Option<String>,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<TokenIds>,
    quantization_config: Option<serde_json::Value>,
    layer_types: Option<Vec<String>>,
    mlp_layer_types: Option<Vec<String>>,
    attn_logit_softcapping: Option<f64>,
    final_logit_softcapping: Option<f64>,
    query_pre_attn_scalar: Option<f64>,
    #[serde(flatten)]
    extra: HashMap<String, serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum TokenIds {
    One(u32),
    Many(Vec<u32>),
}

impl TokenIds {
    pub fn as_slice(&self) -> &[u32] {
        match self {
            Self::One(id) => std::slice::from_ref(id),
            Self::Many(ids) => ids,
        }
    }
}

fn default_theta() -> f64 {
    10_000.
}

impl Config {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let root: serde_json::Value = serde_json::from_reader(
            File::open(&path).with_context(|| format!("open {}", path.display()))?,
        )?;
        let mut raw = if root["model_type"] == "qwen3_5" {
            ensure!(
                root.get("quantization_config").is_none_or(|x| x.is_null()),
                "quantized Safetensors checkpoints are unsupported"
            );
            root.get("text_config")
                .context("missing Qwen3.5 text_config")?
                .clone()
        } else {
            root
        };
        if raw["model_type"] == "gemma2" {
            ensure!(
                raw["use_bidirectional_attention"] != true,
                "bidirectional Gemma 2 is incompatible with causal SFT"
            );
            for (name, default) in [
                ("attn_logit_softcapping", 50),
                ("final_logit_softcapping", 30),
                ("query_pre_attn_scalar", 256),
                ("sliding_window", 4096),
            ] {
                if raw.get(name).is_none() {
                    raw[name] = default.into();
                }
            }
        }
        if matches!(raw["model_type"].as_str(), Some("gemma" | "gemma2"))
            && raw.get("tie_word_embeddings").is_none()
        {
            raw["tie_word_embeddings"] = true.into();
        }
        if raw["model_type"] == "kimi_linear" {
            kimi::normalize_config(&mut raw)?;
        }
        if raw["model_type"] == "deepseek_v32" && raw["n_routed_experts"].is_null() {
            raw["n_routed_experts"] = raw["num_experts"].clone();
        }
        if let Some(rope) = raw.get("rope_parameters").cloned().filter(|v| !v.is_null()) {
            for key in ["rope_theta", "partial_rotary_factor"] {
                if let Some(value) = rope.get(key) {
                    raw[key] = value.clone();
                }
            }
            raw["rope_scaling"] = rope;
        }
        let mut config: Self =
            serde_json::from_value(raw).with_context(|| format!("parse {}", path.display()))?;
        ensure!(
            matches!(
                config.model_type.as_str(),
                "llama"
                    | "mistral"
                    | "qwen2"
                    | "qwen3"
                    | "gemma"
                    | "gemma2"
                    | "phi3"
                    | "mixtral"
                    | "deepseek_v3"
                    | "deepseek_v32"
                    | "kimi_linear"
                    | "kimi_k2"
                    | "qwen3_5_text"
            ),
            "unsupported model type {}",
            config.model_type
        );
        if let Some(quant) = &config.quantization_config {
            ensure!(
                config.mla()
                    && quant["quant_method"] == "fp8"
                    && quant["fmt"].as_str().is_none_or(|fmt| fmt == "e4m3"),
                "unsupported quantized Safetensors configuration"
            );
            config.fp8_blocks()?;
        }
        config.mlp_activation()?;
        ensure!(
            config.vocab_size > 0
                && config.hidden_size > 0
                && config.intermediate_size > 0
                && config.num_hidden_layers > 0
                && config.num_attention_heads > 0
                && config.max_position_embeddings > 0,
            "model dimensions must be positive"
        );
        for v in [
            config.attn_logit_softcapping,
            config.final_logit_softcapping,
            config.query_pre_attn_scalar,
        ]
        .into_iter()
        .flatten()
        {
            ensure!(
                v.is_finite() && v > 0.,
                "invalid attention scale or soft cap"
            );
        }
        let heads = config.num_attention_heads;
        let kv_heads = config.kv_heads();
        ensure!(
            kv_heads > 0 && heads.is_multiple_of(kv_heads),
            "invalid key/value head count"
        );
        ensure!(
            config.head_dim.is_some() || config.hidden_size.is_multiple_of(heads),
            "hidden size must be divisible by the head count"
        );
        ensure!(
            config.head_size() >= 2 && config.head_size().is_multiple_of(2),
            "rotary attention requires a positive even head dimension"
        );
        let qwen = matches!(config.model_type.as_str(), "qwen2" | "qwen3");
        ensure!(
            !config.use_sliding_window || qwen || config.model_type == "mistral",
            "mixed sliding-window attention is unsupported"
        );
        if qwen && config.use_sliding_window {
            config.sliding_window.get_or_insert(4096);
        }
        ensure!(
            config.window() != Some(0),
            "sliding window must be positive"
        );
        if config.hybrid() && config.layer_types.is_none() {
            let interval = match config.extra.get("full_attention_interval") {
                Some(_) => config.size("full_attention_interval")?,
                None => 4,
            };
            config.layer_types = Some(
                (1..=config.num_hidden_layers)
                    .map(|n| {
                        if n % interval == 0 {
                            "full_attention"
                        } else {
                            "linear_attention"
                        }
                        .to_owned()
                    })
                    .collect(),
            );
        }
        if config.mla() {
            ensure!(
                config
                    .extra
                    .get("topk_method")
                    .is_none_or(|v| v == "noaux_tc")
                    && config
                        .extra
                        .get("scoring_func")
                        .is_none_or(|v| v == "sigmoid"),
                "unsupported MLA expert router"
            );
        }
        if let Some(layers) = &config.layer_types {
            ensure!(
                layers.len() == config.num_hidden_layers
                    && layers.iter().all(|layer| match config.model_type.as_str() {
                        "deepseek_v32" => layer == "indexed_attention",
                        "gemma2" | "qwen2" | "qwen3" =>
                            layer == "full_attention"
                                || (layer == "sliding_attention" && config.window().is_some()),
                        "kimi_linear" | "qwen3_5_text" =>
                            layer == "linear_attention" || layer == "full_attention",
                        _ => layer == "full_attention",
                    }),
                "unsupported per-layer attention configuration"
            );
        }
        if let Some(layers) = &config.mlp_layer_types {
            ensure!(
                layers.len() == config.num_hidden_layers
                    && layers.iter().all(|s| {
                        if config.mla() {
                            s == "dense" || s == "sparse"
                        } else if config.model_type == "mixtral" {
                            s == "sparse"
                        } else {
                            s == "dense"
                        }
                    }),
                "unsupported per-layer feed-forward configuration"
            );
        }
        Ok(config)
    }

    fn fp8_blocks(&self) -> Result<Option<[usize; 2]>> {
        let Some(quant) = &self.quantization_config else {
            return Ok(None);
        };
        let blocks: [usize; 2] = serde_json::from_value(quant["weight_block_size"].clone())
            .context("FP8 requires a two-dimensional weight_block_size")?;
        ensure!(
            blocks.iter().all(|&n| n > 0),
            "FP8 block dimensions must be positive"
        );
        Ok(Some(blocks))
    }
    fn gemma(&self) -> bool {
        matches!(self.model_type.as_str(), "gemma" | "gemma2")
    }

    fn mlp_activation(&self) -> Result<Activation> {
        let name = self
            .hidden_activation
            .as_deref()
            .or(self.hidden_act.as_deref());
        match (self.gemma(), name) {
            (true, None | Some("gelu_pytorch_tanh")) => Ok(Activation::GeluPytorchTanh),
            (true, Some("gelu")) if self.model_type == "gemma" => Ok(Activation::GeluPytorchTanh),
            (true, Some("gelu")) => Ok(Activation::Gelu),
            (false, None | Some("silu")) => Ok(Activation::Silu),
            _ => anyhow::bail!("unsupported activation {name:?}"),
        }
    }

    fn phi_longrope(&self) -> bool {
        self.model_type == "phi3"
            && self
                .rope_scaling
                .as_ref()
                .and_then(|v| v.get("rope_type").or(v.get("type")))
                .and_then(|v| v.as_str())
                .is_some_and(|v| matches!(v, "longrope" | "su" | "yarn"))
    }

    fn hybrid(&self) -> bool {
        self.model_type == "qwen3_5_text"
    }
    fn mla(&self) -> bool {
        matches!(
            self.model_type.as_str(),
            "deepseek_v3" | "kimi_k2" | "deepseek_v32" | "kimi_linear"
        )
    }
    fn size(&self, key: &str) -> Result<usize> {
        self.extra
            .get(key)
            .and_then(|v| v.as_u64())
            .and_then(|v| usize::try_from(v).ok())
            .filter(|n| *n > 0)
            .with_context(|| format!("missing or invalid {key}"))
    }
    fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    fn head_size(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    fn window(&self) -> Option<usize> {
        (self.use_sliding_window
            || matches!(
                self.model_type.as_str(),
                "mistral" | "mixtral" | "phi3" | "gemma2"
            ))
        .then_some(self.sliding_window)
        .flatten()
    }

    fn frequencies(&self) -> Result<Vec<f32>> {
        let dim = if self.mla() {
            self.size("qk_rope_head_dim")?
        } else if self.hybrid() || self.model_type == "phi3" {
            (self.head_size() as f64
                * self
                    .extra
                    .get("partial_rotary_factor")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(if self.hybrid() { 0.25 } else { 1.0 })) as usize
        } else {
            self.head_size()
        };
        ensure!(
            dim > 0 && dim.is_multiple_of(2) && (self.mla() || dim <= self.head_size()),
            "invalid rotary dimension"
        );
        ensure!(
            self.rope_theta.is_finite() && self.rope_theta > 0.,
            "invalid rope_theta"
        );
        let frequencies =
            (0..dim / 2).map(|i| self.rope_theta.powf(-((2 * i) as f64) / dim as f64));
        let Some(scaling) = &self.rope_scaling else {
            return Ok(frequencies.map(|f| f as f32).collect());
        };
        let kind = scaling
            .get("rope_type")
            .or_else(|| scaling.get("type"))
            .and_then(|v| v.as_str());
        if kind == Some("default") || self.phi_longrope() {
            return Ok(frequencies.map(|f| f as f32).collect());
        }
        let number = |key: &str| {
            scaling
                .get(key)
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite() && *v > 0.)
                .ok_or_else(|| anyhow!("invalid RoPE scaling field {key}"))
        };
        match kind {
            Some("yarn") if self.mla() => {
                let factor = number("factor")?;
                let original = number("original_max_position_embeddings")?;
                let beta = |key: &str, default| {
                    scaling.get(key).and_then(|x| x.as_f64()).unwrap_or(default)
                };
                let bound = |rotations: f64| {
                    (dim as f64 * (original / (rotations * std::f64::consts::TAU)).ln())
                        / (2. * self.rope_theta.ln())
                };
                let mut low = bound(beta("beta_fast", 32.));
                let mut high = bound(beta("beta_slow", 1.));
                if scaling["truncate"].as_bool().unwrap_or(true) {
                    low = low.floor();
                    high = high.ceil();
                }
                low = low.max(0.);
                high = high.min((dim - 1) as f64);
                let span = if high == low { 0.001 } else { high - low };
                Ok(frequencies
                    .enumerate()
                    .map(|(i, f)| {
                        let ramp = ((i as f64 - low) / span).clamp(0., 1.);
                        (f * (1. - ramp + ramp / factor)) as f32
                    })
                    .collect())
            }
            Some("linear") => {
                let factor = number("factor")?;
                Ok(frequencies.map(|f| (f / factor) as f32).collect())
            }
            Some("llama3") => {
                let factor = number("factor")?;
                let low = number("low_freq_factor")?;
                let high = number("high_freq_factor")?;
                let original = number("original_max_position_embeddings")?;
                ensure!(high > low, "invalid Llama 3 RoPE frequency range");
                Ok(frequencies
                    .map(|f| {
                        let wavelength = std::f64::consts::TAU / f;
                        if wavelength < original / high {
                            f as f32
                        } else if wavelength > original / low {
                            (f / factor) as f32
                        } else {
                            let smooth = (original / wavelength - low) / (high - low);
                            ((1. - smooth) * f / factor + smooth * f) as f32
                        }
                    })
                    .collect())
            }
            _ => Err(anyhow!("unsupported RoPE scaling {kind:?}")),
        }
    }
}

#[derive(Deserialize)]
struct Index {
    weight_map: HashMap<String, String>,
}

pub fn load_weights(
    dir: &Path,
    config: &Config,
    device: &Device,
    dtype: DType,
    mut fingerprint: Option<&mut xxhash_rust::xxh3::Xxh3>,
) -> Result<HashMap<String, Tensor>> {
    let index = dir.join("model.safetensors.index.json");
    let indexed: Option<Index> = if index.try_exists()? {
        Some(serde_json::from_reader(File::open(&index)?)?)
    } else {
        None
    };
    let files: BTreeSet<&str> = match &indexed {
        Some(index) => index.weight_map.values().map(String::as_str).collect(),
        None => BTreeSet::from(["model.safetensors"]),
    };
    let mut weights = HashMap::new();
    let blocks = config.fp8_blocks()?;
    let mut quantized = Vec::new();
    for file in files {
        let path = Path::new(file);
        ensure!(
            matches!(path.components().next(), Some(Component::Normal(_)))
                && path.components().count() == 1
                && path.extension().is_some_and(|ext| ext == "safetensors"),
            "invalid checkpoint shard name {file:?}"
        );
        let path = dir.join(path);
        // Read in validated offset order, without keeping a second copy of a whole shard.
        let mut reader = File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let size = reader.metadata()?.len();
        let mut read = |data: &mut [u8]| -> Result<()> {
            reader.read_exact(data)?;
            if let Some(hash) = &mut fingerprint {
                hash.update(data);
            }
            Ok(())
        };
        let mut length = [0; 8];
        read(&mut length)?;
        let length = u64::from_le_bytes(length);
        ensure!(
            length <= 100_000_000 && length + 8 <= size,
            "invalid Safetensors header length"
        );
        let mut header = vec![0; length as usize];
        read(&mut header)?;
        let shard: ::safetensors::tensor::Metadata =
            serde_json::from_slice(&header).with_context(|| format!("load {}", path.display()))?;
        ensure!(
            shard.data_len() as u64 == size - length - 8,
            "Safetensors data length mismatch"
        );
        for name in shard.offset_keys() {
            if let Some(index) = &indexed {
                ensure!(
                    index
                        .weight_map
                        .get(&name)
                        .is_some_and(|owner| owner == file),
                    "tensor {name} is not assigned to shard {file}"
                );
            }
            let info = shard.info(&name).unwrap();
            let (start, end) = info.data_offsets;
            let mut data = vec![0; end - start];
            read(&mut data)?;
            let tensor =
                Tensor::from_raw_buffer(&data, info.dtype.try_into()?, &info.shape, &Device::Cpu)?;
            drop(data);
            let tensor = match tensor.dtype() {
                DType::F8E4M3 if blocks.is_some() => {
                    quantized.push(name.clone());
                    tensor
                }
                DType::F32 | DType::BF16 | DType::F16 => {
                    let keep_f32 = name.ends_with("_scale_inv")
                        || name.ends_with(".gate.weight")
                        || name.ends_with("e_score_correction_bias")
                        || (config.model_type == "kimi_linear" && name.ends_with(".dt_bias"))
                        || (config.model_type == "deepseek_v32"
                            && name.ends_with(".indexer.weights_proj.weight"));
                    tensor
                        .to_dtype(if keep_f32 { DType::F32 } else { dtype })?
                        .to_device(device)?
                }
                other => anyhow::bail!("unsupported dtype {other:?} for {name}"),
            };
            ensure!(
                weights.insert(name.clone(), tensor).is_none(),
                "duplicate tensor {name}"
            );
        }
    }
    if let Some(index) = indexed {
        ensure!(
            weights.len() == index.weight_map.len(),
            "checkpoint is missing indexed tensors"
        );
    }
    if let Some([br, bc]) = blocks {
        for name in quantized {
            let key = format!("{name}_scale_inv");
            let scale = weights
                .remove(&key)
                .with_context(|| format!("missing FP8 inverse scale {key}"))?;
            let tensor = &weights[&name];
            let (rows, cols) = tensor.dims2()?;
            let (sr, sc) = (rows.div_ceil(br), cols.div_ceil(bc));
            ensure!(
                scale.dims() == [sr, sc],
                "incorrect FP8 scale grid for {name}"
            );
            let grid = scale
                .reshape((sr, 1, sc, 1))?
                .broadcast_as((sr, br, sc, bc))?
                .reshape((sr * br, sc * bc))?
                .narrow(0, 0, rows)?
                .narrow(1, 0, cols)?;
            let decoded =
                (tensor.to_dtype(DType::F32)?.to_device(device)? * grid)?.to_dtype(dtype)?;
            weights.insert(name, decoded);
        }
        ensure!(
            !weights.keys().any(|k| k.ends_with("_scale_inv")),
            "orphaned FP8 scale tensor"
        );
    }
    ensure!(!weights.is_empty(), "checkpoint contains no tensors");
    Ok(weights)
}

pub enum Training {
    Frozen,
    Full,
    Lora {
        rank: usize,
        scale: f64,
        targets: Vec<String>,
        seed: Option<u64>,
    },
}

struct Adapter {
    a: Var,
    b: Var,
    scale: f64,
}

struct Weights {
    tensors: HashMap<String, Tensor>,
    parameters: Vec<(String, Var)>,
    adapters: HashMap<String, Adapter>,
    training: Training,
    offset_norm: bool,
}

impl Weights {
    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let tensor = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        ensure!(
            tensor.dims() == shape,
            "invalid shape for {name}: expected {shape:?}, got {:?}",
            tensor.dims()
        );
        if matches!(self.training, Training::Full) {
            let param = Var::from_tensor(tensor)?;
            let value = param.as_tensor().clone();
            self.parameters.push((name.to_owned(), param));
            self.tensors.insert(name.to_owned(), value.clone());
            Ok(value)
        } else {
            Ok(tensor.clone())
        }
    }

    fn norm(&mut self, name: &str, width: usize, eps: f64) -> Result<Norm> {
        let weight = self.tensor(&format!("{name}.weight"), &[width])?;
        if self.offset_norm {
            Ok(Norm::Offset { weight, eps })
        } else {
            Ok(Norm::Standard(RmsNorm::new(weight, eps)))
        }
    }

    fn linear(
        &mut self,
        name: &str,
        input: usize,
        output: usize,
        bias: bool,
        adapt: bool,
    ) -> Result<Projection> {
        let key = format!("{name}.weight");
        let weight = self.tensor(&key, &[output, input])?;
        let bias = if bias {
            Some(self.tensor(&format!("{name}.bias"), &[output])?)
        } else {
            ensure!(
                !self.tensors.contains_key(&format!("{name}.bias")),
                "unexpected bias on {name}"
            );
            None
        };
        let mut delta = None;
        if let Training::Lora {
            rank,
            scale,
            ref targets,
            seed,
        } = self.training
        {
            let module = name.rsplit('.').next().unwrap();
            if adapt && (targets.is_empty() || targets.iter().any(|t| t == module)) {
                let bound = (input as f32).sqrt().recip();
                let a = if let Some(seed) = seed {
                    let mut rng = StdRng::seed_from_u64(xxhash_rust::xxh3::xxh3_64_with_seed(
                        name.as_bytes(),
                        seed,
                    ));
                    let data = (0..rank * input)
                        .map(|_| rng.random_range(-bound..bound))
                        .collect();
                    Var::from_vec(data, (rank, input), weight.device())?
                } else {
                    Var::rand(-bound, bound, (rank, input), weight.device())?
                };
                let b = Var::zeros((output, rank), DType::F32, weight.device())?;
                self.parameters.push((format!("{name}.lora_A"), a.clone()));
                self.parameters.push((format!("{name}.lora_B"), b.clone()));
                delta = Some((
                    Linear::new(a.as_tensor().clone(), None),
                    Linear::new(b.as_tensor().clone(), None),
                    scale,
                ));
                self.adapters.insert(key, Adapter { a, b, scale });
            }
        }
        Ok(Projection {
            base: Linear::new(weight, bias),
            delta,
        })
    }
}

struct Projection {
    base: Linear,
    delta: Option<(Linear, Linear, f64)>,
}

// Attach an input-only backward pass to a fresh, contiguous, detached result.
// Candle's ordinary matmul backward also builds a gradient for frozen weights.
struct InputGradient<F>(F);

impl<F> candle_core::CustomOp2 for InputGradient<F>
where
    F: Fn(&Tensor, &Tensor) -> candle_core::Result<Tensor>,
{
    fn name(&self) -> &'static str {
        "input-gradient"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        y: &CpuStorage,
        layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        Ok((y.try_clone(layout)?, layout.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        _: &CudaStorage,
        _: &Layout,
        y: &CudaStorage,
        layout: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        Ok((y.try_clone(layout)?, layout.shape().clone()))
    }

    fn bwd(
        &self,
        x: &Tensor,
        _: &Tensor,
        _: &Tensor,
        grad: &Tensor,
    ) -> candle_core::Result<(Option<Tensor>, Option<Tensor>)> {
        Ok((Some((self.0)(x, grad)?), None))
    }
}

fn project(layer: &Linear, x: &Tensor) -> candle_core::Result<Tensor> {
    if !x.track_op() || layer.weight().track_op() {
        return layer.forward(x);
    }
    let weight = layer.weight().clone();
    let backward = InputGradient(move |_: &Tensor, grad: &Tensor| grad.matmul(&weight));
    x.apply_op2(&layer.forward(&x.detach())?, backward)
}

impl Projection {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = project(&self.base, x)?;
        match &self.delta {
            Some((a, b, scale)) => {
                let update = (b.forward(&a.forward(&x.to_dtype(DType::F32)?)?)? * *scale)?;
                y + update.to_dtype(x.dtype())?
            }
            None => Ok(y),
        }
    }
}

enum Norm {
    Standard(RmsNorm),
    Offset { weight: Tensor, eps: f64 },
}

impl Norm {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            // Candle's fused RMS norm does not propagate gradients.
            Self::Standard(norm) => norm.forward_diff(x),
            Self::Offset { weight, eps } => {
                let input = x.to_dtype(DType::F32)?;
                let variance = input.sqr()?.mean_keepdim(D::Minus1)?;
                let normalized = input.broadcast_div(&(variance + *eps)?.sqrt()?)?;
                normalized
                    .broadcast_mul(&(weight.to_dtype(DType::F32)? + 1.)?)?
                    .to_dtype(x.dtype())
            }
        }
    }
}

enum Qkv {
    Separate(Box<[Projection; 3]>),
    Packed(Projection),
}

enum GateUp {
    Separate(Box<[Projection; 2]>),
    Packed(Projection),
}

fn softcap(x: Tensor, cap: Option<f64>) -> candle_core::Result<Tensor> {
    match cap {
        Some(cap) => (x / cap)?.tanh()? * cap,
        None => Ok(x),
    }
}

struct SelfAttention {
    scale: f64,
    cap: Option<f64>,
    gated: bool,
    qkv: Qkv,
    o: Projection,
    q_norm: Option<Norm>,
    k_norm: Option<Norm>,
}
struct Mlp {
    gate_up: GateUp,
    down: Projection,
    activation: Activation,
}

enum Mixer {
    Standard(Box<SelfAttention>),
    Delta(Box<delta::DeltaNet>),
    Latent(Box<mla::LatentAttention>),
    Kimi(Box<kimi::KimiDelta>),
}
enum FeedForward {
    Dense(Box<Mlp>),
    Routed(Box<experts::Experts>),
}
struct Block {
    attention_norm: Norm,
    mixer: Mixer,
    mlp_norm: Norm,
    mlp: FeedForward,
    output_norms: Option<(Norm, Norm)>,
    sliding: bool,
}

impl Block {
    fn forward(&self, x: &Tensor, attn: &Attention<'_>) -> candle_core::Result<Tensor> {
        let h = self.attention_norm.forward(x)?;
        let h = match &self.mixer {
            Mixer::Standard(m) => m.forward(&h, attn)?,
            Mixer::Latent(m) => m.forward(&h, attn)?,
            Mixer::Kimi(m) => m.forward(&h)?,
            Mixer::Delta(m) => m.forward(&h)?,
        };
        let h = match &self.output_norms {
            Some((norm, _)) => norm.forward(&h)?,
            None => h,
        };
        let x = (x + h)?;
        let h = self.mlp_norm.forward(&x)?;
        let h = match &self.mlp {
            FeedForward::Dense(m) => m.forward(&h)?,
            FeedForward::Routed(m) => m.forward(&h)?,
        };
        x + match &self.output_norms {
            Some((_, norm)) => norm.forward(&h)?,
            None => h,
        }
    }
}

struct Attention<'a> {
    heads: usize,
    kv_heads: usize,
    depth: usize,
    cosine: &'a Tensor,
    sine: &'a Tensor,
    mask: &'a Tensor,
}

fn rotate(x: &Tensor, depth: usize, cosine: &Tensor, sine: &Tensor) -> candle_core::Result<Tensor> {
    let rotary = cosine.dim(D::Minus1)? * 2;
    let left = x.narrow(D::Minus1, 0, rotary / 2)?;
    let right = x.narrow(D::Minus1, rotary / 2, rotary / 2)?;
    let first = (left.broadcast_mul(cosine)? - right.broadcast_mul(sine)?)?;
    let second = (right.broadcast_mul(cosine)? + left.broadcast_mul(sine)?)?;
    let rotated = Tensor::cat(&[&first, &second], D::Minus1)?;
    if rotary == depth {
        Ok(rotated)
    } else {
        Tensor::cat(
            &[rotated, x.narrow(D::Minus1, rotary, depth - rotary)?],
            D::Minus1,
        )
    }
}

impl SelfAttention {
    fn forward(&self, x: &Tensor, attn: &Attention<'_>) -> candle_core::Result<Tensor> {
        let length = x.dim(0)?;
        let split = |projection: Tensor, heads, norm: Option<&Norm>| {
            let x = projection.reshape((length, heads, attn.depth))?;
            let x = match norm {
                Some(norm) => norm.forward(&x)?,
                None => x,
            };
            x.transpose(0, 1)?.contiguous()
        };
        let repeat = |x: Tensor| {
            x.unsqueeze(1)?
                .broadcast_as((
                    attn.kv_heads,
                    attn.heads / attn.kv_heads,
                    length,
                    attn.depth,
                ))?
                .contiguous()?
                .reshape((attn.heads, length, attn.depth))
        };
        let normalized = x;
        let (q, k, v) = match &self.qkv {
            Qkv::Separate(projections) => (
                projections[0].forward(normalized)?,
                projections[1].forward(normalized)?,
                projections[2].forward(normalized)?,
            ),
            Qkv::Packed(projection) => {
                let packed = projection.forward(normalized)?;
                let q_size = attn.heads * attn.depth;
                let kv_size = attn.kv_heads * attn.depth;
                (
                    packed.narrow(1, 0, q_size)?.contiguous()?,
                    packed.narrow(1, q_size, kv_size)?.contiguous()?,
                    packed.narrow(1, q_size + kv_size, kv_size)?.contiguous()?,
                )
            }
        };
        let (q, gate) = if self.gated {
            let q = q.reshape((length, attn.heads, attn.depth * 2))?;
            (
                q.narrow(2, 0, attn.depth)?.contiguous()?,
                Some(
                    q.narrow(2, attn.depth, attn.depth)?
                        .reshape((length, attn.heads * attn.depth))?,
                ),
            )
        } else {
            (q, None)
        };
        let q = split(q, attn.heads, self.q_norm.as_ref())?;
        let k = split(k, attn.kv_heads, self.k_norm.as_ref())?;
        let v = repeat(split(v, attn.kv_heads, None)?)?;
        let q = rotate(&q, attn.depth, attn.cosine, attn.sine)?;
        let k = repeat(rotate(&k, attn.depth, attn.cosine, attn.sine)?)?;
        let scores = softcap((q.matmul(&k.transpose(1, 2)?)? * self.scale)?, self.cap)?;
        let weights = candle_nn::ops::softmax(
            &scores.to_dtype(DType::F32)?.broadcast_add(attn.mask)?,
            D::Minus1,
        )?
        .to_dtype(x.dtype())?;
        let values = weights
            .matmul(&v)?
            .transpose(0, 1)?
            .reshape((length, attn.heads * attn.depth))?;
        let values = match gate {
            Some(gate) => (values * candle_nn::ops::sigmoid(&gate)?)?,
            None => values,
        };
        self.o.forward(&values)
    }
}

impl Mlp {
    fn new(
        weights: &mut Weights,
        path: &str,
        width: usize,
        ff: usize,
        packed: bool,
        activation: Activation,
        bias: bool,
    ) -> Result<Self> {
        let mut linear = |name, input, output| {
            weights.linear(&format!("{path}.{name}"), input, output, bias, true)
        };
        let gate_up = if packed {
            GateUp::Packed(linear("gate_up_proj", width, 2 * ff)?)
        } else {
            GateUp::Separate(Box::new([
                linear("gate_proj", width, ff)?,
                linear("up_proj", width, ff)?,
            ]))
        };
        Ok(Self {
            gate_up,
            down: linear("down_proj", ff, width)?,
            activation,
        })
    }

    fn forward(&self, normalized: &Tensor) -> candle_core::Result<Tensor> {
        let (gate, up) = match &self.gate_up {
            GateUp::Separate(projections) => (
                projections[0].forward(normalized)?,
                projections[1].forward(normalized)?,
            ),
            GateUp::Packed(projection) => projection
                .forward(normalized)?
                .chunk(2, 1)
                .map(|parts| (parts[0].clone(), parts[1].clone()))?,
        };
        let activated = self.activation.forward(&gate)?;
        let hidden = (activated * up)?;
        self.down.forward(&hidden)
    }
}

pub struct Model {
    weights: Weights,
    embedding: Embedding,
    blocks: Vec<Block>,
    norm: Norm,
    embedding_scale: f64,
    head: Linear,
    heads: usize,
    kv_heads: usize,
    depth: usize,
    window: Option<usize>,
    rotary: rotary::RotaryTables,
    output_cap: Option<f64>,
    device: Device,
    dtype: DType,
}

impl Model {
    pub fn new(
        config: &Config,
        tensors: HashMap<String, Tensor>,
        training: Training,
        device: Device,
        dtype: DType,
    ) -> Result<Self> {
        let mut weights = Weights {
            tensors,
            parameters: Vec::new(),
            adapters: HashMap::new(),
            training,
            offset_norm: config.gemma() || config.hybrid(),
        };
        let width = config.hidden_size;
        let dim = config.head_size();
        let heads = config.num_attention_heads;
        let kv_heads = config.kv_heads();
        let prefix = if config.hybrid()
            && weights
                .tensors
                .contains_key("model.language_model.embed_tokens.weight")
        {
            "model.language_model"
        } else {
            "model"
        };
        let embed = weights.tensor(
            &format!("{prefix}.embed_tokens.weight"),
            &[config.vocab_size, width],
        )?;
        let embedding = Embedding::new(embed.clone(), width);
        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let path = format!("{prefix}.layers.{index}");
            let norm_name = |suffix: &str| format!("{path}.{suffix}");
            let eps = config.rms_norm_eps;
            let attention_norm = weights.norm(&norm_name("input_layernorm"), width, eps)?;
            let gemma2 = config.model_type == "gemma2";
            let mlp_norm = weights.norm(
                &norm_name(if gemma2 {
                    "pre_feedforward_layernorm"
                } else {
                    "post_attention_layernorm"
                }),
                width,
                eps,
            )?;
            let output_norms = if gemma2 {
                Some((
                    weights.norm(&norm_name("post_attention_layernorm"), width, eps)?,
                    weights.norm(&norm_name("post_feedforward_layernorm"), width, eps)?,
                ))
            } else {
                None
            };
            let sliding = config.window().is_some()
                && match config.model_type.as_str() {
                    "gemma2" | "qwen2" | "qwen3" => config.layer_types.as_ref().map_or_else(
                        || {
                            if gemma2 {
                                index % 2 == 0
                            } else {
                                index >= config.max_window_layers.unwrap_or(28)
                            }
                        },
                        |layers| layers[index] == "sliding_attention",
                    ),
                    _ => true,
                };
            let mixer = if config.model_type == "kimi_linear"
                && config
                    .layer_types
                    .as_ref()
                    .is_some_and(|l| l[index] == "linear_attention")
            {
                Mixer::Kimi(Box::new(kimi::KimiDelta::new(
                    config,
                    &mut weights,
                    &format!("{path}.self_attn"),
                )?))
            } else if config.mla() {
                Mixer::Latent(Box::new(mla::LatentAttention::new(
                    config,
                    &mut weights,
                    &format!("{path}.self_attn"),
                )?))
            } else if config.hybrid()
                && config
                    .layer_types
                    .as_ref()
                    .context("missing Qwen3.5 layer_types")?[index]
                    == "linear_attention"
            {
                Mixer::Delta(Box::new(delta::DeltaNet::new(
                    config,
                    &mut weights,
                    &format!("{path}.linear_attn"),
                )?))
            } else {
                let (q_norm, k_norm) = if config.model_type == "qwen3" || config.hybrid() {
                    (
                        Some(weights.norm(&norm_name("self_attn.q_norm"), dim, eps)?),
                        Some(weights.norm(&norm_name("self_attn.k_norm"), dim, eps)?),
                    )
                } else {
                    (None, None)
                };
                let mut linear = |suffix, input, output, bias| {
                    weights.linear(&norm_name(suffix), input, output, bias, true)
                };
                let qkv_bias = config.attention_bias || config.model_type == "qwen2";
                let qkv = if config.model_type == "phi3" {
                    Qkv::Packed(linear(
                        "self_attn.qkv_proj",
                        width,
                        (heads + 2 * kv_heads) * dim,
                        false,
                    )?)
                } else {
                    Qkv::Separate(Box::new([
                        linear(
                            "self_attn.q_proj",
                            width,
                            heads * dim * if config.hybrid() { 2 } else { 1 },
                            qkv_bias,
                        )?,
                        linear("self_attn.k_proj", width, kv_heads * dim, qkv_bias)?,
                        linear("self_attn.v_proj", width, kv_heads * dim, qkv_bias)?,
                    ]))
                };
                Mixer::Standard(Box::new(SelfAttention {
                    scale: 1. / config.query_pre_attn_scalar.unwrap_or(dim as f64).sqrt(),
                    cap: config.attn_logit_softcapping,
                    gated: config.hybrid(),
                    qkv,
                    q_norm,
                    k_norm,
                    o: linear(
                        "self_attn.o_proj",
                        heads * dim,
                        width,
                        config.attention_bias && config.model_type != "qwen2",
                    )?,
                }))
            };
            let first_dense = config
                .extra
                .get("first_k_dense_replace")
                .and_then(|x| x.as_u64())
                .unwrap_or(match config.model_type.as_str() {
                    "kimi_linear" => 1,
                    "deepseek_v3" | "deepseek_v32" => 3,
                    _ => 0,
                });
            let routed = config
                .mlp_layer_types
                .as_ref()
                .map_or(index as u64 >= first_dense, |layers| {
                    layers[index] == "sparse"
                });
            let mlp = if config.model_type == "mixtral" || (config.mla() && routed) {
                FeedForward::Routed(Box::new(experts::Experts::new(
                    config,
                    &mut weights,
                    &path,
                )?))
            } else {
                let mlp_path = if config.model_type == "kimi_linear"
                    && weights
                        .tensors
                        .contains_key(&format!("{path}.block_sparse_moe.gate_proj.weight"))
                {
                    format!("{path}.block_sparse_moe")
                } else {
                    format!("{path}.mlp")
                };
                FeedForward::Dense(Box::new(Mlp::new(
                    &mut weights,
                    &mlp_path,
                    width,
                    config.intermediate_size,
                    config.model_type == "phi3",
                    config.mlp_activation()?,
                    config.mlp_bias,
                )?))
            };
            blocks.push(Block {
                output_norms,
                sliding,
                attention_norm,
                mlp_norm,
                mixer,
                mlp,
            });
        }
        let norm = weights.norm(&format!("{prefix}.norm"), width, config.rms_norm_eps)?;
        if let Training::Lora { targets, .. } = &weights.training {
            for target in targets {
                let suffix = format!(".{target}.weight");
                ensure!(
                    weights.adapters.keys().any(|key| key.ends_with(&suffix)),
                    "no eligible LoRA projection named {target}"
                );
            }
        }
        let head = if config.tie_word_embeddings {
            // Serialize only the canonical embedding tensor for tied models.
            weights.tensors.remove("lm_head.weight");
            Linear::new(embed, None)
        } else {
            weights
                .linear("lm_head", width, config.vocab_size, false, false)?
                .base
        };
        Ok(Self {
            weights,
            embedding,
            embedding_scale: if config.gemma() {
                (width as f64).sqrt()
            } else {
                1.
            },
            blocks,
            norm,
            head,
            heads,
            kv_heads,
            depth: dim,
            window: config.window(),
            rotary: rotary::RotaryTables::new(config)?,
            output_cap: config.final_logit_softcapping,
            device,
            dtype,
        })
    }

    pub fn parameters(&self) -> &[(String, Var)] {
        &self.weights.parameters
    }

    pub fn forward(&self, ids: &[u32], start: usize) -> Result<Tensor> {
        let length = ids.len();
        ensure!(length > start, "no positions requested");
        let (cosine, sine) = self.rotary.embeddings(length, &self.device, self.dtype)?;
        let mask_for = |window: Option<usize>| {
            let values: Vec<_> = (0..length)
                .flat_map(|row| {
                    (0..length).map(move |col| {
                        if col > row || window.is_some_and(|w| row - col >= w) {
                            f32::NEG_INFINITY
                        } else {
                            0.
                        }
                    })
                })
                .collect();
            Tensor::from_vec(values, (length, length), &self.device)
        };
        let mask = mask_for(None)?;
        let local = match self.window {
            Some(w) if w < length => mask_for(Some(w))?,
            _ => mask.clone(),
        };
        let attention = Attention {
            heads: self.heads,
            kv_heads: self.kv_heads,
            depth: self.depth,
            cosine: &cosine,
            sine: &sine,
            mask: &mask,
        };
        let mut x = self.embedding.forward(&Tensor::new(ids, &self.device)?)?;
        if self.embedding_scale != 1. {
            x = (x * self.embedding_scale)?;
        }
        let local_attention = Attention {
            mask: &local,
            ..attention
        };
        for block in &self.blocks {
            x = block.forward(
                &x,
                if block.sliding {
                    &local_attention
                } else {
                    &attention
                },
            )?;
        }
        let logits = project(
            &self.head,
            &self.norm.forward(&x.narrow(0, start, length - start)?)?,
        )?;
        Ok(softcap(logits, self.output_cap)?.to_dtype(DType::F32)?)
    }

    pub fn save_adapter(&self, base: &Path, dir: &Path, fingerprint: &str) -> Result<()> {
        let Training::Lora { rank, scale, .. } = self.weights.training else {
            return Err(anyhow!("adapter export requires LoRA training"));
        };
        let mut tensors = HashMap::new();
        let mut targets = BTreeSet::new();
        for (name, adapter) in &self.weights.adapters {
            let stem = name
                .strip_suffix(".weight")
                .context("invalid adapter target name")?;
            let module = stem
                .rsplit('.')
                .next()
                .context("missing adapter target module")?;
            targets.insert(module);
            for (part, tensor) in [("A", &adapter.a), ("B", &adapter.b)] {
                tensors.insert(
                    format!("base_model.model.{stem}.lora_{part}.weight"),
                    tensor.detach().to_device(&Device::Cpu)?,
                );
            }
        }
        let config = serde_json::json!({
            "base_model_name_or_path": base, "peft_type": "LORA", "task_type": "CAUSAL_LM",
            "r": rank, "lora_alpha": scale * rank as f64, "lora_dropout": 0.0,
            "target_modules": targets, "bias": "none", "inference_mode": true,
            "fan_in_fan_out": false
        });
        serde_json::to_writer_pretty(File::create(dir.join("adapter_config.json"))?, &config)?;
        save_safetensors(
            &tensors,
            &dir.join("adapter_model.safetensors"),
            Some(fingerprint),
        )
    }

    pub fn save_merged(&self, path: &Path) -> Result<()> {
        let mut tensors = HashMap::with_capacity(self.weights.tensors.len());
        for (name, weight) in &self.weights.tensors {
            let updated = match self.weights.adapters.get(name) {
                Some(adapter) => merge(
                    weight,
                    adapter.a.as_tensor(),
                    adapter.b.as_tensor(),
                    adapter.scale,
                )?,
                None => weight.clone(),
            };
            tensors.insert(name.clone(), updated.detach().to_device(&Device::Cpu)?);
        }
        save_safetensors(&tensors, path, None)
    }
}

pub fn apply_adapter(
    weights: &mut HashMap<String, Tensor>,
    dir: &Path,
    fingerprint: &str,
) -> Result<()> {
    let config: serde_json::Value =
        serde_json::from_reader(File::open(dir.join("adapter_config.json"))?)?;
    ensure!(
        config["peft_type"] == "LORA" && config["bias"] == "none",
        "expected a LoRA adapter with no trainable bias"
    );
    for field in ["use_rslora", "use_dora", "fan_in_fan_out", "lora_bias"] {
        ensure!(
            config[field].is_null() || config[field] == false,
            "unsupported adapter option {field}"
        );
    }
    for field in [
        "rank_pattern",
        "alpha_pattern",
        "modules_to_save",
        "target_parameters",
        "layer_replication",
        "trainable_token_indices",
    ] {
        let value = &config[field];
        ensure!(
            value.is_null()
                || value.as_object().is_some_and(|x| x.is_empty())
                || value.as_array().is_some_and(|x| x.is_empty()),
            "unsupported adapter option {field}"
        );
    }
    let rank = config["r"]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n > 0)
        .context("invalid adapter rank")?;
    let alpha = config["lora_alpha"]
        .as_f64()
        .filter(|n| n.is_finite() && *n > 0.)
        .context("invalid adapter alpha")?;
    let data = std::fs::read(dir.join("adapter_model.safetensors"))?;
    let (_, header) = ::safetensors::SafeTensors::read_metadata(&data)?;
    if let Some(expected) = header
        .metadata()
        .as_ref()
        .and_then(|m| m.get("base_xxh3_128"))
    {
        ensure!(
            expected == fingerprint,
            "adapter was trained on a different base checkpoint"
        );
    }
    let mut tensors = safetensors::load_buffer(&data, &Device::Cpu)?;
    drop(data);
    ensure!(!tensors.is_empty(), "adapter contains no tensors");
    while let Some(key) = tensors.keys().next().cloned() {
        const PREFIX: &str = "base_model.model.";
        let stem = key
            .strip_prefix(PREFIX)
            .and_then(|key| {
                key.strip_suffix(".lora_A.weight")
                    .or_else(|| key.strip_suffix(".lora_B.weight"))
            })
            .with_context(|| format!("unsupported adapter tensor {key}"))?;
        let a = tensors
            .remove(&format!("{PREFIX}{stem}.lora_A.weight"))
            .context("adapter missing A weight")?;
        let b = tensors
            .remove(&format!("{PREFIX}{stem}.lora_B.weight"))
            .context("adapter missing B weight")?;
        let weight = weights
            .get_mut(&format!("{stem}.weight"))
            .with_context(|| format!("adapter has no base weight for {stem}"))?;
        let (output, input) = weight.dims2()?;
        ensure!(
            a.dims() == [rank, input] && b.dims() == [output, rank],
            "adapter shape mismatch for {stem}"
        );
        *weight = merge(weight, &a, &b, alpha / rank as f64)?;
    }
    Ok(())
}

fn merge(weight: &Tensor, a: &Tensor, b: &Tensor, scale: f64) -> Result<Tensor> {
    let convert = |tensor: &Tensor| tensor.to_dtype(DType::F32)?.to_device(weight.device());
    let delta = (convert(b)?.matmul(&convert(a)?)? * scale)?;
    Ok((weight.to_dtype(DType::F32)? + delta)?.to_dtype(weight.dtype())?)
}

pub fn ensure_finite(name: &str, tensor: &Tensor) -> Result<()> {
    let sum = tensor.sum_all()?.to_dtype(DType::F32)?.to_scalar::<f32>()?;
    ensure!(sum.is_finite(), "refusing to save non-finite tensor {name}");
    Ok(())
}

fn save_safetensors(
    tensors: &HashMap<String, Tensor>,
    path: &Path,
    fingerprint: Option<&str>,
) -> Result<()> {
    for (name, tensor) in tensors {
        ensure_finite(name, tensor)?;
    }
    let mut metadata = HashMap::from([("format".to_owned(), "pt".to_owned())]);
    if let Some(hash) = fingerprint {
        metadata.insert("base_xxh3_128".to_owned(), hash.to_owned());
    }
    Ok(::safetensors::serialize_to_file(
        tensors,
        Some(metadata),
        path,
    )?)
}

#[cfg(test)]
mod reference_tests;
