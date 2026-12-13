//! Import common llama.cpp tensor layouts into the differentiable training backend.
use super::*;
use candle_core::quantized::gguf_file::Content;
use std::io::BufReader;

pub fn load(
    path: &Path,
    c: &Config,
    device: &Device,
    dtype: DType,
) -> Result<HashMap<String, Tensor>> {
    let mut reader =
        BufReader::new(File::open(path).with_context(|| format!("open {}", path.display()))?);
    let content = Content::read(&mut reader)?;
    let arch = content
        .metadata
        .get("general.architecture")
        .context("missing GGUF architecture")?
        .to_string()?;
    let expected = match c.model_type.as_str() {
        "llama" | "mistral" | "mixtral" => "llama",
        arch @ ("qwen2" | "qwen3" | "gemma" | "gemma2" | "phi3") => arch,
        other => anyhow::bail!("GGUF import does not support {other}"),
    };
    ensure!(
        arch == expected,
        "GGUF architecture {arch} conflicts with {}",
        c.model_type
    );
    for (field, expected) in [
        ("block_count", c.num_hidden_layers),
        ("embedding_length", c.hidden_size),
        ("attention.head_count", c.num_attention_heads),
        ("attention.head_count_kv", c.kv_heads()),
    ] {
        if let Some(value) = content.metadata.get(&format!("{arch}.{field}")) {
            ensure!(
                value.to_u32()? as usize == expected,
                "GGUF {field} conflicts with config.json"
            );
        }
    }
    let mut weights = HashMap::new();
    for name in content.tensor_infos.keys() {
        let mut tensor = content
            .tensor(&mut reader, name, &Device::Cpu)?
            .dequantize(&Device::Cpu)?;
        let mapped = match name.as_str() {
            "token_embd.weight" => "model.embed_tokens.weight".to_owned(),
            "output_norm.weight" => "model.norm.weight".to_owned(),
            "output.weight" => "lm_head.weight".to_owned(),
            "rope_factors_long.weight" | "rope_factors_short.weight" if c.phi_longrope() => {
                let key = if name == "rope_factors_long.weight" {
                    "long_factor"
                } else {
                    "short_factor"
                };
                let factors = &c
                    .rope_scaling
                    .as_ref()
                    .context("missing LongRoPE configuration")?[key];
                let expected: Vec<f32> = serde_json::from_value(factors.clone())?;
                ensure!(
                    tensor.to_vec1::<f32>()? == expected,
                    "GGUF {key} conflicts with config.json"
                );
                continue;
            }
            // Already represented by config.json's RoPE scaling parameters.
            "rope_freqs.weight"
                if c.rope_scaling
                    .as_ref()
                    .is_some_and(|s| s["rope_type"] == "llama3" || s["type"] == "llama3") =>
            {
                continue
            }
            _ => {
                let fields: Vec<_> = name.split('.').collect();
                ensure!(
                    fields.len() == 4 && fields[0] == "blk",
                    "unsupported GGUF tensor {name}"
                );
                let layer: usize = fields[1].parse()?;
                ensure!(layer < c.num_hidden_layers, "invalid GGUF layer {layer}");
                let suffix = fields[3];
                let module = match fields[2] {
                    "attn_q" | "attn_k" => {
                        let query = fields[2] == "attn_q";
                        if arch == "llama" {
                            let heads = if query {
                                c.num_attention_heads
                            } else {
                                c.kv_heads()
                            };
                            let shape = tensor.shape().clone();
                            let depth = c.head_size();
                            tensor = tensor
                                .reshape((heads, depth / 2, 2, ()))?
                                .transpose(1, 2)?
                                .reshape(shape)?;
                        }
                        if query {
                            "self_attn.q_proj"
                        } else {
                            "self_attn.k_proj"
                        }
                    }
                    "attn_v" => "self_attn.v_proj",
                    "attn_qkv" if arch == "phi3" => "self_attn.qkv_proj",
                    "attn_output" => "self_attn.o_proj",
                    "attn_norm" => "input_layernorm",
                    "ffn_norm" if arch == "gemma2" => "pre_feedforward_layernorm",
                    "ffn_norm" => "post_attention_layernorm",
                    "post_attention_norm" if arch == "gemma2" => "post_attention_layernorm",
                    "post_ffw_norm" if arch == "gemma2" => "post_feedforward_layernorm",
                    "attn_q_norm" => "self_attn.q_norm",
                    "attn_k_norm" => "self_attn.k_norm",
                    "ffn_gate" => "mlp.gate_proj",
                    "ffn_up" if arch == "phi3" => "mlp.gate_up_proj",
                    "ffn_up" => "mlp.up_proj",
                    "ffn_down" => "mlp.down_proj",
                    "ffn_gate_inp" if c.model_type == "mixtral" => "block_sparse_moe.gate",
                    component @ ("ffn_gate_exps" | "ffn_down_exps" | "ffn_up_exps")
                        if c.model_type == "mixtral" =>
                    {
                        let part = match component {
                            "ffn_gate_exps" => "w1",
                            "ffn_down_exps" => "w2",
                            _ => "w3",
                        };
                        ensure!(
                            tensor.dim(0)? == c.size("num_local_experts")? && suffix == "weight",
                            "invalid GGUF experts"
                        );
                        let tensor = tensor.to_dtype(dtype)?.to_device(device)?;
                        for i in 0..tensor.dim(0)? {
                            weights.insert(format!("model.layers.{layer}.block_sparse_moe.experts.{i}.{part}.weight"),tensor.get(i)?);
                        }
                        continue;
                    }
                    _ => anyhow::bail!("unsupported GGUF tensor {name}"),
                };
                format!("model.layers.{layer}.{module}.{suffix}")
            }
        };
        // llama.cpp folds Gemma's unit offset into the serialized RMSNorm weights.
        if c.gemma() && mapped.ends_with("norm.weight") {
            tensor = (tensor - 1.)?;
        }
        weights.insert(mapped, tensor.to_dtype(dtype)?.to_device(device)?);
    }
    if arch == "phi3" {
        for layer in 0..c.num_hidden_layers {
            let prefix = format!("model.layers.{layer}.self_attn");
            let packed = format!("{prefix}.qkv_proj.weight");
            let parts = ["q", "k", "v"].map(|part| format!("{prefix}.{part}_proj.weight"));
            if parts.iter().any(|part| weights.contains_key(part)) {
                ensure!(
                    !weights.contains_key(&packed),
                    "duplicate GGUF QKV layout in layer {layer}"
                );
                let mut projections = Vec::with_capacity(3);
                for (name, heads) in
                    parts
                        .iter()
                        .zip([c.num_attention_heads, c.kv_heads(), c.kv_heads()])
                {
                    let part = weights
                        .remove(name)
                        .with_context(|| format!("missing {name}"))?;
                    ensure!(
                        part.dims() == [heads * c.head_size(), c.hidden_size],
                        "invalid GGUF shape for {name}"
                    );
                    projections.push(part);
                }
                weights.insert(packed, Tensor::cat(&projections, 0)?);
            }
        }
    }
    Ok(weights)
}
