//! Kimi Delta Attention uses a separate decay for each key channel.
use super::*;

pub(super) struct KimiDelta {
    qkv: [Projection; 3],
    kernels: [Tensor; 3],
    forget_down: Projection,
    forget_up: Projection,
    beta: Projection,
    gate_down: Projection,
    gate_up: Projection,
    output: Projection,
    log_a: Tensor,
    dt: Tensor,
    norm_weight: Tensor,
    epsilon: f64,
    heads: usize,
    dim: usize,
}

impl KimiDelta {
    pub(super) fn new(c: &Config, w: &mut Weights, path: &str) -> Result<Self> {
        let heads = c.size("linear_num_heads")?;
        let dim = c.size("linear_head_dim")?;
        let width = c.hidden_size;
        let channels = heads * dim;
        let taps = c.size("linear_conv_kernel_dim")?;
        let mut linear =
            |name, input, output| w.linear(&format!("{path}.{name}"), input, output, false, true);
        Ok(Self {
            qkv: [
                linear("q_proj", width, channels)?,
                linear("k_proj", width, channels)?,
                linear("v_proj", width, channels)?,
            ],
            forget_down: linear("f_a_proj", width, dim)?,
            forget_up: linear("f_b_proj", dim, channels)?,
            beta: linear("b_proj", width, heads)?,
            gate_down: linear("g_a_proj", width, dim)?,
            gate_up: linear("g_b_proj", dim, channels)?,
            output: linear("o_proj", channels, width)?,
            log_a: w.tensor(&format!("{path}.A_log"), &[1, 1, heads, 1])?,
            dt: w.tensor(&format!("{path}.dt_bias"), &[channels])?,
            kernels: {
                let mut kernel =
                    |key| w.tensor(&format!("{path}.{key}_conv1d.weight"), &[channels, 1, taps]);
                [kernel("q")?, kernel("k")?, kernel("v")?]
            },
            norm_weight: w.tensor(&format!("{path}.o_norm.weight"), &[dim])?,
            epsilon: c.rms_norm_eps,
            heads,
            dim,
        })
    }

    pub(super) fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let len = x.dim(0)?;
        let shape = (len, self.heads, self.dim);
        let conv = |index: usize| {
            delta::causal_conv_silu(&self.qkv[index].forward(x)?, &self.kernels[index])?
                .reshape(shape)
        };
        let normalize = |v: Tensor| v.broadcast_div(&(v.sqr()?.sum_keepdim(2)? + 1e-6)?.sqrt()?);
        let q = (normalize(conv(0)?)? / (self.dim as f64).sqrt())?;
        let k = normalize(conv(1)?)?;
        let v = conv(2)?;
        let beta = candle_nn::ops::sigmoid(&self.beta.forward(x)?.to_dtype(DType::F32)?)?;
        let f = self
            .forget_up
            .forward(&self.forget_down.forward(x)?)?
            .to_dtype(DType::F32)?
            .broadcast_add(&self.dt.to_dtype(DType::F32)?)?;
        let rate = self
            .log_a
            .to_dtype(DType::F32)?
            .reshape((1, self.heads, 1))?
            .exp()?
            .neg()?;
        let decay = delta::softplus(&f)?
            .reshape(shape)?
            .broadcast_mul(&rate)?
            .exp()?;
        let state = delta::recurrent_delta(&q, &k, &v, &beta, &decay)?;
        let gate = self
            .gate_up
            .forward(&self.gate_down.forward(x)?)?
            .reshape(shape)?
            .to_dtype(DType::F32)?;
        let state = state.to_dtype(x.dtype())?.to_dtype(DType::F32)?;
        let normed = candle_nn::ops::rms_norm_slow(
            &state,
            &self.norm_weight.to_dtype(DType::F32)?,
            self.epsilon as f32,
        )?;
        let output = (normed * candle_nn::ops::sigmoid(&gate)?)?;
        self.output.forward(
            &output
                .reshape((len, self.heads * self.dim))?
                .to_dtype(x.dtype())?,
        )
    }
}

// Published configs can store the linear-attention dimensions and one-based
// layer numbers in linear_attn_config; Transformers can also serialize flat fields.
pub(super) fn normalize_config(raw: &mut serde_json::Value) -> Result<()> {
    for (source, target) in [
        ("model_max_length", "max_position_embeddings"),
        ("num_experts", "n_routed_experts"),
        ("num_local_experts", "n_routed_experts"),
        ("num_experts_per_token", "num_experts_per_tok"),
        ("num_expert_group", "n_group"),
        ("moe_renormalize", "norm_topk_prob"),
        ("num_shared_experts", "n_shared_experts"),
    ] {
        if raw[target].is_null() && !raw[source].is_null() {
            raw[target] = raw[source].clone();
        }
    }
    let nested = raw["linear_attn_config"].clone();
    for (source, target) in [
        ("head_dim", "linear_head_dim"),
        ("num_heads", "linear_num_heads"),
        ("short_conv_kernel_size", "linear_conv_kernel_dim"),
    ] {
        if !nested[source].is_null() {
            raw[target] = nested[source].clone();
        }
    }
    let layers = raw["num_hidden_layers"]
        .as_u64()
        .context("missing num_hidden_layers")? as usize;
    if raw["layer_types"].is_null() {
        let mut kinds = vec![None; layers];
        if nested["kda_layers"].is_null() && nested["full_attn_layers"].is_null() {
            for (i, kind) in kinds.iter_mut().enumerate() {
                *kind = Some(if i > 0 && i % 4 == 0 {
                    "full_attention"
                } else {
                    "linear_attention"
                });
            }
        } else {
            for (field, kind) in [
                ("full_attn_layers", "full_attention"),
                ("kda_layers", "linear_attention"),
            ] {
                for value in nested[field]
                    .as_array()
                    .with_context(|| format!("missing {field}"))?
                {
                    let layer = value.as_u64().context("invalid Kimi layer number")? as usize;
                    ensure!(
                        (1..=layers).contains(&layer) && kinds[layer - 1].is_none(),
                        "invalid or duplicate Kimi layer {layer}"
                    );
                    kinds[layer - 1] = Some(kind);
                }
            }
            ensure!(
                kinds.iter().all(Option::is_some),
                "incomplete Kimi layer schedule"
            );
        }
        raw["layer_types"] = serde_json::to_value(kinds)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_one_based_layer_schedule_and_rejects_overlap() -> Result<()> {
        let original = serde_json::json!({
            "model_type":"kimi_linear","num_hidden_layers":3,"model_max_length":128,
            "linear_attn_config":{"head_dim":4,"num_heads":2,"short_conv_kernel_size":3,
                "kda_layers":[1,3],"full_attn_layers":[2]}
        });
        let mut valid = original.clone();
        normalize_config(&mut valid)?;
        assert_eq!(
            valid["layer_types"],
            serde_json::json!(["linear_attention", "full_attention", "linear_attention"])
        );
        assert_eq!(valid["max_position_embeddings"], 128);
        assert_eq!(valid["linear_head_dim"], 4);
        let mut invalid = original;
        invalid["linear_attn_config"]["kda_layers"] = serde_json::json!([1, 2]);
        assert!(normalize_config(&mut invalid).is_err());
        Ok(())
    }
}
