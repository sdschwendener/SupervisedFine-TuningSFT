//! Multi-head latent attention for floating-point DeepSeek V3 and Kimi K2.
use super::*;

enum Query {
    Direct(Projection),
    Compressed(Projection, Norm, Projection),
}

pub(super) struct LatentAttention {
    query: Query,
    indexer: Option<indexer::Indexer>,
    use_rope: bool,
    compress: Projection,
    norm: Norm,
    expand: Projection,
    output: Projection,
    latent: usize,
    plain: usize,
    rotary: usize,
    values: usize,
    interleave: bool,
    attention_scale: f64,
    rope_amplitude: f64,
}

impl LatentAttention {
    pub(super) fn new(c: &Config, w: &mut Weights, path: &str) -> Result<Self> {
        let latent = c.size("kv_lora_rank")?;
        let plain = c.size("qk_nope_head_dim")?;
        let rotary = c.size("qk_rope_head_dim")?;
        let values = c.size("v_head_dim")?;
        let heads = c.num_attention_heads;
        let width = c.hidden_size;
        let qsize = heads * (plain + rotary);
        let name = |key: &str| format!("{path}.{key}");
        let query = if c.extra.get("q_lora_rank").is_none_or(|v| v.is_null()) {
            Query::Direct(w.linear(&name("q_proj"), width, qsize, false, true)?)
        } else {
            let rank = c.size("q_lora_rank")?;
            Query::Compressed(
                w.linear(&name("q_a_proj"), width, rank, c.attention_bias, true)?,
                w.norm(&name("q_a_layernorm"), rank, 1e-6)?,
                w.linear(&name("q_b_proj"), rank, qsize, false, true)?,
            )
        };
        let mut attention_scale = 1. / ((plain + rotary) as f64).sqrt();
        let mut rope_amplitude = 1.;
        if let Some(rope) = &c.rope_scaling {
            if rope["type"] == "yarn" || rope["rope_type"] == "yarn" {
                let factor = rope["factor"].as_f64().context("invalid YaRN factor")?;
                let scale = |m: f64| {
                    if factor > 1. {
                        1. + 0.1 * m * factor.ln()
                    } else {
                        1.
                    }
                };
                let all_dim = rope["mscale_all_dim"].as_f64().unwrap_or(0.);
                let rotary = rope["mscale"].as_f64().unwrap_or(0.);
                let all = scale(all_dim);
                attention_scale *= all * all;
                rope_amplitude = rope["attention_factor"].as_f64().unwrap_or_else(|| {
                    if rotary != 0. && all_dim != 0. {
                        scale(rotary) / all
                    } else {
                        scale(1.)
                    }
                });
            }
        }
        Ok(Self {
            query,
            indexer: if c.model_type == "deepseek_v32" {
                Some(indexer::Indexer::new(c, w, path)?)
            } else {
                None
            },
            use_rope: c.model_type != "kimi_linear",
            compress: w.linear(
                &name("kv_a_proj_with_mqa"),
                width,
                latent + rotary,
                c.attention_bias,
                true,
            )?,
            norm: w.norm(&name("kv_a_layernorm"), latent, 1e-6)?,
            expand: w.linear(
                &name("kv_b_proj"),
                latent,
                heads * (plain + values),
                false,
                true,
            )?,
            output: w.linear(
                &name("o_proj"),
                heads * values,
                width,
                c.attention_bias,
                true,
            )?,
            latent,
            plain,
            rotary,
            values,
            interleave: c
                .extra
                .get("rope_interleave")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
            attention_scale,
            rope_amplitude,
        })
    }

    pub(super) fn forward(&self, x: &Tensor, a: &Attention<'_>) -> candle_core::Result<Tensor> {
        let len = x.dim(0)?;
        let (query, mask) = match &self.query {
            Query::Direct(q) => (q.forward(x)?, a.mask.clone()),
            Query::Compressed(down, norm, up) => {
                let residual = norm.forward(&down.forward(x)?)?;
                let mask = match &self.indexer {
                    Some(indexer) => indexer.mask(x, &residual, a, self.rope_amplitude)?,
                    None => a.mask.clone(),
                };
                (up.forward(&residual)?, mask)
            }
        };
        let query = query
            .reshape((len, a.heads, self.plain + self.rotary))?
            .transpose(0, 1)?;
        let compressed = self.compress.forward(x)?;
        let expanded = self
            .expand
            .forward(&self.norm.forward(&compressed.narrow(1, 0, self.latent)?)?)?
            .reshape((len, a.heads, self.plain + self.values))?
            .transpose(0, 1)?;
        let apply_rope = |v: Tensor| {
            if !self.use_rope {
                return Ok(v);
            }
            let heads = v.dim(0)?;
            let v = if self.interleave {
                v.reshape((heads, len, self.rotary / 2, 2))?
                    .transpose(2, 3)?
                    .reshape((heads, len, self.rotary))?
            } else {
                v
            };
            rotate(&v, self.rotary, a.cosine, a.sine)? * self.rope_amplitude
        };
        let q = Tensor::cat(
            &[
                query.narrow(2, 0, self.plain)?,
                apply_rope(query.narrow(2, self.plain, self.rotary)?)?,
            ],
            2,
        )?;
        let shared = apply_rope(
            compressed
                .narrow(1, self.latent, self.rotary)?
                .unsqueeze(0)?,
        )?;
        let k = Tensor::cat(
            &[
                expanded.narrow(2, 0, self.plain)?,
                shared.broadcast_as((a.heads, len, self.rotary))?,
            ],
            2,
        )?;
        let scores = (q.matmul(&k.transpose(1, 2)?)? * self.attention_scale)?;
        let weights =
            candle_nn::ops::softmax(&scores.to_dtype(DType::F32)?.broadcast_add(&mask)?, 2)?
                .to_dtype(x.dtype())?;
        let v = expanded.narrow(2, self.plain, self.values)?.contiguous()?;
        self.output.forward(
            &weights
                .matmul(&v)?
                .transpose(0, 1)?
                .reshape((len, a.heads * self.values))?,
        )
    }
}
