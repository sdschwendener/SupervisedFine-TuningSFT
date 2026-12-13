use super::*;

pub(super) struct Experts {
    gate: Tensor,
    correction: Option<Tensor>,
    experts: Vec<Mlp>,
    shared: Option<Mlp>,
    groups: usize,
    selected_groups: usize,
    top_k: usize,
    normalize: bool,
    scale: f64,
}

impl Experts {
    pub(super) fn new(c: &Config, w: &mut Weights, layer: &str) -> Result<Self> {
        let mixtral = c.model_type == "mixtral";
        let split_experts = mixtral || c.model_type == "kimi_linear";
        let path = format!(
            "{layer}.{}",
            if split_experts {
                "block_sparse_moe"
            } else {
                "mlp"
            }
        );
        let count = c.size(if mixtral {
            "num_local_experts"
        } else {
            "n_routed_experts"
        })?;
        let width = c.hidden_size;
        let ff = if mixtral {
            c.intermediate_size
        } else {
            c.size("moe_intermediate_size")?
        };
        let groups = if mixtral { 1 } else { c.size("n_group")? };
        let selected_groups = if mixtral { 1 } else { c.size("topk_group")? };
        let top_k = c.size("num_experts_per_tok")?;
        ensure!(
            count.is_multiple_of(groups)
                && selected_groups <= groups
                && top_k <= count / groups * selected_groups,
            "invalid MoE routing configuration"
        );
        let gate = w.tensor(&format!("{path}.gate.weight"), &[count, width])?;
        let correction = if mixtral {
            None
        } else {
            let name = format!("{path}.gate.e_score_correction_bias");
            let bias = w
                .tensors
                .get(&name)
                .with_context(|| format!("missing {name}"))?;
            ensure!(bias.dims() == [count], "invalid router correction shape");
            Some(bias.clone())
        };
        let mut experts = Vec::with_capacity(count);
        for i in 0..count {
            let expert = format!("{path}.experts.{i}");
            experts.push(if split_experts {
                let mut linear = |key, input, output| {
                    w.linear(&format!("{expert}.{key}"), input, output, false, true)
                };
                Mlp {
                    gate_up: GateUp::Separate(Box::new([
                        linear("w1", width, ff)?,
                        linear("w3", width, ff)?,
                    ])),
                    down: linear("w2", ff, width)?,
                    activation: Activation::Silu,
                }
            } else {
                Mlp::new(w, &expert, width, ff, false, Activation::Silu, false)?
            });
        }
        let shared = if mixtral {
            None
        } else {
            Some(Mlp::new(
                w,
                &format!("{path}.shared_experts"),
                width,
                ff * c.size("n_shared_experts")?,
                false,
                Activation::Silu,
                false,
            )?)
        };
        Ok(Self {
            gate,
            correction,
            experts,
            shared,
            groups,
            selected_groups,
            top_k,
            normalize: mixtral
                || c.extra
                    .get("norm_topk_prob")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
            scale: c
                .extra
                .get("routed_scaling_factor")
                .and_then(|v| v.as_f64())
                .unwrap_or(match c.model_type.as_str() {
                    "deepseek_v3" | "deepseek_v32" => 2.5,
                    "kimi_linear" => 2.446,
                    _ => 1.,
                }),
        })
    }

    // Only discrete membership is computed on the host. Gather the original scores
    // on-device so gradients flow through the selected mixture coefficients.
    fn select(&self, row: &[f32]) -> Vec<usize> {
        let size = row.len() / self.groups;
        let mut groups: Vec<(usize, f32)> = row
            .chunks_exact(size)
            .enumerate()
            .map(|(i, chunk)| {
                let mut best = f32::NEG_INFINITY;
                let mut second = f32::NEG_INFINITY;
                for &s in chunk {
                    if s > best {
                        second = best;
                        best = s;
                    } else if s > second {
                        second = s;
                    }
                }
                (i, if size == 1 { best } else { best + second })
            })
            .collect();
        groups.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut ids: Vec<usize> = groups[..self.selected_groups]
            .iter()
            .flat_map(|(g, _)| g * size..(g + 1) * size)
            .collect();
        ids.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        ids.truncate(self.top_k);
        ids
    }

    pub(super) fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let logits = x
            .to_dtype(DType::F32)?
            .matmul(&self.gate.to_dtype(DType::F32)?.t()?)?;
        let (scores, choice) = if let Some(bias) = &self.correction {
            let scores = candle_nn::ops::sigmoid(&logits)?;
            let choice = scores.broadcast_add(&bias.to_dtype(DType::F32)?)?;
            (scores, choice)
        } else {
            let scores = candle_nn::ops::softmax(&logits, D::Minus1)?;
            (scores.clone(), scores)
        };
        let len = x.dim(0)?;
        let mut dispatch = vec![Vec::new(); self.experts.len()];
        let mut indices = Vec::with_capacity(len * self.top_k);
        for (token, row) in choice.to_vec2::<f32>()?.iter().enumerate() {
            for (slot, expert) in self.select(row).into_iter().enumerate() {
                indices.push(expert as u32);
                dispatch[expert].push((token as u32, (token * self.top_k + slot) as u32));
            }
        }
        let ids = Tensor::from_vec(indices, (len, self.top_k), x.device())?;
        let mut coefficients = scores.gather(&ids, 1)?;
        if self.normalize {
            coefficients = coefficients.broadcast_div(&(coefficients.sum_keepdim(1)? + 1e-20)?)?;
        }
        let coefficients = (coefficients * self.scale)?
            .flatten_all()?
            .to_dtype(x.dtype())?;
        let mut y = match &self.shared {
            Some(shared) => shared.forward(x)?,
            None => x.zeros_like()?,
        };
        for (expert, positions) in self.experts.iter().zip(dispatch) {
            if positions.is_empty() {
                continue;
            }
            let (tokens, slots): (Vec<u32>, Vec<u32>) = positions.into_iter().unzip();
            let tokens = Tensor::new(tokens.as_slice(), x.device())?;
            let slots = Tensor::new(slots.as_slice(), x.device())?;
            let outputs = expert.forward(&x.index_select(&tokens, 0)?)?;
            let outputs =
                outputs.broadcast_mul(&coefficients.index_select(&slots, 0)?.unsqueeze(1)?)?;
            y = y.index_add(&tokens, &outputs, 0)?;
        }
        Ok(y)
    }
}
