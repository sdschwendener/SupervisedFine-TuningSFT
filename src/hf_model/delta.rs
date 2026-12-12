//! Text-only gated delta rule. The recurrent formulation uses ordinary autograd
//! operations and resets the state at each example boundary.
use super::*;

pub(super) struct DeltaNet {
    qkv: Projection,
    z: Projection,
    a: Projection,
    b: Projection,
    output: Projection,
    kernel: Tensor,
    log_a: Tensor,
    dt: Tensor,
    norm: RmsNorm,
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
}

impl DeltaNet {
    pub(super) fn new(c: &Config, w: &mut Weights, path: &str) -> Result<Self> {
        let key_heads = c.size("linear_num_key_heads")?;
        let value_heads = c.size("linear_num_value_heads")?;
        ensure!(
            value_heads.is_multiple_of(key_heads),
            "invalid delta head grouping"
        );
        let key_dim = c.size("linear_key_head_dim")?;
        let value_dim = c.size("linear_value_head_dim")?;
        let kernel = c.size("linear_conv_kernel_dim")?;
        let values = value_heads * value_dim;
        let channels = 2 * key_heads * key_dim + values;
        let mut linear =
            |name, input, output| w.linear(&format!("{path}.{name}"), input, output, false, true);
        let width = c.hidden_size;
        Ok(Self {
            qkv: linear("in_proj_qkv", width, channels)?,
            z: linear("in_proj_z", width, values)?,
            b: linear("in_proj_b", width, value_heads)?,
            a: linear("in_proj_a", width, value_heads)?,
            output: linear("out_proj", values, width)?,
            kernel: w.tensor(&format!("{path}.conv1d.weight"), &[channels, 1, kernel])?,
            log_a: w.tensor(&format!("{path}.A_log"), &[value_heads])?,
            dt: w.tensor(&format!("{path}.dt_bias"), &[value_heads])?,
            norm: RmsNorm::new(
                w.tensor(&format!("{path}.norm.weight"), &[value_dim])?,
                c.rms_norm_eps,
            ),
            key_heads,
            value_heads,
            key_dim,
            value_dim,
        })
    }

    pub(super) fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let mixed = self.qkv.forward(x)?;
        let mixed = causal_conv_silu(&mixed, &self.kernel)?;
        let len = x.dim(0)?;
        let keys = self.key_heads * self.key_dim;
        let values = self.value_heads * self.value_dim;
        let normalized = |start| {
            let v = mixed
                .narrow(1, start, keys)?
                .reshape((len, self.key_heads, self.key_dim))?;
            let v = v.broadcast_div(&(v.sqr()?.sum_keepdim(2)? + 1e-6)?.sqrt()?)?;
            v.unsqueeze(2)?
                .broadcast_as((
                    len,
                    self.key_heads,
                    self.value_heads / self.key_heads,
                    self.key_dim,
                ))?
                .contiguous()?
                .reshape((len, self.value_heads, self.key_dim))
        };
        let q = (normalized(0)? / (self.key_dim as f64).sqrt())?;
        let k = normalized(keys)?;
        let v =
            mixed
                .narrow(1, 2 * keys, values)?
                .reshape((len, self.value_heads, self.value_dim))?;
        let beta = candle_nn::ops::sigmoid(&self.b.forward(x)?.to_dtype(DType::F32)?)?;
        let a = self
            .a
            .forward(x)?
            .to_dtype(DType::F32)?
            .broadcast_add(&self.dt.to_dtype(DType::F32)?)?;
        let softplus = softplus(&a)?;
        let decay = softplus
            .broadcast_mul(&self.log_a.to_dtype(DType::F32)?.exp()?.neg()?)?
            .exp()?;
        let y = recurrent_delta(&q, &k, &v, &beta, &decay.unsqueeze(2)?)?.to_dtype(x.dtype())?;
        let z = self
            .z
            .forward(x)?
            .reshape((len, self.value_heads, self.value_dim))?;
        let gated = (self.norm.forward_diff(&y)? * candle_nn::ops::silu(&z)?)?;
        self.output.forward(&gated.reshape((len, values))?)
    }
}

pub(super) fn causal_conv_silu(mixed: &Tensor, kernel: &Tensor) -> candle_core::Result<Tensor> {
    let (len, channels) = mixed.dims2()?;
    let kernel = kernel.squeeze(1)?;
    let taps = kernel.dim(1)?;
    let padded = mixed.pad_with_zeros(0, taps - 1, 0)?;
    let mut conv = mixed.zeros_like()?;
    for tap in 0..taps {
        let coefficient = kernel.narrow(1, tap, 1)?.reshape(channels)?;
        conv = (conv + padded.narrow(0, tap, len)?.broadcast_mul(&coefficient)?)?;
    }
    candle_nn::ops::silu(&conv)?.to_dtype(DType::F32)
}

pub(super) fn softplus(x: &Tensor) -> candle_core::Result<Tensor> {
    x.clamp(0., f32::MAX)? + (x.abs()?.neg()?.exp()? + 1.)?.log()?
}

// decay is [time, heads, 1] for Qwen and [time, heads, key_dim] for Kimi.
pub(super) fn recurrent_delta(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    beta: &Tensor,
    decay: &Tensor,
) -> candle_core::Result<Tensor> {
    let (len, heads, key_dim) = k.dims3()?;
    let value_dim = v.dim(2)?;
    let mut state = Tensor::zeros((heads, key_dim, value_dim), DType::F32, v.device())?;
    let mut outputs = Vec::with_capacity(len);
    for index in 0..len {
        state = state.broadcast_mul(&decay.get(index)?.unsqueeze(2)?)?;
        let key = k.get(index)?.unsqueeze(1)?.contiguous()?;
        let residual = (v.get(index)? - key.matmul(&state.contiguous()?)?.squeeze(1)?)?;
        let change = residual.broadcast_mul(&beta.get(index)?.unsqueeze(1)?)?;
        state = (state + key.transpose(1, 2)?.broadcast_mul(&change.unsqueeze(1)?)?)?;
        outputs.push(
            q.get(index)?
                .unsqueeze(1)?
                .contiguous()?
                .matmul(&state)?
                .squeeze(1)?,
        );
    }
    Tensor::stack(&outputs, 0)
}
