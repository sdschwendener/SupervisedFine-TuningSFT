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
    const CHUNK: usize = 32;
    if len <= CHUNK || ![q, k, v, beta, decay].iter().any(|t| t.track_op()) {
        return Ok(delta_steps(state, q, k, v, beta, decay)?.0);
    }

    // Checkpoint chunk boundaries. Include the state in both the input and
    // output so backpropagation crosses boundaries without truncating history.
    let features = Tensor::cat(&[q, k, v, &beta.unsqueeze(2)?, decay], 2)?;
    let state_size = state.elem_count();
    let decay_dim = decay.dim(2)?;
    let mut outputs = Vec::new();
    for start in (0..len).step_by(CHUNK) {
        let count = CHUNK.min(len - start);
        let tokens = features.narrow(0, start, count)?;
        let token_shape = tokens.shape().clone();
        let input = Tensor::cat(&[state.flatten_all()?, tokens.flatten_all()?], 0)?;
        let run = move |input: &Tensor| -> candle_core::Result<Tensor> {
            let state = input
                .narrow(0, 0, state_size)?
                .reshape((heads, key_dim, value_dim))?;
            let tokens = input
                .narrow(0, state_size, token_shape.elem_count())?
                .reshape(&token_shape)?;
            let q = tokens.narrow(2, 0, key_dim)?;
            let k = tokens.narrow(2, key_dim, key_dim)?;
            let v = tokens.narrow(2, 2 * key_dim, value_dim)?;
            let gate = 2 * key_dim + value_dim;
            let beta = tokens.narrow(2, gate, 1)?.squeeze(2)?;
            let decay = tokens.narrow(2, gate + 1, decay_dim)?;
            let (output, state) = delta_steps(state, &q, &k, &v, &beta, &decay)?;
            Tensor::cat(&[state.flatten_all()?, output.flatten_all()?], 0)
        };
        let result = run(&input.detach())?;
        let backward = InputGradient(move |x: &Tensor, grad: &Tensor| {
            let x = Var::from_tensor(&x.detach())?;
            let objective = (run(&x)? * grad)?.sum_all()?;
            objective
                .backward()?
                .remove(&x)
                .ok_or_else(|| candle_core::Error::Msg("missing delta gradient".into()))
        });
        let result = input.apply_op2(&result, backward)?;
        state = result.narrow(0, 0, state_size)?;
        outputs.push(result.narrow(0, state_size, count * heads * value_dim)?);
    }
    Tensor::cat(&outputs, 0)?.reshape((len, heads, value_dim))
}

fn delta_steps(
    mut state: Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    beta: &Tensor,
    decay: &Tensor,
) -> candle_core::Result<(Tensor, Tensor)> {
    let len = k.dim(0)?;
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
    Ok((Tensor::stack(&outputs, 0)?, state))
}

#[test]
fn checkpointed_delta_matches_unrolled_gradients() -> Result<()> {
    let device = &Device::Cpu;
    // Two full chunks and a final token, with both Qwen and Kimi decay layouts.
    for channels in [1, 4] {
        let var = |d| Var::rand(0.05f32, 0.3, (65, 2, d), device);
        let (q, k, v, decay) = (var(4)?, var(4)?, var(6)?, var(channels)?);
        let beta = Var::rand(0.1f32, 0.9, (65, 2), device)?;
        let initial = Tensor::zeros((2, 4, 6), DType::F32, device)?;
        let expected = delta_steps(initial, &q, &k, &v, &beta, &decay)?.0;
        let actual = recurrent_delta(&q, &k, &v, &beta, &decay)?;
        let error = |x: &Tensor, y: &Tensor| (x - y)?.abs()?.max_all()?.to_scalar::<f32>();
        assert!(error(&expected, &actual)? < 1e-6);
        let reference = expected.sum_all()?.backward()?;
        let gradients = actual.sum_all()?.backward()?;
        for var in [&q, &k, &v, &beta, &decay] {
            assert!(error(reference.get(var).unwrap(), gradients.get(var).unwrap())? < 1e-6);
        }
    }
    Ok(())
}
