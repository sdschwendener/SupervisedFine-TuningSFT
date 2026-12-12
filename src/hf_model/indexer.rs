//! DeepSeek V3.2's lightning indexer selects causal key positions for MLA.
//! Token selection is discrete; SFT differentiates through the selected attention.
use super::*;

pub(super) struct Indexer {
    q: Linear,
    k: Linear,
    weights: Linear,
    norm: candle_nn::LayerNorm,
    heads: usize,
    depth: usize,
    budget: usize,
}

impl Indexer {
    pub(super) fn new(c: &Config, w: &Weights, path: &str) -> Result<Self> {
        let heads = c.size("index_n_heads")?;
        let depth = c.size("index_head_dim")?;
        ensure!(
            depth >= c.size("qk_rope_head_dim")?,
            "index_head_dim is smaller than rotary dimension"
        );
        let rank = c.size("q_lora_rank")?;
        let tensor = |name: &str, shape: &[usize]| -> Result<Tensor> {
            let key = format!("{path}.indexer.{name}");
            let tensor = w
                .tensors
                .get(&key)
                .with_context(|| format!("missing tensor {key}"))?;
            ensure!(tensor.dims() == shape, "invalid shape for {key}");
            Ok(tensor.clone())
        };
        Ok(Self {
            q: Linear::new(tensor("wq_b.weight", &[heads * depth, rank])?, None),
            k: Linear::new(tensor("wk.weight", &[depth, c.hidden_size])?, None),
            norm: candle_nn::LayerNorm::new(
                tensor("k_norm.weight", &[depth])?,
                tensor("k_norm.bias", &[depth])?,
                1e-6,
            ),
            weights: Linear::new(
                tensor("weights_proj.weight", &[heads, c.hidden_size])?,
                None,
            ),
            heads,
            depth,
            budget: c.size("index_topk")?,
        })
    }

    pub(super) fn mask(
        &self,
        x: &Tensor,
        residual: &Tensor,
        a: &Attention<'_>,
        amplitude: f64,
    ) -> candle_core::Result<Tensor> {
        let len = x.dim(0)?;
        if len <= self.budget {
            return Ok(a.mask.clone());
        }
        let x = x.detach();
        let cosine = (a.cosine * amplitude)?;
        let sine = (a.sine * amplitude)?;
        let q = self
            .q
            .forward(&residual.detach())?
            .reshape((len, self.heads, self.depth))?
            .transpose(0, 1)?;
        let k = self.norm.forward(&self.k.forward(&x)?)?.unsqueeze(0)?;
        let q = rotate(&q, self.depth, &cosine, &sine)?.to_dtype(DType::F32)?;
        let k = rotate(&k, self.depth, &cosine, &sine)?.to_dtype(DType::F32)?;
        let products = (q.flatten_to(1)?.matmul(&k.squeeze(0)?.t()?)?
            / (self.depth as f64).sqrt())?
        .relu()?
        .reshape((self.heads, len, len))?;
        let weights = (self
            .weights
            .forward(&x.to_dtype(self.weights.weight().dtype())?)?
            .to_dtype(DType::F32)?
            / (self.heads as f64).sqrt())?
        .t()?
        .unsqueeze(2)?;
        let scores = products
            .broadcast_mul(&weights)?
            .sum(0)?
            .broadcast_add(a.mask)?;
        let ids = scores
            .arg_sort_last_dim(false)?
            .narrow(1, 0, self.budget)?
            .contiguous()?;
        let mask = Tensor::full(f32::NEG_INFINITY, (len, len), x.device())?;
        // At short prefixes the ranking also contains masked future tokens.
        // Intersect the selected positions with causality before softmax.
        mask.scatter(
            &ids,
            &Tensor::zeros((len, self.budget), DType::F32, x.device())?,
            1,
        )?
        .broadcast_add(a.mask)
    }
}
