use candle_core::{Device, Result, Tensor, D};
use candle_nn::{
    embedding, layer_norm, linear_no_bias, Embedding, LayerNorm, Linear, Module, VarBuilder,
};

pub const VOCAB: usize = 258;
pub const BOS: u32 = 256;
pub const EOS: u32 = 257;
pub const CONTEXT: usize = 128;
pub const WIDTH: usize = 64;
const HEADS: usize = 4;
const LAYERS: usize = 2;

struct Projection {
    base: Linear,
    adapter: Option<(Linear, Linear, f64)>,
}

impl Projection {
    fn new(
        input: usize,
        output: usize,
        base: VarBuilder,
        adapter: Option<VarBuilder>,
        rank: usize,
        alpha: f64,
    ) -> Result<Self> {
        let base = linear_no_bias(input, output, base)?;
        let adapter = if let Some(vb) = adapter {
            let a = linear_no_bias(input, rank, vb.pp("a"))?;
            let b = Linear::new(
                vb.pp("b")
                    .get_with_hints((output, rank), "weight", candle_nn::Init::Const(0.))?,
                None,
            );
            Some((a, b, alpha / rank as f64))
        } else {
            None
        };
        Ok(Self { base, adapter })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let base = self.base.forward(x)?;
        match &self.adapter {
            Some((a, b, scale)) => base + (b.forward(&a.forward(x)?)? * *scale)?,
            None => Ok(base),
        }
    }
}

struct Block {
    norm: LayerNorm,
    query: Projection,
    key: Projection,
    value: Projection,
    output: Projection,
    mlp_norm: LayerNorm,
    up: Projection,
    down: Projection,
}

impl Block {
    fn forward(&self, x: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (length, _) = x.dims2()?;
        let depth = WIDTH / HEADS;
        let split = |t: Tensor| {
            t.reshape((length, HEADS, depth))?
                .transpose(0, 1)?
                .contiguous()
        };
        let normalized = self.norm.forward(x)?;
        let query = split(self.query.forward(&normalized)?)?;
        let key = split(self.key.forward(&normalized)?)?;
        let value = split(self.value.forward(&normalized)?)?;
        let scores = (query.matmul(&key.transpose(1, 2)?)? / (depth as f64).sqrt())?;
        let weights = candle_nn::ops::softmax(&scores.broadcast_add(mask)?, D::Minus1)?;
        let attention = weights
            .matmul(&value)?
            .transpose(0, 1)?
            .reshape((length, WIDTH))?;
        let x = (x + self.output.forward(&attention)?)?;
        let hidden = self.up.forward(&self.mlp_norm.forward(&x)?)?.gelu_erf()?;
        x + self.down.forward(&hidden)?
    }
}

pub struct Model {
    tokens: Embedding,
    positions: Embedding,
    blocks: Vec<Block>,
    norm: LayerNorm,
    head: Projection,
}

impl Model {
    pub fn new(
        base: VarBuilder,
        adapter: Option<VarBuilder>,
        rank: usize,
        alpha: f64,
    ) -> Result<Self> {
        let project = |path: &str, input, output| {
            Projection::new(
                input,
                output,
                base.pp(path),
                adapter.as_ref().map(|vb| vb.pp(path)),
                rank,
                alpha,
            )
        };
        let mut blocks = Vec::new();
        for index in 0..LAYERS {
            let path = format!("block.{index}");
            let project = |name, input, output| project(&format!("{path}.{name}"), input, output);
            blocks.push(Block {
                norm: layer_norm(WIDTH, 1e-5, base.pp(format!("{path}.norm")))?,
                query: project("query", WIDTH, WIDTH)?,
                key: project("key", WIDTH, WIDTH)?,
                value: project("value", WIDTH, WIDTH)?,
                output: project("output", WIDTH, WIDTH)?,
                mlp_norm: layer_norm(WIDTH, 1e-5, base.pp(format!("{path}.mlp_norm")))?,
                up: project("up", WIDTH, WIDTH * 4)?,
                down: project("down", WIDTH * 4, WIDTH)?,
            });
        }
        Ok(Self {
            tokens: embedding(VOCAB, WIDTH, base.pp("tokens"))?,
            positions: embedding(CONTEXT, WIDTH, base.pp("positions"))?,
            blocks,
            norm: layer_norm(WIDTH, 1e-5, base.pp("norm"))?,
            head: project("head", WIDTH, VOCAB)?,
        })
    }

    pub fn forward(&self, ids: &[u32]) -> Result<Tensor> {
        let device = Device::Cpu;
        let length = ids.len();
        let tokens = Tensor::new(ids, &device)?;
        let positions = Tensor::arange(0u32, length as u32, &device)?;
        let mut x = (self.tokens.forward(&tokens)? + self.positions.forward(&positions)?)?;
        let mask: Vec<f32> = (0..length)
            .flat_map(|row| {
                (0..length).map(move |column| if column > row { f32::NEG_INFINITY } else { 0. })
            })
            .collect();
        let mask = Tensor::from_vec(mask, (length, length), &device)?;
        for block in &self.blocks {
            x = block.forward(&x, &mask)?;
        }
        self.head.forward(&self.norm.forward(&x)?)
    }
}
