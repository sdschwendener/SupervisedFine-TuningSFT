use super::*;

/// Phi-3 LongRoPE selects a frequency table for the whole sequence, including
/// its prefix. Re-evaluate the choice on every forward pass during decoding.
pub(super) struct RotaryTables {
    short: Vec<f32>,
    long: Option<(usize, Vec<f32>)>,
    amplitude: f64,
}

impl RotaryTables {
    pub(super) fn new(c: &Config) -> Result<Self> {
        let base = c.frequencies()?;
        let mut tables = Self {
            short: base,
            long: None,
            amplitude: 1.,
        };
        if !c.phi_longrope() {
            return Ok(tables);
        }
        let rope = c
            .rope_scaling
            .as_ref()
            .context("missing LongRoPE parameters")?;
        let original = rope
            .get("original_max_position_embeddings")
            .or(c.extra.get("original_max_position_embeddings"))
            .and_then(|v| v.as_u64())
            .unwrap_or(4096) as usize;
        ensure!(original > 1, "invalid original LongRoPE context");
        let table = |name: &str| -> Result<Vec<f32>> {
            let factors = rope[name]
                .as_array()
                .with_context(|| format!("missing LongRoPE {name}"))?;
            ensure!(
                factors.len() == tables.short.len(),
                "LongRoPE {name} must have one factor per frequency"
            );
            factors
                .iter()
                .zip(&tables.short)
                .map(|(v, &f)| {
                    let factor = v
                        .as_f64()
                        .filter(|x| x.is_finite() && *x > 0.)
                        .with_context(|| format!("invalid LongRoPE {name}"))?;
                    Ok((f as f64 / factor) as f32)
                })
                .collect()
        };
        let long = table("long_factor")?;
        tables.short = table("short_factor")?;
        tables.long = Some((original, long));
        let ratio = rope["factor"]
            .as_f64()
            .unwrap_or(c.max_position_embeddings as f64 / original as f64);
        ensure!(
            ratio.is_finite() && ratio > 0.,
            "invalid LongRoPE context factor"
        );
        tables.amplitude = rope["attention_factor"].as_f64().unwrap_or_else(|| {
            if ratio <= 1. {
                1.
            } else {
                (1. + ratio.ln() / (original as f64).ln()).sqrt()
            }
        });
        ensure!(
            tables.amplitude.is_finite() && tables.amplitude > 0.,
            "invalid LongRoPE attention factor"
        );
        Ok(tables)
    }

    pub(super) fn embeddings(
        &self,
        len: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<(Tensor, Tensor)> {
        let frequencies = match &self.long {
            Some((original, long)) if len > *original => long,
            _ => &self.short,
        };
        let angles: Vec<_> = (0..len)
            .flat_map(|p| frequencies.iter().map(move |f| p as f32 * f))
            .collect();
        let angles = Tensor::from_vec(angles, (len, frequencies.len()), device)?;
        Ok((
            (angles.cos()? * self.amplitude)?.to_dtype(dtype)?,
            (angles.sin()? * self.amplitude)?.to_dtype(dtype)?,
        ))
    }
}
