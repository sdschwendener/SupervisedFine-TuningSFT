use super::*;
use candle_nn::{AdamW, Optimizer};

#[test]
#[ignore = "generate reference checkpoints with tests/reference_models.py"]
fn transformers_parity_and_lora() -> Result<()> {
    let root = std::env::var("SFT_REFERENCE_DIR")?;
    let ids = [3u32, 4, 5, 6, 7, 8, 9];
    let targets = [7, 8, 9, 2];
    for family in [
        "gemma",
        "gemma-gguf",
        "qwen2-window",
        "qwen3-window",
        "gemma2",
        "gemma2-erf",
        "gemma2-gguf",
        "phi3-longrope",
        "phi3-longrope-gguf",
        "kimi_linear",
        "deepseek_v32",
        "qwen3_5_text",
        "qwen3_5",
        "deepseek_v3",
        "kimi_k2",
        "mixtral",
        "mixtral-gguf",
        "deepseek_v3-fp8",
    ] {
        let dir = Path::new(&root).join(family);
        let config = Config::load(&dir)?;
        let weights = || {
            if family.ends_with("-gguf") {
                gguf::load(&dir.join("model.gguf"), &config, &Device::Cpu, DType::F32)
            } else {
                load_weights(&dir, &config, &Device::Cpu, DType::F32, None)
            }
        };
        let load = |mode| Model::new(&config, weights()?, mode, Device::Cpu, DType::F32);
        let reference = safetensors::load(dir.join("reference.safetensors"), &Device::Cpu)?;
        let full = load(Training::Full)?;
        let logits = full.forward(&ids, 0)?;
        if family.starts_with("phi3-longrope") {
            let error = (full.forward(&ids[..4], 0)? - &reference["short_logits"])?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            ensure!(error < 2e-5, "short-context LongRoPE error {error}");
        }
        if matches!(family, "kimi_linear" | "deepseek_v32" | "gemma2") {
            for end in [1, 2, 4, 6] {
                let prefix = full.forward(&ids[..end], 0)?;
                let delta = (prefix - logits.narrow(0, 0, end)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                ensure!(
                    delta < 2e-5,
                    "{family}: future tokens affected prefix length {end} by {delta}"
                );
            }
        }
        let error = (&logits - &reference["logits"])?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        ensure!(error < 2e-5, "{family}: logit error {error}");
        let loss = crate::completion_loss(&logits.narrow(0, 3, 4)?, &targets)?;
        let gradients = loss.backward()?;
        let embedding = gradients
            .get(full.embedding.embeddings())
            .context("missing embedding gradient")?;
        let gradient_error = (embedding - &reference["embedding_gradient"])?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        ensure!(
            gradient_error < 4e-5,
            "{family}: gradient error {gradient_error}"
        );
        let model = load(Training::Lora {
            rank: 4,
            scale: 1.,
            targets: vec![],
            seed: Some(123),
        })?;
        let loss = || crate::completion_loss(&model.forward(&ids, 3)?, &targets);
        let initial = loss()?.to_scalar::<f32>()?;
        let vars = model.parameters().iter().map(|(_, v)| v.clone()).collect();
        let mut optimizer = AdamW::new_lr(vars, 0.01)?;
        for _ in 0..12 {
            optimizer.backward_step(&loss()?)?;
        }
        let final_loss = loss()?.to_scalar::<f32>()?;
        ensure!(
            final_loss < initial,
            "{family}: training loss {initial} -> {final_loss}"
        );
        let save = tempfile::tempdir()?;
        model.save_adapter(&dir, save.path(), family)?;
        let mut base = weights()?;
        apply_adapter(&mut base, save.path(), family)?;
        let merged = Model::new(&config, base, Training::Frozen, Device::Cpu, DType::F32)?;
        let delta = (model.forward(&ids, 0)? - merged.forward(&ids, 0)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        ensure!(delta < 2e-4, "{family}: adapter reload error {delta}");
        println!("{family}: max logit error {error:.2e}, max gradient error {gradient_error:.2e}, loss {initial:.4} -> {final_loss:.4}, reload error {delta:.2e}");
    }
    Ok(())
}
