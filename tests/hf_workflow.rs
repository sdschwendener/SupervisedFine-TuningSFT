use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::process::Command;

use anyhow::Result;
use candle_core::{safetensors, Device, Tensor};
use serde_json::json;
use tokenizers::{models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace, Tokenizer};

fn fixture(dir: &Path, family: &str, tied: bool) -> Result<()> {
    fs::create_dir(dir)?;
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": family, "vocab_size": 8, "hidden_size": 8,
            "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
            "num_local_experts": 4, "num_experts_per_tok": 2,
            "num_key_value_heads": 1, "max_position_embeddings": 64, "rms_norm_eps": 1e-5,
            "hidden_act": if family == "gemma" { "gelu_pytorch_tanh" } else { "silu" }, "bos_token_id": 1, "eos_token_id": 2,
            "tie_word_embeddings": tied,
            "sliding_window": if family == "mistral" { Some(2) } else { None },
            "rope_scaling": if family == "llama" {
                json!({"rope_type":"llama3","factor":8,"low_freq_factor":1,"high_freq_factor":4,"original_max_position_embeddings":8192})
            } else { serde_json::Value::Null }
        }))?,
    )?;
    let mut tokenizer = Tokenizer::new(
        WordLevel::builder()
            .unk_token("[UNK]".into())
            .vocab(
                [
                    "[UNK]", "[BOS]", "[EOS]", "learn", "this", "answer", "other", "input",
                ]
                .into_iter()
                .enumerate()
                .map(|(id, token)| (token.to_owned(), id as u32))
                .collect(),
            )
            .build()
            .unwrap(),
    );
    tokenizer.with_pre_tokenizer(Some(Whitespace));
    tokenizer.save(dir.join("tokenizer.json"), false).unwrap();

    let mut tensors = HashMap::new();
    let mut phase = 0;
    let mut tensor = |name: &str, shape: &[usize], value: Option<f32>| -> Result<()> {
        let data: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|i| value.unwrap_or_else(|| ((i * 127 + phase * 311) as f32).sin() * 0.2))
            .collect();
        phase += 1;
        tensors.insert(
            name.to_owned(),
            Tensor::from_vec(data, shape, &Device::Cpu)?,
        );
        Ok(())
    };
    tensor("model.embed_tokens.weight", &[8, 8], None)?;
    tensor("model.norm.weight", &[8], Some(1.))?;
    if !tied {
        tensor("lm_head.weight", &[8, 8], None)?;
    }
    let prefix = "model.layers.0";
    for name in ["input_layernorm", "post_attention_layernorm"] {
        tensor(&format!("{prefix}.{name}.weight"), &[8], Some(1.))?;
    }
    if family == "phi3" {
        tensor(
            &format!("{prefix}.self_attn.qkv_proj.weight"),
            &[16, 8],
            None,
        )?;
        tensor(&format!("{prefix}.mlp.gate_up_proj.weight"), &[32, 8], None)?;
    }
    for (name, output) in [("q", 8), ("k", 4), ("v", 4), ("o", 8)] {
        if family == "phi3" && name != "o" {
            continue;
        }
        tensor(
            &format!("{prefix}.self_attn.{name}_proj.weight"),
            &[output, 8],
            None,
        )?;
        if family == "qwen2" && name != "o" {
            tensor(
                &format!("{prefix}.self_attn.{name}_proj.bias"),
                &[output],
                None,
            )?;
        }
    }
    if family == "qwen3" {
        for name in ["q", "k"] {
            tensor(
                &format!("{prefix}.self_attn.{name}_norm.weight"),
                &[4],
                Some(1.),
            )?;
        }
    }
    if family == "mixtral" {
        tensor(
            &format!("{prefix}.block_sparse_moe.gate.weight"),
            &[4, 8],
            None,
        )?;
        for expert in 0..4 {
            let base = format!("{prefix}.block_sparse_moe.experts.{expert}");
            for (proj, shape) in [("w1", [16, 8]), ("w2", [8, 16]), ("w3", [16, 8])] {
                tensor(&format!("{base}.{proj}.weight"), &shape, None)?;
            }
        }
    } else if family != "phi3" {
        for name in ["gate", "up"] {
            tensor(&format!("{prefix}.mlp.{name}_proj.weight"), &[16, 8], None)?;
        }
    }
    if family != "mixtral" {
        tensor(&format!("{prefix}.mlp.down_proj.weight"), &[8, 16], None)?;
    }

    let mut index = HashMap::new();
    let mut first = HashMap::new();
    let mut second = HashMap::new();
    for (name, tensor) in tensors {
        let (file, shard) = if name.contains(".layers.") {
            ("model-00002-of-00002.safetensors", &mut second)
        } else {
            ("model-00001-of-00002.safetensors", &mut first)
        };
        index.insert(name.clone(), file);
        shard.insert(name, tensor);
    }
    safetensors::save(&first, dir.join("model-00001-of-00002.safetensors"))?;
    safetensors::save(&second, dir.join("model-00002-of-00002.safetensors"))?;
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"weight_map": index}))?,
    )?;
    Ok(())
}

fn cli(command: &str, model: &Path, args: &[&str]) -> String {
    let result = Command::new(env!("CARGO_BIN_EXE_rust-sft"))
        .args(["hf", command, "--model"])
        .arg(model)
        .args(args)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{command} failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stdout).unwrap()
}

fn evaluate(model: &Path, data: &str) -> f64 {
    cli("evaluate", model, &["--data", data])
        .split_whitespace()
        .last()
        .unwrap()
        .parse()
        .unwrap()
}

#[test]
fn trains_and_reloads_hugging_face_models() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let train_file = temp.path().join("train.jsonl");
    let eval_file = temp.path().join("eval.jsonl");
    fs::write(
        &train_file,
        "{\"prompt\":\"learn this\",\"completion\":\"answer\"}\n",
    )?;
    fs::write(
        &eval_file,
        "{\"prompt\":\"other input\",\"completion\":\"answer\"}\n",
    )?;
    let train = train_file.to_str().unwrap();
    let eval = eval_file.to_str().unwrap();

    for (family, tied, lora) in [
        ("qwen2", true, true),
        ("llama", false, false),
        ("mistral", false, true),
        ("qwen3", true, true),
        ("gemma", true, true),
        ("phi3", false, true),
        ("mixtral", false, true),
    ] {
        let base = temp.path().join(family);
        let output = temp.path().join(format!("{family}-trained"));
        fixture(&base, family, tied)?;
        let before = evaluate(&base, train);
        let mut args = vec![
            "--data",
            train,
            "--eval-data",
            eval,
            "--output",
            output.to_str().unwrap(),
            "--epochs",
            "25",
            "--learning-rate",
            "0.03",
        ];
        if lora {
            args.extend(["--lora-rank", "4"]);
        }
        let log = cli("train", &base, &args);
        let after = evaluate(&output, train);
        assert!(after < before, "{family}: {before} -> {after}");
        let reported: f64 = log
            .lines()
            .last()
            .unwrap()
            .split_whitespace()
            .last()
            .unwrap()
            .parse()?;
        let reloaded = evaluate(&output, eval);
        assert!(
            (reported - reloaded).abs() < 0.0003,
            "{family}: merge changed evaluation"
        );
        if lora {
            let updated = safetensors::load(output.join("model.safetensors"), &Device::Cpu)?;
            let original =
                safetensors::load(base.join("model-00001-of-00002.safetensors"), &Device::Cpu)?;
            assert_eq!(
                original["model.embed_tokens.weight"].to_vec2::<f32>()?,
                updated["model.embed_tokens.weight"].to_vec2::<f32>()?
            );
        }
        let prediction = cli(
            "generate",
            &output,
            &["--prompt", "learn this", "--max-new-tokens", "1"],
        );
        assert!(
            !prediction.trim().is_empty(),
            "{family}: training prompt immediately generated EOS"
        );
    }
    Ok(())
}

const EXAMPLES: &str = r#"{"prompt":"learn this","completion":"answer"}
{"prompt":"other input","completion":"other answer"}
{"prompt":"this","completion":"answer"}"#;

#[test]
fn adapter_only_round_trips_against_its_base() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let base = temp.path().join("base");
    let adapter = temp.path().join("adapter");
    let dataset = temp.path().join("train.jsonl");
    fixture(&base, "qwen2", true)?;
    fs::write(&dataset, EXAMPLES)?;
    let dataset = dataset.to_str().unwrap();
    let adapter = adapter.to_str().unwrap();
    let log = cli(
        "train",
        &base,
        &[
            "--data",
            dataset,
            "--eval-data",
            dataset,
            "--output",
            adapter,
            "--adapter-only",
            "--gradient-accumulation-steps",
            "2",
            "--max-grad-norm",
            "1",
            "--lora-rank",
            "4",
            "--epochs",
            "25",
            "--learning-rate",
            "0.03",
        ],
    );
    let expected: f64 = log
        .lines()
        .last()
        .unwrap()
        .split_whitespace()
        .last()
        .unwrap()
        .parse()?;
    let observed: f64 = cli(
        "evaluate",
        &base,
        &["--data", dataset, "--adapter", adapter],
    )
    .split_whitespace()
    .last()
    .unwrap()
    .parse()?;
    assert!((expected - observed).abs() < 0.0003);
    assert!(!Path::new(adapter).join("model.safetensors").exists());
    let merged = temp.path().join("merged");
    cli(
        "merge",
        &base,
        &["--adapter", adapter, "--output", merged.to_str().unwrap()],
    );
    assert_eq!(observed, evaluate(&merged, dataset));
    // Matching names and shapes alone must not allow applying the adapter twice.
    let mismatch = Command::new(env!("CARGO_BIN_EXE_rust-sft"))
        .args(["hf", "evaluate", "--model"])
        .arg(&merged)
        .args(["--data", dataset, "--adapter", adapter])
        .output()?;
    assert!(!mismatch.status.success());
    assert!(String::from_utf8_lossy(&mismatch.stderr).contains("different base checkpoint"));
    Ok(())
}

#[test]
fn resumes_seeded_lora_with_identical_weights() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let base = dir.path().join("base");
    fixture(&base, "qwen2", true)?;
    let data = dir.path().join("train.jsonl");
    fs::write(&data, EXAMPLES)?;
    let state = dir.path().join("state.safetensors");
    let run = |name: &str, epochs: &str, extra: &[&str]| {
        let output = dir.path().join(name);
        let mut args = vec![
            "--data",
            data.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--epochs",
            epochs,
            "--adapter-only",
            "--lora-rank",
            "4",
            "--lora-targets",
            "q_proj,v_proj",
            "--seed",
            "7",
            "--shuffle-seed",
            "8",
            "--gradient-accumulation-steps",
            "2",
            "--max-grad-norm",
            "0.1",
        ];
        args.extend(extra);
        cli("train", &base, &args);
        output.join("adapter_model.safetensors")
    };
    let state = state.to_str().unwrap();
    let expected = run("whole", "3", &[]);
    run("first", "1", &["--checkpoint", state]);
    let resumed = run(
        "last",
        "3",
        &["--resume-from", state, "--checkpoint", state],
    );
    let actual = safetensors::load(resumed, &Device::Cpu)?;
    assert_eq!(actual.len(), 4);
    for (key, value) in safetensors::load(expected, &Device::Cpu)? {
        assert!(key.contains(".q_proj.") || key.contains(".v_proj."));
        assert_eq!(actual[&key].to_vec2::<f32>()?, value.to_vec2::<f32>()?);
    }
    Ok(())
}

#[test]
fn gguf_export_checks_converter_artifact() -> Result<()> {
    use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
    let temp = tempfile::tempdir()?;
    let base = temp.path().join("base");
    fixture(&base, "llama", false)?;
    let source = base.join("test.gguf");
    let tensor = QTensor::quantize(&Tensor::new(&[1.0f32, 2.0], &Device::Cpu)?, GgmlDType::F32)?;
    gguf_file::write(&mut fs::File::create(source)?, &[], &[("test", &tensor)])?;
    let shim = temp.path().join("converter.sh");
    fs::write(
        &shim,
        r#"test "$2 $3 $4" = "--outtype f16 --outfile" || exit 1
cp "$1/test.gguf" "$5"
"#,
    )?;
    let exported = temp.path().join("export.gguf");
    cli(
        "export-gguf",
        &base,
        &[
            "--python",
            "sh",
            "--converter",
            shim.to_str().unwrap(),
            "--output",
            exported.to_str().unwrap(),
        ],
    );
    let content = gguf_file::Content::read(&mut fs::File::open(exported)?)?;
    assert!(content.tensor_infos.contains_key("test"));

    let bad = temp.path().join("bad.gguf");
    let mut command = Command::new(env!("CARGO_BIN_EXE_rust-sft"));
    command
        .args(["hf", "export-gguf", "--model"])
        .arg(&base)
        .args(["--python", "sh", "--converter"])
        .arg(&shim)
        .arg("--output")
        .arg(&bad);
    // Leave a readable header but truncate the tensor payload.
    fs::File::options()
        .write(true)
        .open(base.join("test.gguf"))?
        .set_len(content.tensor_data_offset + 1)?;
    assert!(!command.output()?.status.success());
    assert!(!bad.exists());
    fs::write(&shim, r#"printf invalid > "$5""#)?;
    assert!(!command.output()?.status.success());
    assert!(!bad.exists());
    Ok(())
}
