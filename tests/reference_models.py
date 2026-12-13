"""Generate tiny text checkpoints and independent reference logits.

Requires CPU PyTorch, transformers==5.27.0 and gguf==0.19.0. Run with an empty output directory.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    GemmaConfig, GemmaForCausalLM, Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM,
    Gemma2Config, Gemma2ForCausalLM, Phi3Config, Phi3ForCausalLM,
    KimiLinearConfig, KimiLinearForCausalLM, DeepseekV32Config, DeepseekV32ForCausalLM,
    DeepseekV3Config, DeepseekV3ForCausalLM, MixtralConfig, MixtralForCausalLM,
    Qwen3_5TextConfig, Qwen3_5ForCausalLM, Qwen3_5Config, Qwen3_5ForConditionalGeneration,
)

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
torch.manual_seed(123)
torch.set_num_threads(1)
common = dict(vocab_size=32, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
              bos_token_id=1, eos_token_id=2, use_cache=False)
deepseek = dict(kv_lora_rank=8, qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=6,
                n_group=2, topk_group=1, first_k_dense_replace=1, moe_intermediate_size=12,
                n_routed_experts=8, n_shared_experts=1, num_experts_per_tok=2)
variants = [
    ("qwen3_5_text", Qwen3_5ForCausalLM, Qwen3_5TextConfig(**common, head_dim=8,
        layer_types=["linear_attention", "full_attention"], linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=4, linear_value_head_dim=6,
        linear_conv_kernel_dim=3, rope_parameters={"rope_type":"default", "rope_theta":1000000,
        "partial_rotary_factor":0.5,"mrope_section":[1,1,0]})),
    ("deepseek_v3", DeepseekV3ForCausalLM, DeepseekV3Config(**(common | {"num_key_value_heads": 4}), **deepseek, q_lora_rank=8)),
    # Exercise the direct-query variant of the shared V3 / K2 text architecture.
    ("kimi_k2", DeepseekV3ForCausalLM, DeepseekV3Config(**(common | {"num_key_value_heads": 4}), **deepseek, q_lora_rank=None)),
    ("mixtral", MixtralForCausalLM, MixtralConfig(**common, num_local_experts=4, num_experts_per_tok=2)),
]
wrapped = Qwen3_5Config(text_config=variants[0][2].to_dict(), vision_config={
    "depth":1,"hidden_size":32,"out_hidden_size":32,"intermediate_size":48,"num_heads":4,
    "num_position_embeddings":16,"patch_size":2,"temporal_patch_size":1,"spatial_merge_size":1,
}, image_token_id=29, video_token_id=30, vision_start_token_id=31)
variants.append(("qwen3_5", Qwen3_5ForConditionalGeneration, wrapped))
variants.extend([
    ("gemma2", Gemma2ForCausalLM, Gemma2Config(**common, head_dim=8, sliding_window=3,
        query_pre_attn_scalar=16, attn_logit_softcapping=.5, final_logit_softcapping=.8)),
    ("phi3-longrope", Phi3ForCausalLM, Phi3Config(**common, pad_token_id=0,
        original_max_position_embeddings=4, rope_parameters={"rope_type":"longrope",
        "rope_theta":10000., "original_max_position_embeddings":4,
        "short_factor":[1.,1.5,2.,2.5], "long_factor":[2.,3.,4.,5.]})),
    ("deepseek_v32", DeepseekV32ForCausalLM, DeepseekV32Config(
        **(common | {"num_key_value_heads": 4}), **deepseek, q_lora_rank=8,
        index_head_dim=8, index_n_heads=4, index_topk=2)),
    ("kimi_linear", KimiLinearForCausalLM, KimiLinearConfig(
        **(common | {"num_key_value_heads": 4}), kv_lora_rank=8, q_lora_rank=None,
        qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=6, linear_head_dim=4,
        linear_num_heads=4, linear_conv_kernel_dim=3, num_local_experts=8, pad_token_id=0,
        n_group=2, topk_group=1, num_experts_per_tok=2, moe_intermediate_size=12,
        layer_types=["linear_attention","full_attention"], mlp_layer_types=["sparse","dense"])),
    ("gemma2-erf", Gemma2ForCausalLM, Gemma2Config(**common, head_dim=8, sliding_window=3,
        hidden_activation="gelu", initializer_range=.15)),
    ("gemma", GemmaForCausalLM, GemmaConfig(**common, head_dim=8, initializer_range=.12)),
    ("qwen2-window", Qwen2ForCausalLM, Qwen2Config(**common, use_sliding_window=True,
        sliding_window=3, max_window_layers=1)),
    ("qwen3-window", Qwen3ForCausalLM, Qwen3Config(**common, head_dim=8, use_sliding_window=True,
        sliding_window=3, layer_types=["sliding_attention", "full_attention"])),
])
for name, model_class, config in variants:
    path = root / name
    path.mkdir()
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    model = model_class(config).float().eval()
    # Exercise correction-biased selection with distinct group scores.
    with torch.no_grad():
        for key, tensor in model.named_buffers():
            if key.endswith("e_score_correction_bias"):
                tensor.copy_(torch.linspace(-.01, .01, tensor.numel()))
        ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9]])
    logits = model(input_ids=ids).logits[0].contiguous()
    torch.nn.functional.cross_entropy(logits[3:], torch.tensor([7, 8, 9, 2])).backward()
    gradient = model.get_input_embeddings().weight.grad.detach().contiguous()
    model.save_pretrained(path)
    config_path = path / "config.json"
    raw = json.loads(config_path.read_text())
    if name == "kimi_k2":
        raw["model_type"] = "kimi_k2"
    if name == "gemma":
        raw.pop("tie_word_embeddings", None)
        raw["hidden_act"] = "gelu"
    if name == "qwen2-window":
        raw.pop("layer_types")
    config_path.write_text(json.dumps(raw))
    tensors = {"logits": logits.detach(), "embedding_gradient": gradient}
    if name == "phi3-longrope":
        with torch.no_grad():
            tensors["short_logits"] = model(input_ids=ids[:,:4]).logits[0].contiguous()
    save_file(tensors, path / "reference.safetensors")
    tokenizer = Tokenizer(models.WordLevel({f"t{i}": i for i in range(32)}, unk_token="t0"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path / "tokenizer.json"))

# Produce an interoperable Q8_0 GGUF with the official Python GGUF writer.
# Also evaluate the independent Transformers model on the round-tripped weights.
import gguf
import numpy as np
from safetensors.torch import load_file

base = root / "mixtral"
path = root / "mixtral-gguf"
path.mkdir()
for file in ["config.json", "tokenizer.json"]:
    (path / file).write_bytes((base / file).read_bytes())
writer = gguf.GGUFWriter(path / "model.gguf", "llama")
state = load_file(base / "model.safetensors")
writer.add_block_count(2)
writer.add_embedding_length(32)
writer.add_head_count(4)
writer.add_head_count_kv(2)
names = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
         "lm_head.weight": "output.weight"}
modules = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
           "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
           "block_sparse_moe.gate": "ffn_gate_inp", "input_layernorm": "attn_norm",
           "post_attention_layernorm": "ffn_norm"}

def write_weight(writer, name, array):
    if array.ndim > 1 and array.shape[-1] % 32 == 0:
        quant = gguf.GGMLQuantizationType.Q8_0
        packed = gguf.quantize(array.copy(), quant)
        writer.add_tensor(name, packed, raw_dtype=quant)
        return gguf.dequantize(packed, quant)
    writer.add_tensor(name, array.copy())
    return array

for name, tensor in list(state.items()):
    data = tensor.numpy()
    if name in names:
        state[name] = torch.from_numpy(write_weight(writer, names[name], data))
        continue
    layer, module = name.split(".", 3)[2:]
    module = module.removesuffix(".weight")
    if ".experts." in module:
        continue
    if module in ("self_attn.q_proj", "self_attn.k_proj"):
        heads = 4 if module == "self_attn.q_proj" else 2
        data = data.reshape(heads, 2, -1, 32).swapaxes(1, 2).reshape(data.shape)
        data = write_weight(writer, f"blk.{layer}.{modules[module]}.weight", data)
        data = data.reshape(heads, -1, 2, 32).swapaxes(1, 2).reshape(data.shape)
    else:
        data = write_weight(writer, f"blk.{layer}.{modules[module]}.weight", data)
    state[name] = torch.from_numpy(data.copy())
for layer in range(2):
    for part, kind in [("w1","gate"), ("w2","down"), ("w3","up")]:
        keys = [f"model.layers.{layer}.block_sparse_moe.experts.{i}.{part}.weight" for i in range(4)]
        data = np.stack([state[key].numpy() for key in keys])
        data = write_weight(writer, f"blk.{layer}.ffn_{kind}_exps.weight", data)
        state.update({key: torch.from_numpy(data[i]) for i, key in enumerate(keys)})
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
save_file(state, path / "model.safetensors", metadata={"format":"pt"})
reference = MixtralForCausalLM.from_pretrained(path, attn_implementation="eager", experts_implementation="eager")
logits = reference(input_ids=ids).logits[0].contiguous()
torch.nn.functional.cross_entropy(logits[3:], torch.tensor([7, 8, 9, 2])).backward()
save_file({"logits": logits.detach(), "embedding_gradient": reference.get_input_embeddings().weight.grad},
          path / "reference.safetensors")
(path / "model.safetensors").unlink()

# Use gguf-py's architecture mappings for Gemma and Phi-3. Transformers
# evaluates the exact representable weights after Q8_0 rounding.
for family, arch, model_cls in [
    ("gemma", gguf.MODEL_ARCH.GEMMA, GemmaForCausalLM),
    ("gemma2", gguf.MODEL_ARCH.GEMMA2, Gemma2ForCausalLM),
    ("phi3-longrope", gguf.MODEL_ARCH.PHI3, Phi3ForCausalLM),
]:
    base = root / family
    path = root / f"{family}-gguf"
    path.mkdir()
    for file in ("config.json", "tokenizer.json"):
        (path / file).write_bytes((base / file).read_bytes())
    config = json.loads((base / "config.json").read_text())
    writer = gguf.GGUFWriter(path / "model.gguf", gguf.MODEL_ARCH_NAMES[arch])
    writer.add_block_count(config["num_hidden_layers"])
    writer.add_embedding_length(config["hidden_size"])
    writer.add_head_count(config["num_attention_heads"])
    writer.add_head_count_kv(config["num_key_value_heads"])
    mapping = gguf.get_tensor_name_map(arch, config["num_hidden_layers"])
    state = load_file(base / "model.safetensors")
    for key, tensor in state.items():
        name = mapping.get_name(key, try_suffixes=(".weight",))
        assert name is not None, key
        data = tensor.numpy()
        if family.startswith("gemma") and key.endswith("norm.weight"):
            data = write_weight(writer, name, data + 1) - 1
        elif name == "blk.1.attn_qkv.weight":
            # Exercise both supported Phi-3 QKV layouts in the same model.
            h = config["hidden_size"] // config["num_attention_heads"]
            q_rows, kv_rows = (h * config[k] for k in ("num_attention_heads", "num_key_value_heads"))
            matrices = np.split(data, [q_rows, q_rows + kv_rows], axis=0)
            data = np.concatenate([write_weight(writer, f"blk.1.attn_{part}.weight", matrix)
                                   for part, matrix in zip(("q", "k", "v"), matrices)])
        else:
            data = write_weight(writer, name, data)
        state[key] = torch.from_numpy(data.copy())
    if arch == gguf.MODEL_ARCH.PHI3:
        for length in ("short", "long"):
            factors = config["rope_parameters"][f"{length}_factor"]
            writer.add_tensor(f"rope_factors_{length}.weight", np.array(factors, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    reference = model_cls.from_pretrained(base, attn_implementation="eager").eval()
    missing, extra = reference.load_state_dict(state, strict=False)
    assert not extra and set(missing) <= {"lm_head.weight"} and (not missing or reference.config.tie_word_embeddings)
    logits = reference(input_ids=ids).logits[0].contiguous()
    torch.nn.functional.cross_entropy(logits[3:], torch.tensor([7, 8, 9, 2])).backward()
    tensors = {"logits": logits.detach(), "embedding_gradient": reference.get_input_embeddings().weight.grad}
    if arch == gguf.MODEL_ARCH.PHI3:
        tensors["short_logits"] = reference(input_ids=ids[:,:4]).logits[0].detach().contiguous()
    save_file(tensors, path / "reference.safetensors")

# Use independent block scaling and place inverse scales in a separate shard.
source = root / "deepseek_v3"
path = root / "deepseek_v3-fp8"
path.mkdir()
config = json.loads((source / "config.json").read_text())
config["rope_parameters"] = {"rope_type":"yarn", "rope_theta":10000., "factor":4.,
                             "original_max_position_embeddings":16, "mscale":1., "mscale_all_dim":1.}
(path / "config.json").write_text(json.dumps(config))
(path / "tokenizer.json").write_bytes((source / "tokenizer.json").read_bytes())
state = load_file(source / "model.safetensors")
quantized, scales = {}, {}
for key, weight in state.items():
    if weight.ndim == 2 and key.endswith("proj.weight"):
        rows, cols = weight.shape
        grid = torch.rand((rows + 7)//8, (cols + 7)//8) * .01 + .001
        expanded = grid.repeat_interleave(8, 0).repeat_interleave(8, 1)[:rows, :cols]
        quantized[key] = (weight / expanded).to(torch.float8_e4m3fn)
        scales[key + "_scale_inv"] = grid
        state[key] = quantized[key].float() * expanded
    else:
        quantized[key] = weight
save_file(state, path / "model.safetensors", metadata={"format":"pt"})
reference = DeepseekV3ForCausalLM.from_pretrained(path, attn_implementation="eager", experts_implementation="eager")
logits = reference(input_ids=ids).logits[0].contiguous()
torch.nn.functional.cross_entropy(logits[3:], torch.tensor([7, 8, 9, 2])).backward()
save_file({"logits": logits.detach(), "embedding_gradient": reference.get_input_embeddings().weight.grad},
          path / "reference.safetensors")
(path / "model.safetensors").unlink()
index = {}
for shard, tensors in [("weights.safetensors",quantized), ("scales.safetensors",scales)]:
    save_file(tensors, path / shard)
    index.update(dict.fromkeys(tensors, shard))
(path / "model.safetensors.index.json").write_text(json.dumps({"weight_map":index}))
config["quantization_config"] = {"quant_method":"fp8", "fmt":"e4m3", "weight_block_size":[8,8]}
(path / "config.json").write_text(json.dumps(config))
