"""Fast-dLLM v1 decoding for LLaDA and Dream: the Bitter Lesson paper's decoder.

Settings from DiffuAgent's request_dllm.py: block size 32, threshold 0.9,
steps = gen_length; LLaDA without dual cache (we use the prefix cache), Dream
with dual cache. Dream's threshold only applies with alg="confidence_threshold"
(as in Fast-dLLM's own Dream scripts).

Template anchors are supported through our copies of Fast-dLLM's decoders
(fastdllm_llada_ti.py, fastdllm_dream_ti.py), which differ only in lines
marked "# TI". With the `none` template (no anchors) they behave exactly like
Fast-dLLM, so that run is the reproduction of the paper's baseline.

Needs NVIDIA's Fast-dLLM repo (Apache 2.0) at third_party/Fast-dLLM, pinned:
  git clone https://github.com/NVlabs/Fast-dLLM third_party/Fast-dLLM
  git -C third_party/Fast-dLLM checkout a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b
Fast-dLLM's own model classes are used (they support the KV cache).
"""
import sys
import types
from pathlib import Path

import torch

FAST_DLLM_V1 = Path(__file__).resolve().parents[1] / "third_party/Fast-dLLM/v1"


def add_fast_dllm_to_path(subdir):
    # Fast-dLLM's files import each other as `model...` and `generate`, so their
    # folder must be on sys.path. llada/ and dream/ both have a package called
    # `model`, so only one may be added; run.py loads one model per process.
    path = FAST_DLLM_V1 / subdir
    if not path.is_dir():
        raise SystemExit(f"Fast-dLLM not found at {path}; see decode_fastdllm.py")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def load(model_key, hf_path, revision=None):
    if model_key == "llada":
        add_fast_dllm_to_path("llada")
        from model.modeling_llada import LLaDAModelLM
        model = LLaDAModelLM.from_pretrained(hf_path, trust_remote_code=True,
                                             torch_dtype=torch.bfloat16, revision=revision)
    elif model_key == "dream":
        add_fast_dllm_to_path("dream")
        from model.generation_utils_block import DreamGenerationMixin
        from model.modeling_dream import DreamModel
        import src.fastdllm_dream_ti as fastdllm_dream_ti
        model = DreamModel.from_pretrained(hf_path, trust_remote_code=True,
                                           torch_dtype=torch.bfloat16, revision=revision)
        model.diffusion_generate = types.MethodType(DreamGenerationMixin.diffusion_generate, model)
        model._sample = types.MethodType(fastdllm_dream_ti._sample, model)  # ours: anchors supported
    else:
        raise SystemExit(f"--decoder fastdllm supports llada and dream, not {model_key}")
    return model.to("cuda").eval()


@torch.no_grad()
def generate(model_key, model, prompt_ids, attention_mask, anchor_positions, gen_length=256, steps=256,
             block_length=32, threshold=0.9, cache="default"):
    """anchor_positions: [(pos, token_ids)] anchors (empty for the none template).

    Returns the response token ids, shape (gen_length,).
    """
    if model_key == "llada" and type(model).__name__ != "LLaDAModelLM":
        raise SystemExit("load the model with --decoder fastdllm (Fast-dLLM's LLaDAModelLM), not the HF class")

    add_fast_dllm_to_path(model_key)   # llada or dream: needed before importing Fast-dLLM code
    prompt_length = prompt_ids.shape[1]
    if model_key == "llada":
        import src.fastdllm_llada_ti as fast
        if cache not in ("default", "prefix", "none"):
            raise SystemExit("LLaDA: --cache default/prefix (as in the paper) or none")
        fn = fast.generate if cache == "none" else fast.generate_with_prefix_cache
        x, _nfe = fn(model, prompt_ids, steps=steps, gen_length=gen_length, block_length=block_length,
                     temperature=0.0, remasking="low_confidence", threshold=threshold, anchor_positions=anchor_positions)
        return x[0, prompt_length:]

    # otherwise we use dream
    if cache not in ("default", "dual", "prefix"):
        raise SystemExit("Dream: --cache default/dual (as in the paper) or prefix")
    model._anchor_positions = anchor_positions
    out = model.diffusion_generate(
        prompt_ids, attention_mask=attention_mask, max_new_tokens=gen_length,
        output_history=False, return_dict_in_generate=True, steps=steps,
        temperature=0.0, top_p=None, alg="confidence_threshold", alg_temp=0.0, top_k=None,
        block_length=block_length, threshold=threshold, dual_cache=(cache in ("default", "dual")))
    return out.sequences[0, prompt_length:]