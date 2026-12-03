"""WIP scratch for the deps refresh (DO NOT MERGE to dev). A/B harness: same checkpoint, generate N samples, score with GPT-2 ppl.
Also reports the model's own deterministic loss on a fixed text so forward
pass equivalence across transformers versions can be checked."""

import math
import statistics
import sys

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from pathlib import Path

# Repo-relative: this file lives in <repo>/.claude_notes/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "integration"))
from perplexity import compute_perplexity  # noqa: E402

from forgather.ml.no_init_weights import no_init_weights
from forgather.ml.sharded_checkpoint import find_latest_checkpoint, load_checkpoint
from forgather.ml.utils import default_dtype

model_path = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
dev = "cuda:0"
dtype = torch.bfloat16

tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
with torch.device(dev), default_dtype(dtype=dtype), no_init_weights():
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
load_checkpoint(find_latest_checkpoint(model_path), model, device=dev, strict=True)
model.eval()

fixed = (
    "Once upon a time, there was a little girl named Lily. She loved to play "
    "outside in the sunshine. One day, she saw a big red ball in the park."
)
ids = tok(fixed, return_tensors="pt").input_ids.to(dev)
with torch.no_grad():
    out = model(input_ids=ids, labels=ids, return_dict=True)
print(f"transformers={transformers.__version__} torch={torch.__version__}")
print(f"fixed-text loss: {out.loss.item():.5f}")

prompt = tok("Once upon a time", return_tensors="pt").to(dev)
ppls = []
for seed in range(n):
    torch.manual_seed(seed)
    with torch.no_grad():
        g = model.generate(
            **prompt, do_sample=True, temperature=0.7, max_new_tokens=50,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
    text = tok.decode(g[0], skip_special_tokens=True)
    ppls.append(compute_perplexity(text))
    if seed < 2:
        print(repr(text[:160]))
ppls.sort()
print(
    f"gpt2 ppl over {n}: median={statistics.median(ppls):.1f} "
    f"mean={statistics.mean(ppls):.1f} >500: {sum(p > 500 for p in ppls)}/{n}"
)
