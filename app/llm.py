"""Local language model wrapper. Returns None when no model can run, so callers use their stub."""
import os

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
_S = {}


def _load():
    if "ok" in _S:
        return _S["ok"]
    if os.environ.get("FORCE_STUB") == "1":
        _S.update(ok=False)
        return False
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForCausalLM.from_pretrained(MODEL)
        model.eval()
        _S.update(tok=tok, model=model, ok=True)
    except Exception:
        _S.update(ok=False)
    return _S["ok"]


def mode():
    return f"local model {MODEL}" if _load() else "deterministic stub (no local model)"


def generate(prompt, max_new_tokens=64):
    """Greedy decoding (do_sample=False). Returns None if the model is unavailable."""
    if not _load():
        return None
    try:
        import torch
        tok, model = _S["tok"], _S["model"]
        messages = [{"role": "user", "content": prompt}]
        inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    except Exception:
        _S["ok"] = False
        return None
