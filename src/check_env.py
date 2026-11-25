import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| available:", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    print(f"  cuda:{i} ->", torch.cuda.get_device_name(i))

mid = "Qwen/Qwen2.5-0.5B-Instruct"  # tiny, ungated: only tests the pipeline
tok = AutoTokenizer.from_pretrained(mid)
model = AutoModelForCausalLM.from_pretrained(
    mid, device_map="cuda:0",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.bfloat16))

msgs = [{"role": "user", "content":
         "A 58-year-old man presents with crushing chest pain radiating to his left arm. "
         "Assign an ESI triage level from 1 (most urgent) to 5. Answer with a single digit."}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
ids = tok(text, return_tensors="pt").to("cuda:0")
with torch.no_grad():
    logits = model(**ids).logits[0, -1]
digit_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(1, 6)]
probs = torch.softmax(logits[digit_ids].float(), dim=-1).tolist()
print("P(ESI level):", {d: round(p, 3) for d, p in zip(range(1, 6), probs)})
print(f"peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
