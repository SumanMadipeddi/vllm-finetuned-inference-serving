# LLM Fine-Tuning & Deployment Pipeline

Production-grade pipeline for fine-tuning LLMs with LoRA and serving via vLLM, OpenAI-compatible API, and Ollama.

## Architecture

```
Llama 3.1 (Unsloth) → LoRA Fine-Tuning → Merge & Quantize → Multi-Format Export → vLLM/Ollama Serving
```

## Quick Start

```bash
# Setup
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

# Configure
echo "HF_TOKEN=your_token" > .env

# Fine-tune
python main.ipynb

# Serve
vllm serve meta-llama/Meta-Llama-3.1-8B-Instruct --api-key apikeypassword
```

### 1. Fine-Tuning (`main.ipynb`, `main.py`)

**Model**: Llama 3.1 8B (via Unsloth)  
**Technique**: 4-bit quantization (NF4) + LoRA adapters

**Training**: Supervised Fine-Tuning (SFT) with ChatML format  
**Output**: LoRA adapters (~50-100MB)

### 2. Model Merging & Quantization

Merge LoRA adapters with base model and export to multiple quantization formats:

```python
# Merge
base_model = AutoModelForCausalLM.from_pretrained(model_name)
model = PeftModel.from_pretrained(base_model, adapter_path)
merged = model.merge_and_unload()

# Export GGUF (q4_k_m, q5_k_m, q8_0, etc.)
merged.push_to_hub_gguf("your-org/model-name-gguf", tokenizer, quantization)
```

### 3. Serving

#### vLLM (OpenAI-Compatible API)

**HuggingFace Models**:
```bash
vllm serve meta-llama/Meta-Llama-3.1-8B-Instruct --api-key apikeypassword
```

**Fine-Tuned Models** (GGUF):
```bash
vllm serve FineLlama3.1-8B_gguf/unsloth_Q4_K_M.gguf \
  --tokenizer FineLlama3.1-8B_gguf \
  --served-model-name FineLlama3.1-8B \
  --chat-template FineLlama3.1-8B_gguf/chat_template.jinja \
  --api-key apikeypassword
```

**Client** (`run_vllm.ipynb`):
```python
from openai import OpenAI

client = OpenAI(base_url='http://localhost:8000/v1', api_key="apikeypassword")
response = client.chat.completions.create(
    model="FineLlama3.1-8B",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Your query here"}
    ]
)
```

#### Ollama (`ollama-serving.ipynb`)

```bash
# Create Modelfile
cat > Modelfile << EOF
FROM FineLlama3.1-8B_gguf/unsloth_Q4_K_M.gguf
EOF

# Load model
ollama create FineLlama3.1-8B_gguf -f Modelfile

# Serve
ollama serve
ollama run FineLlama3.1-8B_gguf
```

## Requirements

- Python 3.8+
- CUDA 11.8+ (for GPU training/inference)
- 12GB+ VRAM (training), 6GB+ (inference with quantized models)
- HuggingFace account with API token

## Deployment Options

| Method | Throughput | Latency | Use Case |
|--------|-----------|---------|----------|
| vLLM | High | Low | Production API serving |
| Ollama | Medium | Medium | Local development/testing |
| Direct PyTorch | Low | High | Research/debugging |

## References

- [Unsloth](https://github.com/unslothai/unsloth) - Optimized LLM training
- [vLLM](https://docs.vllm.ai/) - High-performance inference
- [LoRA Paper](https://arxiv.org/abs/2106.09685) - Parameter-efficient fine-tuning
- [BitsAndBytes](https://github.com/TimDettmers/bitsandbytes) - Quantization library
