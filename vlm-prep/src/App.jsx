import { useState } from "react";

const curriculum = [
  {
    day: 1,
    title: "Environment & Foundations",
    theme: "Get your hands dirty fast",
    setup: [
      {
        label: "Google Colab Setup",
        steps: [
          "Open colab.research.google.com → New notebook",
          "Runtime → Change runtime type → T4 GPU (free tier)",
          "Check GPU: !nvidia-smi",
          "Check RAM: !cat /proc/meminfo | grep MemTotal",
        ],
      },
      {
        label: "Core Library Install Block",
        code: `!pip install -q transformers datasets peft accelerate bitsandbytes
!pip install -q torch torchvision pillow tqdm
!pip install -q huggingface_hub

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")`,
      },
    ],
    concepts: [
      {
        name: "Hugging Face transformers",
        why: "The universal API for loading pretrained VLMs",
        keyAPIs: [
          "AutoProcessor.from_pretrained(model_id)",
          "AutoModelForVision2Seq.from_pretrained(model_id)",
          "model.generate(**inputs, max_new_tokens=200)",
        ],
      },
      {
        name: "datasets",
        why: "Efficient dataset loading; works with image+text pairs",
        keyAPIs: [
          "load_dataset('coco', split='train[:1%]')",
          "dataset.map(preprocess_fn, batched=True)",
          "dataset.train_test_split(test_size=0.1)",
        ],
      },
      {
        name: "PIL / torchvision",
        why: "Image I/O, resizing, normalization before model input",
        keyAPIs: [
          "Image.open(path).convert('RGB')",
          "transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])",
        ],
      },
    ],
    assignment: {
      title: "Load and Run a VLM Inference",
      description:
        "Load LLaVA-1.5 (or PaliGemma) from HuggingFace in 4-bit, feed it an image URL, and get a caption back. Print the output.",
      hints: [
        "Use BitsAndBytesConfig for 4-bit quantization to fit in free Colab GPU",
        "processor handles both image and text tokenization together",
        "Use requests + PIL to load an image from a URL",
      ],
      skeleton: `from transformers import AutoProcessor, AutoModelForVision2Seq, BitsAndBytesConfig
from PIL import Image
import requests, torch

model_id = "llava-hf/llava-1.5-7b-hf"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForVision2Seq.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
)

# Load an image
url = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/43/Cute_dog.jpg/1280px-Cute_dog.jpg"
image = Image.open(requests.get(url, stream=True).raw)

# Build prompt
prompt = "USER: <image>\\nDescribe this image in one sentence.\\nASSISTANT:"
inputs = processor(text=prompt, images=image, return_tensors="pt").to("cuda")

# Generate
with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=100)
    
print(processor.decode(output[0], skip_special_tokens=True))`,
    },
  },
  {
    day: 2,
    title: "Dataset Prep & LoRA Fine-tuning",
    theme: "The real interview content",
    setup: [],
    concepts: [
      {
        name: "PEFT / LoRA",
        why: "Fine-tune only a small fraction of weights — essential for Colab memory limits",
        keyAPIs: [
          "LoraConfig(r=16, lora_alpha=32, target_modules=['q_proj','v_proj'], lora_dropout=0.05, task_type='CAUSAL_LM')",
          "get_peft_model(model, lora_config)",
          "model.print_trainable_parameters()  # should be ~1-3%",
          "model.save_pretrained('lora_adapter/')  # saves only adapter weights",
        ],
      },
      {
        name: "SFTTrainer / Trainer",
        why: "Wraps the training loop; handles gradient accumulation, logging, checkpointing",
        keyAPIs: [
          "TrainingArguments(output_dir, num_train_epochs=3, per_device_train_batch_size=2, gradient_accumulation_steps=4, learning_rate=2e-4, fp16=True)",
          "Trainer(model, args, train_dataset, eval_dataset, data_collator)",
          "trainer.train()",
          "trainer.evaluate()",
        ],
      },
      {
        name: "Data formatting for VLMs",
        why: "Each model expects a specific prompt template — getting this wrong silently hurts quality",
        keyAPIs: [
          "processor.apply_chat_template(messages, tokenize=False)  # for chat models",
          "DataCollatorForSeq2Seq(processor.tokenizer, model)  # for batched padding",
          "labels = input_ids.clone(); labels[labels == tokenizer.pad_token_id] = -100  # ignore pad in loss",
        ],
      },
      {
        name: "bitsandbytes",
        why: "4-bit / 8-bit quantization to fit large models in 16GB GPU",
        keyAPIs: [
          "BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)",
          "prepare_model_for_kbit_training(model)  # required before LoRA on quantized models",
        ],
      },
    ],
    assignment: {
      title: "Fine-tune a VLM on a Small Image-Caption Dataset",
      description:
        "Use the 'nlphuji/flickr30k' dataset (or any small VQA dataset). Take 500 samples, format them into the model's chat template, apply LoRA, and run 1 epoch of training. Log the training loss.",
      hints: [
        "call prepare_model_for_kbit_training(model) BEFORE get_peft_model()",
        "gradient_checkpointing=True saves memory but disable model.eval() caching",
        "Use gradient_accumulation_steps=4 with batch_size=2 to simulate batch of 8",
        "Watch for OOM: reduce batch size, enable fp16, clear cache with torch.cuda.empty_cache()",
      ],
      skeleton: `from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import TrainingArguments, Trainer
from datasets import load_dataset

# Load small dataset slice
dataset = load_dataset("nlphuji/flickr30k", split="test[:500]")

def format_example(example):
    # Format as chat template expected by your model
    messages = [
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Describe this image."}
        ]},
        {"role": "assistant", "content": example["caption"][0]}
    ]
    text = processor.apply_chat_template(messages, tokenize=False)
    return {"text": text, "image": example["image"]}

# Apply LoRA
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Training args
args = TrainingArguments(
    output_dir="vlm_lora_output",
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    save_steps=100,
    report_to="none",
)`,
    },
  },
  {
    day: 3,
    title: "Evaluation, Merging & Deployment",
    theme: "Close the loop",
    setup: [],
    concepts: [
      {
        name: "Evaluation metrics",
        why: "You need to quantitatively answer 'did fine-tuning help?'",
        keyAPIs: [
          "from evaluate import load; bleu = load('bleu'); bleu.compute(predictions=preds, references=refs)",
          "rouge = load('rouge'); rouge.compute(predictions, references)",
          "# For VQA: exact match accuracy on answer tokens",
          "# Perplexity: model.eval(); with torch.no_grad(): loss = model(**inputs).loss; ppl = torch.exp(loss)",
        ],
      },
      {
        name: "Merging LoRA back to base",
        why: "For deployment you want a single merged model, not base + adapter",
        keyAPIs: [
          "from peft import PeftModel",
          "base_model = AutoModelForVision2Seq.from_pretrained(base_id)",
          "peft_model = PeftModel.from_pretrained(base_model, 'lora_adapter/')",
          "merged = peft_model.merge_and_unload()  # merges LoRA weights in-place",
          "merged.save_pretrained('merged_model/')",
        ],
      },
      {
        name: "HuggingFace Hub",
        why: "Save your fine-tuned model so it persists after Colab session ends",
        keyAPIs: [
          "from huggingface_hub import login; login(token='hf_...')",
          "model.push_to_hub('your-username/my-vlm-finetuned')",
          "processor.push_to_hub('your-username/my-vlm-finetuned')",
          "# Or just: trainer.push_to_hub()",
        ],
      },
      {
        name: "Gradio (bonus)",
        why: "Quick demo UI you can share — interviewers love seeing it work",
        keyAPIs: [
          "import gradio as gr",
          "def predict(image, question): ...  # return model output",
          "gr.Interface(fn=predict, inputs=[gr.Image(), gr.Textbox()], outputs='text').launch(share=True)",
        ],
      },
    ],
    assignment: {
      title: "Evaluate, Save, and Demo Your Fine-tuned Model",
      description:
        "Run BLEU and ROUGE scores on 50 held-out examples comparing base model vs fine-tuned. Merge the LoRA adapter, push to HuggingFace Hub, and build a 10-line Gradio demo.",
      hints: [
        "Generate predictions with model.generate() in a loop over eval set",
        "Decode predictions with processor.batch_decode(outputs, skip_special_tokens=True)",
        "Strip the prompt from the decoded output before computing metrics",
        "HF Hub is free — create an account and store your model there so it survives session",
      ],
      skeleton: `from evaluate import load
import gradio as gr

bleu = load("bleu")
rouge = load("rouge")

predictions, references = [], []

model.eval()
for example in eval_dataset:
    inputs = processor(...).to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=50)
    pred = processor.decode(out[0], skip_special_tokens=True)
    # strip prompt from pred
    predictions.append(pred)
    references.append([example["caption"]])

print(bleu.compute(predictions=predictions, references=references))
print(rouge.compute(predictions=predictions, references=references))

# Gradio demo
def answer(image, question):
    inputs = processor(text=question, images=image, return_tensors="pt").to("cuda")
    out = model.generate(**inputs, max_new_tokens=100)
    return processor.decode(out[0], skip_special_tokens=True)

gr.Interface(fn=answer, inputs=[gr.Image(type="pil"), "text"], outputs="text").launch(share=True)`,
    },
  },
];

const knowledgeMap = [
  { topic: "What is a VLM?", answer: "Vision-Language Model — a neural network that takes both image pixels and text tokens as input and produces text output. Architecture: vision encoder (ViT or similar) → projection layer → LLM decoder." },
  { topic: "Why LoRA?", answer: "Fine-tuning all weights of a 7B model needs 80GB+ VRAM. LoRA adds tiny low-rank matrices (rank r) to attention layers, training only ~0.1-3% of parameters. Same quality, 10-20x less memory." },
  { topic: "r vs lora_alpha", answer: "r = rank of the low-rank matrices (8, 16, 32 are common). lora_alpha controls scaling: effective_lr = lora_alpha/r. Often set alpha = 2*r." },
  { topic: "4-bit vs 8-bit quant", answer: "4-bit (NF4) cuts VRAM by ~4x vs fp32, 8-bit by ~2x. Use 4-bit for loading 7B on free Colab T4. Quality tradeoff is small. Always use prepare_model_for_kbit_training() before LoRA." },
  { topic: "gradient_accumulation_steps", answer: "Simulates larger batch sizes without extra VRAM. Steps=4, batch=2 → effective batch of 8. The optimizer steps only every N forward passes." },
  { topic: "labels = -100 trick", answer: "CrossEntropyLoss ignores positions where label == -100. Set all prompt token labels to -100 so the model only learns to predict the answer, not replay the question." },
  { topic: "Processor vs Tokenizer", answer: "Processor = tokenizer + image_processor combined. For VLMs, it handles resizing images, applying mean/std normalization, tokenizing text, and aligning them into a single input dict." },
  { topic: "BLEU vs ROUGE", answer: "BLEU: precision-focused, n-gram overlap between prediction and reference. ROUGE: recall-focused. ROUGE-L uses longest common subsequence. Both are imperfect — also eyeball outputs." },
];

export default function VLMPrep() {
  const [activeDay, setActiveDay] = useState(0);
  const [activeTab, setActiveTab] = useState("concepts");
  const [completedItems, setCompletedItems] = useState({});
  const [expandedCard, setExpandedCard] = useState(null);
  const [expandedFact, setExpandedFact] = useState(null);

  const toggleComplete = (key) => {
    setCompletedItems(prev => ({ ...prev, [key]: !prev[key] }));
  };

  const day = curriculum[activeDay];
  const totalItems = curriculum.length * 3;
  const completedCount = Object.values(completedItems).filter(Boolean).length;
  const progress = Math.round((completedCount / totalItems) * 100);

  return (
    <div style={{
      minHeight: "100vh",
      background: "#0a0a0f",
      color: "#e8e6f0",
      fontFamily: "'Courier New', monospace",
      padding: "0",
    }}>
      {/* Header */}
      <div style={{
        borderBottom: "1px solid #2a2a3a",
        padding: "24px 32px 20px",
        display: "flex",
        justifyContent: "space-between",
        alignItems: "flex-start",
        background: "linear-gradient(180deg, #12121f 0%, #0a0a0f 100%)",
      }}>
        <div>
          <div style={{ color: "#5b5bff", fontSize: "11px", letterSpacing: "3px", marginBottom: "6px", textTransform: "uppercase" }}>
            Interview Prep
          </div>
          <h1 style={{ margin: 0, fontSize: "22px", fontWeight: "700", letterSpacing: "-0.5px", color: "#f0eeff" }}>
            VLM Fine-Tuning on Colab
          </h1>
          <div style={{ color: "#666", fontSize: "12px", marginTop: "4px" }}>
            3-day structured curriculum · No AI tools during practice
          </div>
        </div>
        <div style={{ textAlign: "right" }}>
          <div style={{ fontSize: "28px", fontWeight: "700", color: "#5b5bff" }}>{progress}%</div>
          <div style={{ fontSize: "11px", color: "#555", letterSpacing: "1px" }}>PROGRESS</div>
          <div style={{
            width: "120px",
            height: "4px",
            background: "#1a1a2e",
            borderRadius: "2px",
            marginTop: "8px",
            overflow: "hidden",
          }}>
            <div style={{
              width: `${progress}%`,
              height: "100%",
              background: "linear-gradient(90deg, #5b5bff, #a855f7)",
              borderRadius: "2px",
              transition: "width 0.5s ease",
            }} />
          </div>
        </div>
      </div>

      {/* Day Tabs */}
      <div style={{
        display: "flex",
        gap: "0",
        borderBottom: "1px solid #1e1e2e",
        padding: "0 32px",
        background: "#0d0d18",
      }}>
        {curriculum.map((d, i) => (
          <button
            key={i}
            onClick={() => { setActiveDay(i); setActiveTab("concepts"); setExpandedCard(null); }}
            style={{
              background: "none",
              border: "none",
              padding: "14px 24px 12px",
              cursor: "pointer",
              fontSize: "12px",
              letterSpacing: "1px",
              textTransform: "uppercase",
              color: activeDay === i ? "#a78bfa" : "#444",
              borderBottom: activeDay === i ? "2px solid #7c3aed" : "2px solid transparent",
              marginBottom: "-1px",
              transition: "all 0.15s",
              fontFamily: "'Courier New', monospace",
            }}
          >
            Day {d.day} — {d.title}
          </button>
        ))}
        <button
          onClick={() => { setActiveDay(-1); setActiveTab("quickref"); }}
          style={{
            background: "none",
            border: "none",
            padding: "14px 24px 12px",
            cursor: "pointer",
            fontSize: "12px",
            letterSpacing: "1px",
            textTransform: "uppercase",
            color: activeDay === -1 ? "#34d399" : "#444",
            borderBottom: activeDay === -1 ? "2px solid #34d399" : "2px solid transparent",
            marginBottom: "-1px",
            transition: "all 0.15s",
            fontFamily: "'Courier New', monospace",
          }}
        >
          Quick Ref
        </button>
      </div>

      <div style={{ padding: "28px 32px", maxWidth: "960px" }}>

        {/* Quick Reference Panel */}
        {activeDay === -1 && (
          <div>
            <div style={{ color: "#34d399", fontSize: "11px", letterSpacing: "3px", marginBottom: "20px" }}>
              CONCEPTUAL QUICK REFERENCE
            </div>
            <div style={{ display: "grid", gap: "10px" }}>
              {knowledgeMap.map((item, i) => (
                <div
                  key={i}
                  onClick={() => setExpandedFact(expandedFact === i ? null : i)}
                  style={{
                    background: "#0f0f1e",
                    border: "1px solid",
                    borderColor: expandedFact === i ? "#34d399" : "#1e1e30",
                    borderRadius: "6px",
                    padding: "14px 18px",
                    cursor: "pointer",
                    transition: "all 0.15s",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span style={{ fontSize: "13px", fontWeight: "600", color: "#e0ddff" }}>{item.topic}</span>
                    <span style={{ color: "#555", fontSize: "16px" }}>{expandedFact === i ? "−" : "+"}</span>
                  </div>
                  {expandedFact === i && (
                    <div style={{
                      marginTop: "12px",
                      color: "#aaa",
                      fontSize: "12px",
                      lineHeight: "1.7",
                      borderTop: "1px solid #1e1e30",
                      paddingTop: "12px",
                    }}>
                      {item.answer}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Day Content */}
        {activeDay >= 0 && (
          <>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: "24px" }}>
              <div>
                <div style={{ color: "#7c3aed", fontSize: "11px", letterSpacing: "3px", marginBottom: "6px" }}>
                  DAY {day.day}
                </div>
                <h2 style={{ margin: "0 0 4px", fontSize: "20px", color: "#f0eeff" }}>{day.title}</h2>
                <div style={{ color: "#555", fontSize: "12px", fontStyle: "italic" }}>"{day.theme}"</div>
              </div>
            </div>

            {/* Sub-tabs */}
            <div style={{ display: "flex", gap: "4px", marginBottom: "24px" }}>
              {["concepts", "assignment", ...(day.setup.length > 0 ? ["setup"] : [])].map(tab => (
                <button
                  key={tab}
                  onClick={() => setActiveTab(tab)}
                  style={{
                    background: activeTab === tab ? "#1a1a2e" : "none",
                    border: "1px solid",
                    borderColor: activeTab === tab ? "#5b5bff" : "#1e1e2e",
                    color: activeTab === tab ? "#a78bfa" : "#555",
                    padding: "6px 16px",
                    borderRadius: "4px",
                    cursor: "pointer",
                    fontSize: "11px",
                    letterSpacing: "1px",
                    textTransform: "uppercase",
                    fontFamily: "'Courier New', monospace",
                    transition: "all 0.15s",
                  }}
                >
                  {tab}
                </button>
              ))}
            </div>

            {/* Setup Tab */}
            {activeTab === "setup" && day.setup.length > 0 && (
              <div style={{ display: "grid", gap: "16px" }}>
                {day.setup.map((item, i) => (
                  <div key={i} style={{
                    background: "#0f0f1e",
                    border: "1px solid #1e1e30",
                    borderRadius: "8px",
                    padding: "20px",
                  }}>
                    <div style={{ fontSize: "13px", fontWeight: "600", color: "#a78bfa", marginBottom: "14px" }}>
                      {item.label}
                    </div>
                    {item.steps && item.steps.map((step, j) => (
                      <div key={j} style={{ display: "flex", gap: "10px", marginBottom: "8px", alignItems: "flex-start" }}>
                        <span style={{ color: "#5b5bff", fontSize: "11px", marginTop: "2px", minWidth: "16px" }}>{j + 1}.</span>
                        <span style={{ color: "#999", fontSize: "12px", lineHeight: "1.5" }}>{step}</span>
                      </div>
                    ))}
                    {item.code && (
                      <pre style={{
                        background: "#080810",
                        border: "1px solid #1e1e30",
                        borderRadius: "6px",
                        padding: "16px",
                        fontSize: "11px",
                        color: "#7dd3fc",
                        overflowX: "auto",
                        lineHeight: "1.6",
                        margin: "12px 0 0",
                        whiteSpace: "pre-wrap",
                      }}>{item.code}</pre>
                    )}
                  </div>
                ))}
              </div>
            )}

            {/* Concepts Tab */}
            {activeTab === "concepts" && (
              <div style={{ display: "grid", gap: "12px" }}>
                {day.concepts.map((concept, i) => {
                  const key = `day${activeDay}_concept${i}`;
                  const isExpanded = expandedCard === key;
                  return (
                    <div key={i} style={{
                      background: "#0f0f1e",
                      border: "1px solid",
                      borderColor: isExpanded ? "#5b5bff" : "#1e1e30",
                      borderRadius: "8px",
                      overflow: "hidden",
                      transition: "border-color 0.15s",
                    }}>
                      <div
                        onClick={() => setExpandedCard(isExpanded ? null : key)}
                        style={{
                          padding: "16px 20px",
                          cursor: "pointer",
                          display: "flex",
                          justifyContent: "space-between",
                          alignItems: "center",
                        }}
                      >
                        <div>
                          <div style={{ fontSize: "14px", fontWeight: "600", color: "#e0ddff", marginBottom: "3px" }}>
                            {concept.name}
                          </div>
                          <div style={{ fontSize: "11px", color: "#666" }}>{concept.why}</div>
                        </div>
                        <div style={{ display: "flex", gap: "12px", alignItems: "center" }}>
                          <button
                            onClick={(e) => { e.stopPropagation(); toggleComplete(key); }}
                            style={{
                              background: completedItems[key] ? "#14532d" : "#1a1a2e",
                              border: "1px solid",
                              borderColor: completedItems[key] ? "#16a34a" : "#2a2a3a",
                              color: completedItems[key] ? "#4ade80" : "#555",
                              padding: "4px 10px",
                              borderRadius: "4px",
                              cursor: "pointer",
                              fontSize: "10px",
                              letterSpacing: "1px",
                              fontFamily: "'Courier New', monospace",
                            }}
                          >
                            {completedItems[key] ? "✓ DONE" : "MARK DONE"}
                          </button>
                          <span style={{ color: "#444" }}>{isExpanded ? "−" : "+"}</span>
                        </div>
                      </div>
                      {isExpanded && (
                        <div style={{
                          padding: "0 20px 20px",
                          borderTop: "1px solid #1e1e30",
                        }}>
                          <div style={{ color: "#555", fontSize: "11px", letterSpacing: "2px", margin: "14px 0 10px", textTransform: "uppercase" }}>
                            Key APIs to know cold
                          </div>
                          {concept.keyAPIs.map((api, j) => (
                            <div key={j} style={{
                              background: "#080810",
                              border: "1px solid #1e1e30",
                              borderRadius: "4px",
                              padding: "8px 12px",
                              marginBottom: "6px",
                              fontSize: "11px",
                              color: "#7dd3fc",
                              fontFamily: "'Courier New', monospace",
                              lineHeight: "1.5",
                            }}>
                              {api}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            {/* Assignment Tab */}
            {activeTab === "assignment" && (
              <div>
                <div style={{
                  background: "#0f0f1e",
                  border: "1px solid #2a1a4e",
                  borderRadius: "8px",
                  padding: "20px",
                  marginBottom: "16px",
                }}>
                  <div style={{ color: "#a78bfa", fontSize: "11px", letterSpacing: "2px", marginBottom: "8px" }}>
                    ASSIGNMENT — DAY {day.day}
                  </div>
                  <div style={{ fontSize: "16px", fontWeight: "600", color: "#f0eeff", marginBottom: "10px" }}>
                    {day.assignment.title}
                  </div>
                  <div style={{ color: "#999", fontSize: "12px", lineHeight: "1.7" }}>
                    {day.assignment.description}
                  </div>
                  <button
                    onClick={() => toggleComplete(`day${activeDay}_assignment`)}
                    style={{
                      marginTop: "16px",
                      background: completedItems[`day${activeDay}_assignment`] ? "#14532d" : "#1a1a2e",
                      border: "1px solid",
                      borderColor: completedItems[`day${activeDay}_assignment`] ? "#16a34a" : "#2a2a3a",
                      color: completedItems[`day${activeDay}_assignment`] ? "#4ade80" : "#888",
                      padding: "8px 20px",
                      borderRadius: "4px",
                      cursor: "pointer",
                      fontSize: "11px",
                      letterSpacing: "1px",
                      fontFamily: "'Courier New', monospace",
                    }}
                  >
                    {completedItems[`day${activeDay}_assignment`] ? "✓ ASSIGNMENT COMPLETE" : "MARK COMPLETE"}
                  </button>
                </div>

                <div style={{
                  background: "#0f0f1e",
                  border: "1px solid #1a2a1a",
                  borderRadius: "8px",
                  padding: "20px",
                  marginBottom: "16px",
                }}>
                  <div style={{ color: "#4ade80", fontSize: "11px", letterSpacing: "2px", marginBottom: "12px" }}>
                    HINTS (try without first)
                  </div>
                  {day.assignment.hints.map((hint, i) => (
                    <div key={i} style={{ display: "flex", gap: "10px", marginBottom: "8px", alignItems: "flex-start" }}>
                      <span style={{ color: "#4ade80", fontSize: "11px", marginTop: "2px" }}>›</span>
                      <span style={{ color: "#777", fontSize: "12px", lineHeight: "1.6" }}>{hint}</span>
                    </div>
                  ))}
                </div>

                <div style={{
                  background: "#080810",
                  border: "1px solid #1e1e30",
                  borderRadius: "8px",
                  padding: "20px",
                }}>
                  <div style={{ color: "#555", fontSize: "11px", letterSpacing: "2px", marginBottom: "14px" }}>
                    STARTER SKELETON — fill in the blanks
                  </div>
                  <pre style={{
                    fontSize: "11px",
                    color: "#7dd3fc",
                    overflowX: "auto",
                    lineHeight: "1.7",
                    margin: 0,
                    whiteSpace: "pre-wrap",
                  }}>{day.assignment.skeleton}</pre>
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
