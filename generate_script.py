import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json

def repair_json(text: str) -> str:
    text = text.strip()

    if "{" in text:
        text = text[text.find("{"):]

    if "}" in text:
        text = text[:text.rfind("}") + 1]

    text = text.replace("“", '"').replace("”", '"')
    return text

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"

print("Loading tokenizer ")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading model on GPU ")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
    device_map="auto"
)

prompt = f"""
Generate an educational teaching script.

Topic: {TOPIC}
Subtopic: {SUBTOPIC}

Return content in JSON format using this structure:
{
  "topic": "{TOPIC}",
  "subtopic": "{SUBTOPIC}",
  "learning_objectives": ["string"],
  "scenes": [
    {
      "scene_id": number,
      "slide_title": "string",
      "narration": "string",
      "diagram_type": "string",
      "duration_seconds": number
    }
  ]
}

Generate exactly 5 scenes.
Keep narration simple.
"""

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

print("Generating script ")
outputs = model.generate(
    **inputs,
    max_new_tokens=600,
    temperature=0.3,
    do_sample=True
)

decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("Attempting JSON parsing")

try:
    script_data = json.loads(decoded_output)
    print("JSON parsed successfully (direct).")

except json.JSONDecodeError:
    print("Direct parsing failed. Attempting repair...")

    try:
        repaired_text = repair_json(decoded_output)
        script_data = json.loads(repaired_text)
        print("JSON parsed successfully (after repair).")

    except json.JSONDecodeError:
        print("JSON repair failed.")
        with open("raw_output.txt", "w", encoding="utf-8") as f:
            f.write(decoded_output)
        raise SystemExit("Raw output saved. Fix manually if needed.")

with open("script.json", "w", encoding="utf-8") as f:
    json.dump(script_data, f, indent=2)

print("Script generation completed successfully.")