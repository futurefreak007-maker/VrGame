import os
import time
import json
import urllib.request
import threading
import torch
from flask import Flask, render_template, request, jsonify
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model

app = Flask(__name__, template_folder=".")

# ==============================================================================
# KONFIGURATION
# ==============================================================================
BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
SUBREDDITS = ["AskReddit", "explainlikeimfive", "CasualConversation", "Showerthoughts"]
POSTS_PER_SUBREDDIT = 20
OUTPUT_DIR = "./reddit_ai_model"

# Globaler Status der KI
ai_state = {
    "status": "idle",        # idle, fetching, training, ready, error
    "progress": "Bereit zum Starten. Klicke auf 'KI jetzt trainieren'.",
    "model": None,
    "tokenizer": None,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


# ==============================================================================
# 1. WISSEN AUS DEM INTERNET SAMMELN (REDDIT & WIKIPEDIA)
# ==============================================================================
def fetch_reddit_conversations(subreddits, limit=20):
    conversations = []
    headers = {"User-Agent": "Mozilla/5.0 (GitHub-Reddit-AI-Bot/1.0)"}

    for sub in subreddits:
        ai_state["progress"] = f"Sammle Reddit-Beiträge aus r/{sub}..."
        url = f"https://www.reddit.com/r/{sub}/hot.json?limit={limit}"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as response:
                data = json.loads(response.read().decode("utf-8"))

            for post in data["data"]["children"]:
                post_data = post["data"]
                if post_data.get("stickied") or post_data.get("over_18"):
                    continue

                title = post_data.get("title", "").strip()
                selftext = post_data.get("selftext", "").strip()
                permalink = post_data.get("permalink", "")

                if permalink:
                    comment_url = f"https://www.reddit.com{permalink}.json?limit=3"
                    c_req = urllib.request.Request(comment_url, headers=headers)
                    with urllib.request.urlopen(c_req, timeout=10) as c_resp:
                        c_data = json.loads(c_resp.read().decode("utf-8"))

                    comments = c_data[1]["data"]["children"]
                    for c in comments:
                        body = c["data"].get("body", "").strip()
                        if body and body not in ("[deleted]", "[removed]") and len(body) > 15:
                            prompt = f"{title} {selftext}".strip()
                            formatted = (
                                f"<|user|>\n{prompt}</s>\n"
                                f"<|assistant|>\n{body}</s>"
                            )
                            conversations.append({"text": formatted})
                            break
                    time.sleep(1.1)
        except Exception as e:
            print(f"Fehler bei r/{sub}: {e}")

    return conversations


def fetch_wikipedia_summaries(topics):
    facts = []
    headers = {"User-Agent": "GitHub-Reddit-AI-Bot/1.0"}
    for topic in topics:
        ai_state["progress"] = f"Lade Wikipedia-Wissen zu '{topic}'..."
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{topic}"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                extract = data.get("extract", "")
                if extract:
                    formatted = (
                        f"<|user|>\nTell me about {topic.replace('_', ' ')}.</s>\n"
                        f"<|assistant|>\n{extract}</s>"
                    )
                    facts.append({"text": formatted})
        except Exception:
            pass
    return facts


# ==============================================================================
# 2. SCHNELLES TRAINING IM HINTERGRUND (LoRA)
# ==============================================================================
def run_training_pipeline():
    try:
        ai_state["status"] = "fetching"
        reddit_data = fetch_reddit_conversations(SUBREDDITS, limit=POSTS_PER_SUBREDDIT)
        wiki_data = fetch_wikipedia_summaries(["Artificial_intelligence", "Internet", "Science", "Technology"])

        # Reddit-Daten doppelt gewichten
        all_data = reddit_data + reddit_data + wiki_data

        if len(all_data) < 5:
            all_data.append({
                "text": "<|user|>\nHey, how are you?</s>\n<|assistant|>\nDoing great! Just browsing Reddit and learning new stuff. What is on your mind?</s>"
            })

        ai_state["status"] = "training"
        ai_state["progress"] = f"Lade Sprachmodell ({BASE_MODEL}) und starte Training mit {len(all_data)} Beispielen..."

        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        device = ai_state["device"]
        dtype = torch.float16 if device == "cuda" else torch.float32

        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
        )
        if device == "cpu":
            model.to(device)

        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)

        dataset = Dataset.from_list(all_data)

        def tokenize_fn(examples):
            return tokenizer(
                examples["text"],
                truncation=True,
                max_length=256,
                padding="max_length",
            )

        tokenized_dataset = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])

        training_args = TrainingArguments(
            output_dir=OUTPUT_DIR,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            num_train_epochs=2,
            learning_rate=2e-4,
            logging_steps=5,
            save_strategy="no",
            fp16=(device == "cuda"),
            report_to="none",
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        )

        ai_state["progress"] = "KI trainiert gerade (das dauert ein paar Minuten)..."
        trainer.train()

        model.eval()
        ai_state["model"] = model
        ai_state["tokenizer"] = tokenizer
        ai_state["status"] = "ready"
        ai_state["progress"] = "Training abgeschlossen! Du kannst jetzt chatten."

    except Exception as e:
        ai_state["status"] = "error"
        ai_state["progress"] = f"Fehler beim Training: {str(e)}"


# ==============================================================================
# 3. WEB-ROUTEN FÜR DIE HTML-OBERFLÄCHE
# ==============================================================================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/train", methods=["POST"])
def start_train():
    if ai_state["status"] in ("fetching", "training"):
        return jsonify({"message": "Training läuft bereits."}), 400
    thread = threading.Thread(target=run_training_pipeline, daemon=True)
    thread.start()
    return jsonify({"message": "Training gestartet!"})


@app.route("/status", methods=["GET"])
def get_status():
    return jsonify({
        "status": ai_state["status"],
        "progress": ai_state["progress"]
    })


@app.route("/chat", methods=["POST"])
def chat():
    if ai_state["status"] != "ready":
        return jsonify({"reply": "Bitte starte zuerst das Training und warte, bis es abgeschlossen ist."})

    data = request.get_json()
    user_message = data.get("message", "").strip()
    if not user_message:
        return jsonify({"reply": "Bitte gib eine Nachricht ein."})

    prompt = f"<|user|>\n{user_message}</s>\n<|assistant|>\n"
    inputs = ai_state["tokenizer"](prompt, return_tensors="pt").to(ai_state["device"])

    with torch.no_grad():
        outputs = ai_state["model"].generate(
            **inputs,
            max_new_tokens=150,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=ai_state["tokenizer"].eos_token_id,
        )

    full_response = ai_state["tokenizer"].decode(outputs[0], skip_special_tokens=True)
    reply = full_response.split("<|assistant|>")[-1].strip()
    return jsonify({"reply": reply})


if __name__ == "__main__":
    print("Öffne im Browser: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
