import gradio as gr
import torch
from sentence_transformers import SentenceTransformer

# Load embedding model
MODEL_NAME = "all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)

# Symptom categories mapped to specialists
SYMPTOM_SPECIALIST = {
    "chest pain, heart pressure, rapid heartbeat": "Cardiologist",
    "shortness of breath, wheezing, coughing": "Pulmonologist",
    "fever, flu, weakness": "General Physician",
    "headache, migraine, dizziness": "Neurologist",
    "rash, skin itching, acne": "Dermatologist",
    "stomach pain, diarrhea, nausea": "Gastroenterologist",
    "joint pain, back pain, swelling": "Orthopedic Specialist",
    "sadness, anxiety, mood changes": "Psychiatrist",
    "eye pain, blurred vision, dryness": "Ophthalmologist",
    "ear pain, sore throat, sinus issues": "ENT Specialist",
    "allergy, sneezing, irritation": "Allergist / Immunologist",
}

# Precompute embeddings for the symptom keys
keys = list(SYMPTOM_SPECIALIST.keys())
key_embeddings = torch.tensor(model.encode(keys))  # shape: (N, 384)

def recommend_specialist(user_symptoms, top_k=3):
    user_symptoms = (user_symptoms or "").strip()
    if not user_symptoms:
        return "Please enter one or more symptoms."

    # Encode user input → tensor, shape (1, 384)
    user_emb = torch.tensor(model.encode([user_symptoms]))  

    # Compute cosine similarity correctly
    scores = torch.nn.functional.cosine_similarity(user_emb, key_embeddings, dim=1)
    scores_np = scores.cpu().numpy()

    top_k = min(top_k, len(keys))
    top_idxs = (-scores_np).argsort()[:top_k]

    lines = [f"**You entered:** `{user_symptoms}`\n"]
    lines.append("### 🩺 Top Specialist Recommendations\n")

    for idx in top_idxs:
        specialist = SYMPTOM_SPECIALIST[keys[idx]]
        score = float(scores_np[idx])
        lines.append(
            f"- **{specialist}** — confidence `{score:.2f}`  \n"
            f"  (matched symptoms: `{keys[idx]}`)\n"
        )

    lines.append(
        "\n*This app provides general guidance only and is NOT a medical diagnosis.*"
    )

    return "\n".join(lines)


with gr.Blocks(title="AI Symptom → Specialist Recommender") as demo:
    gr.Markdown("# 🧠 AI Symptom → Specialist Recommender")
    symptoms_input = gr.Textbox(label="Describe your symptoms", lines=3)
    topk_slider = gr.Slider(minimum=1, maximum=5, step=1, value=3, label="Show top K recommendations")
    output = gr.Markdown()
    btn = gr.Button("Get Recommendation")

    btn.click(fn=recommend_specialist, inputs=[symptoms_input, topk_slider], outputs=output)

if __name__ == "__main__":
    demo.launch()
