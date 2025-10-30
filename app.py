import gradio as gr
from transformers import pipeline

# Load models
chatbot = pipeline("text-generation", model="gpt2")
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

# Chat function
def generate_text(prompt, max_tokens, temperature):
    result = chatbot(
        prompt,
        max_new_tokens=int(max_tokens),
        temperature=float(temperature)
    )[0]["generated_text"]
    return result

# Summarization function
def summarize_text(text):
    summary = summarizer(text, max_length=150, min_length=40, do_sample=False)
    return summary[0]['summary_text']


# 💖 Cute + Animated Gradio Interface
with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="pink"),
    css="""
        body {
            background: linear-gradient(135deg, #fceaff, #ffe9f0, #fff5fa);
            animation: gradientShift 12s ease infinite;
            background-size: 300% 300%;
            font-family: 'Poppins', sans-serif;
        }

        @keyframes gradientShift {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        h1 {
            text-align: center;
            font-size: 2.5em;
            color: #ff80b5;
            text-shadow: 0 0 10px #ffc6dd;
            animation: float 3s ease-in-out infinite;
        }

        @keyframes float {
            0% { transform: translateY(0px); }
            50% { transform: translateY(-8px); }
            100% { transform: translateY(0px); }
        }

        p {
            text-align: center;
            color: #e68fa3;
            font-size: 1.1em;
            margin-bottom: 25px;
        }

        .gradio-container {
            border-radius: 25px !important;
            box-shadow: 0 0 20px rgba(255, 192, 203, 0.4);
            transition: all 0.3s ease-in-out;
        }

        .gr-button {
            background: #ffb6c1 !important;
            color: white !important;
            font-weight: bold;
            border-radius: 12px !important;
            transition: transform 0.2s ease;
        }

        .gr-button:hover {
            transform: scale(1.05);
            background: #ff8fab !important;
        }

        .gr-textbox textarea {
            background-color: #fff0f6 !important;
            border-radius: 12px !important;
            color: #333;
        }

        .gr-tab {
            font-weight: bold;
        }

        .gr-slider input[type=range]::-webkit-slider-thumb {
            background: #ff8fab;
        }
    """
) as app:

    gr.Markdown("<h1>🌸 AI Assistant</h1>")
    gr.Markdown("<p>✨ Your friendly helper for Chat Generation & Text Summarization ✨</p>")

    with gr.Tab("💬 Chat Generation"):
        with gr.Group():
            prompt = gr.Textbox(label="💖 Enter your prompt:")
            max_tokens = gr.Slider(50, 500, value=150, step=10, label="🎀 Max Tokens")
            temperature = gr.Slider(0.1, 1.0, value=0.7, step=0.1, label="🌡️ Temperature")
            chat_output = gr.Textbox(label="💬 Generated Response")
            gr.Button("✨ Generate ✨").click(generate_text, [prompt, max_tokens, temperature], chat_output)

    with gr.Tab("🧁 Text Summarization"):
        with gr.Group():
            text_input = gr.Textbox(label="📝 Paste your text:", lines=8)
            summary_output = gr.Textbox(label="🍬 Summary")
            gr.Button("🎀 Summarize 🎀").click(summarize_text, [text_input], summary_output)

app.launch()
