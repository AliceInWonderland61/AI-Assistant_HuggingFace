import gradio as gr
from transformers import pipeline

# 🌷 Load pretrained models from Hugging Face
generator = pipeline("text-generation", model="gpt2")
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

# 🌸 Define the two main functions
def generate_text(prompt, max_tokens, temperature):
    """Generate text using GPT-2."""
    output = generator(
        prompt,
        max_new_tokens=int(max_tokens),
        temperature=float(temperature),
        do_sample=True
    )
    return output[0]["generated_text"]

def summarize_text(text):
    """Summarize text using DistilBART."""
    summary = summarizer(text, max_length=150, min_length=40, do_sample=False)
    return summary[0]["summary_text"]

# 🌼 Create Gradio Interface
with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="pink"),
    css="""
        body {
            background: linear-gradient(135deg, #f7e7f1, #f4ddec, #efd4e7);
            font-family: 'Poppins', sans-serif;
            color: #3d2f3f;
        }

        h1 {
            text-align: center;
            font-size: 2.5em;
            color: #de5f8a;
            text-shadow: 0 0 8px rgba(222,95,138,0.4);
        }

        .helper-box {
            background: rgba(255, 235, 242, 0.96);
            border-radius: 18px;
            padding: 20px;
            margin: 25px auto;
            width: 85%;
            box-shadow: 0 0 18px rgba(240, 170, 190, 0.3);
            line-height: 1.6;
        }

        label { color: #4a2f4b !important; font-weight: 600; }

        .gr-textbox textarea {
            background-color: #fff6fa !important;
            border-radius: 12px !important;
            color: #3d2f3f;
        }

        #response-box textarea {
            min-height: 200px !important;
            background-color: #fff0f7 !important;
            border-radius: 12px !important;
            padding: 10px !important;
            font-size: 1em !important;
            color: #3d2f3f !important;
            box-shadow: inset 0 0 6px rgba(240, 150, 180, 0.25);
        }

        .gr-button {
            background: #f49cb4 !important;
            color: white !important;
            font-weight: bold;
            border-radius: 12px !important;
        }

        .gr-button:hover {
            transform: scale(1.05);
            background: #e97ba0 !important;
            box-shadow: 0 0 10px rgba(233,123,160,0.4);
        }

        .tab-nav > button { color: #4a2f4b !important; font-weight: 600; }
        .tab-nav > button.selected {
            color: #e97ba0 !important;
            border-bottom: 3px solid #e97ba0 !important;
        }
    """
) as app:

    # 🌸 Header
    gr.Markdown("<h1>🌸 AI Assistant</h1>")
    gr.Markdown("<p style='text-align:center;'>✨ Generate or Summarize Text using Pretrained Hugging Face Models ✨</p>")

    # 🧁 Info Box
    gr.HTML("""
        <div class="helper-box">
            <h3>💡 How It Works</h3>
            <p>Choose between <b>text generation</b> or <b>text summarization</b> below!</p>
            <ul>
                <li><b>Generation:</b> Type any prompt and let the model continue it creatively.</li>
                <li><b>Summarization:</b> Paste a long paragraph and get a shorter summary.</li>
            </ul>
        </div>
    """)

    # 💬 Text Generation Tab
    with gr.Tab("💬 Text Generation"):
        prompt = gr.Textbox(label="💖 Enter your prompt:")
        max_tokens = gr.Slider(50, 500, value=150, step=10, label="🎀 Max Tokens")
        temperature = gr.Slider(0.1, 1.0, value=0.7, step=0.1, label="🌡️ Temperature")
        generation_output = gr.Textbox(label="💬 Generated Response", lines=8, elem_id="response-box")
        gr.Button("✨ Generate ✨").click(generate_text, [prompt, max_tokens, temperature], generation_output)

    # 🧁 Summarization Tab
    with gr.Tab("🧁 Text Summarization"):
        input_text = gr.Textbox(label="📝 Paste your text:", lines=8)
        summary_output = gr.Textbox(label="🍬 Summary", lines=8, elem_id="response-box")
        gr.Button("🎀 Summarize 🎀").click(summarize_text, [input_text], summary_output)

app.launch()
