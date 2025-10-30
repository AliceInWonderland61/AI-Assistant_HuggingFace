import gradio as gr
from transformers import pipeline

# 🌷 Load pretrained Hugging Face models
generator = pipeline("text-generation", model="gpt2")
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

# 🌸 Define text generation
def generate_text(prompt, max_tokens, temperature):
    output = generator(
        prompt,
        max_new_tokens=int(max_tokens),
        temperature=float(temperature),
        do_sample=True
    )
    return output[0]["generated_text"]

# 🌸 Define text summarization
def summarize_text(text):
    summary = summarizer(text, max_length=150, min_length=40, do_sample=False)
    return summary[0]["summary_text"]

# 💖 Build the interface
with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="pink"),
    css="""
        body {
            background: linear-gradient(135deg, #f3cadb, #f6b8d2, #f7a8c9);
            font-family: 'Poppins', sans-serif;
            color: #3b1f2b;
        }

        h1 {
            text-align: center;
            font-size: 2.5em;
            color: #8e2c4a;
            text-shadow: 0 0 5px rgba(142,44,74,0.3);
        }

        p {
            text-align: center;
            color: #4a1e33 !important;
        }

        .helper-box {
            background: #f8d7e2;
            border-radius: 18px;
            padding: 20px;
            margin: 25px auto;
            width: 85%;
            box-shadow: 0 0 12px rgba(122, 41, 64, 0.2);
            line-height: 1.6;
            color: #3a1626;
        }

        .helper-box h3 {
            color: #8e2c4a;
            text-align: center;
            font-size: 1.3em;
        }

        .helper-box b {
            color: #7b1f47;
        }

        .helper-box i {
            color: #6b143d;
            font-weight: 600;
        }

        label {
            color: #4a1e33 !important;
            font-weight: 600;
        }

        .gr-textbox textarea {
            background-color: #f2c8da !important;
            border-radius: 12px !important;
            color: #2b0f1a !important;
        }

        #response-box textarea {
            min-height: 220px !important;
            background-color: #f3c6d9 !important;
            border-radius: 12px !important;
            padding: 10px !important;
            font-size: 1em !important;
            color: #2b0f1a !important;
            box-shadow: inset 0 0 6px rgba(122, 41, 64, 0.25);
        }

        .gr-button {
            background: #d76c91 !important;
            color: #2b0f1a !important;
            font-weight: bold;
            border-radius: 12px !important;
            border: 1px solid #8e2c4a !important;
        }

        .gr-button:hover {
            transform: scale(1.05);
            background: #c55b82 !important;
            box-shadow: 0 0 8px rgba(142,44,74,0.4);
        }

        .tab-nav > button {
            color: #4a1e33 !important;
            font-weight: 600;
            background-color: transparent !important;
        }

        .tab-nav > button.selected {
            color: #8e2c4a !important;
            border-bottom: 3px solid #8e2c4a !important;
        }

        ul li {
            margin: 6px 0;
        }
    """
) as app:

    # 🌷 Header
    gr.Markdown("<h1>🌸 AI Assistant</h1>")
    gr.Markdown("<p>✨ Generate or Summarize Text using Pretrained Hugging Face Models ✨</p>")

    # 🧁 Info Section
    gr.HTML("""
        <div class="helper-box">
            <h3>💡 How It Works</h3>
            <p>Choose between <b>text generation</b> or <b>text summarization</b> below!</p>
            <ul>
                <li><b>Text Generation:</b> Type any creative prompt, like <i>“Write a story about a fox who learns to paint.”</i></li>
                <li><b>Text Summarization:</b> Paste a long article or paragraph and the AI will make it shorter and easier to read.</li>
            </ul>
            <p>🎀 <b>Max Tokens:</b> Controls how long the response is — more tokens = longer text.</p>
            <p>🌡️ <b>Temperature:</b> Controls creativity — lower = logical, higher = imaginative.</p>
        </div>
    """)

    # 💬 Text Generation Tab
    with gr.Tab("💬 Text Generation"):
        prompt = gr.Textbox(label="💖 Enter your prompt:")
        max_tokens = gr.Slider(50, 500, value=150, step=10, label="🎀 Max Tokens")
        temperature = gr.Slider(0.1, 1.0, value=0.7, step=0.1, label="🌡️ Temperature")
        generation_output = gr.Textbox(label="💬 Generated Response", lines=10, elem_id="response-box")
        gr.Button("✨ Generate ✨").click(generate_text, [prompt, max_tokens, temperature], generation_output)

    # 🧁 Text Summarization Tab
    with gr.Tab("🧁 Text Summarization"):
        input_text = gr.Textbox(label="📝 Paste your text:", lines=10)
        summary_output = gr.Textbox(label="🍬 Summary", lines=10, elem_id="response-box")
        gr.Button("🎀 Summarize 🎀").click(summarize_text, [input_text], summary_output)

# 🚀 Launch app
app.launch()
