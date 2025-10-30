import gradio as gr
from transformers import pipeline

# 🌷 Load improved, instruction-tuned models for quality responses
generator = pipeline("text2text-generation", model="google/flan-t5-small")
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

# 💬 Generate creative or factual text
def generate_text(prompt, max_tokens, temperature):
    output = generator(
        prompt,
        max_new_tokens=int(max_tokens),
        temperature=float(temperature),
        top_p=0.9,
        repetition_penalty=2.0,
        do_sample=True,          # 💖 enables randomness and exploration
        num_return_sequences=1
    )
    return output[0]["generated_text"]




# ✂️ Summarize text
def summarize_text(text):
    summary = summarizer(text, max_length=150, min_length=40, do_sample=False)
    return summary[0]["summary_text"]

# 🌸 Build Gradio Interface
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
            text-shadow: 0 0 6px rgba(142,44,74,0.25);
        }

        p {
            text-align: center;
            color: #3b1f2b !important;
        }

        /* Info box */
        .helper-box {
            background: #f8d7e2;
            border-radius: 18px;
            padding: 20px;
            margin: 25px auto;
            width: 85%;
            box-shadow: 0 0 12px rgba(122, 41, 64, 0.25);
            line-height: 1.6;
            color: #3b1f2b;
        }

        .helper-box h3 {
            color: #8e2c4a;
            text-align: center;
            font-size: 1.3em;
        }

        .helper-box b {
            color: #6e1b3f;
        }

        .helper-box i, .helper-box span, .helper-box li {
            color: #3b1f2b !important;
        }

        /* Labels */
        label {
            color: #4a1e33 !important;
            font-weight: 600;
        }

        /* Input areas */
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

        /* Buttons */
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

        /* Tabs */
        .tab-nav > button {
            color: #3b1f2b !important;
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

    # 🌸 Title
    gr.Markdown("<h1>🌸 AI Assistant</h1>")
    gr.Markdown("<p>✨ Generate or Summarize Text using Pretrained Hugging Face Models ✨</p>")

    # 💡 Instructions Box
    gr.HTML("""
        <div class="helper-box">
            <h3>💡 How It Works</h3>
            <p style="color:#3b1f2b;">
                Choose between <b>text generation</b> or <b>text summarization</b> below!<br>
                This app uses improved open-source models for more natural and reliable text output.
            </p>
            <ul>
                <li><b>Text Generation:</b> <span>Type a creative prompt, like <i>“Write a story about a butterfly in Texas.”</i></span></li>
                <li><b>Text Summarization:</b> <span>Paste a paragraph or article to get a clear, shorter summary.</span></li>
            </ul>
            <p style="color:#3b1f2b;">🎀 <b>Max Tokens:</b> Longer responses use more tokens.</p>
            <p style="color:#3b1f2b;">🌡️ <b>Temperature:</b> Controls creativity — lower = logical, higher = imaginative.</p>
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

# 🚀 Launch
app.launch()
