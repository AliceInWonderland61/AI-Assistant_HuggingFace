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


# 💕 Final Theme with Readable Tabs
with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="pink"),
    css="""
        body {
            background: linear-gradient(135deg, #f7e7f1, #f4ddec, #efd4e7);
            animation: gradientShift 12s ease infinite;
            background-size: 300% 300%;
            font-family: 'Poppins', sans-serif;
            color: #3d2f3f;
        }

        @keyframes gradientShift {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        h1 {
            text-align: center;
            font-size: 2.5em;
            color: #de5f8a;
            text-shadow: 0 0 8px rgba(222,95,138,0.4);
            animation: float 3s ease-in-out infinite;
        }

        @keyframes float {
            0% { transform: translateY(0px); }
            50% { transform: translateY(-8px); }
            100% { transform: translateY(0px); }
        }

        p {
            text-align: center;
            color: #4e3b4e;
            font-size: 1.05em;
        }

        /* 💡 Helper Box */
        .helper-box {
            background: rgba(255, 235, 242, 0.96);
            border-radius: 18px;
            padding: 20px;
            margin: 25px auto;
            width: 85%;
            box-shadow: 0 0 18px rgba(240, 170, 190, 0.3);
            color: #3d2f3f;
            line-height: 1.6;
        }

        .helper-box h3 {
            text-align: center;
            color: #df6e93;
            font-size: 1.3em;
        }

        .helper-box b {
            color: #d85a84;
        }

        .helper-box i {
            color: #c14474;
            font-weight: 600;
            text-shadow: 0 0 2px rgba(255, 255, 255, 0.6);
            font-style: italic;
        }

        /* 🩷 Fix label color visibility */
        label, .gradio-container label, .gradio-container .label {
            color: #4a2f4b !important;
            font-weight: 600;
            text-shadow: 0 0 3px rgba(255,255,255,0.5);
        }

        /* 🪞 Text Inputs */
        .gr-textbox textarea {
            background-color: #fff6fa !important;
            border-radius: 12px !important;
            color: #3d2f3f;
        }

        /* 🎛️ Sliders */
        .gr-slider input[type=range]::-webkit-slider-thumb {
            background: #e97ba0;
        }

        /* ✨ Buttons */
        .gr-button {
            background: #f49cb4 !important;
            color: white !important;
            font-weight: bold;
            border-radius: 12px !important;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }

        .gr-button:hover {
            transform: scale(1.05);
            background: #e97ba0 !important;
            box-shadow: 0 0 10px rgba(233,123,160,0.4);
        }

        /* 🌸 Tabs Fix */
        .gradio-tabs .tab-nav {
            border-bottom: 2px solid rgba(233,123,160,0.3);
        }

        .gradio-tabs .tab-nav button {
            color: #4a2f4b !important;        /* inactive tabs */
            background: transparent !important;
            border: none;
            font-weight: 600;
            transition: color 0.2s ease;
        }

        .gradio-tabs .tab-nav button.selected {
            color: #e97ba0 !important;        /* active tab text color */
            border-bottom: 3px solid #e97ba0 !important; /* underline */
            text-shadow: 0 0 5px rgba(233,123,160,0.4);
        }

        .gradio-tabs .tab-nav button:hover {
            color: #de5f8a !important;
        }

    """
) as app:

    # 🌷 Header
    gr.Markdown("<h1>🌸 AI Assistant</h1>")
    gr.Markdown("<p>✨ Your friendly helper for Chat Generation & Text Summarization ✨</p>")

    # 💡 Helper Paragraph
    gr.HTML("""
        <div class="helper-box">
            <h3>🧁 How to Use This App</h3>
            <p><b>💖 Enter your prompt:</b> Type anything you want the AI to respond to! 
            You can ask questions, request creative writing, or get coding help. Example: 
            “Write a short poem about cats and stars.”</p>
            
            <p><b>🎀 Max Tokens:</b> Tokens are chunks of text (like pieces of words). 
            The more tokens you allow, the <i>longer</i> the AI’s response will be. 
            If you pick fewer tokens, responses are shorter and faster.</p>
            
            <p><b>🌡️ Temperature:</b> This controls how <i>creative</i> the AI is. 
            Lower values (like 0.2) make responses more logical and consistent, 
            while higher values (like 0.8 or 1.0) make them more fun and random!</p>
            
            <p>✨ Try experimenting to see how the AI’s personality changes!</p>
        </div>
    """)

    # 💬 Chat Generation
    with gr.Tab("💬 Chat Generation"):
        with gr.Group():
            prompt = gr.Textbox(label="💖 Enter your prompt:")
            max_tokens = gr.Slider(50, 500, value=150, step=10, label="🎀 Max Tokens")
            temperature = gr.Slider(0.1, 1.0, value=0.7, step=0.1, label="🌡️ Temperature")
            chat_output = gr.Textbox(label="💬 Generated Response")
            gr.Button("✨ Generate ✨").click(generate_text, [prompt, max_tokens, temperature], chat_output)

    # 🍰 Summarization
    with gr.Tab("🧁 Text Summarization"):
        with gr.Group():
            text_input = gr.Textbox(label="📝 Paste your text:", lines=8)
            summary_output = gr.Textbox(label="🍬 Summary")
            gr.Button("🎀 Summarize 🎀").click(summarize_text, [text_input], summary_output)

app.launch()

