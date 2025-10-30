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


# 🌸 Cute + Informative Interface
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
            font-size: 1.05em;
        }

        .helper-box {
            background: rgba(255, 240, 246, 0.8);
            border-radius: 15px;
            padding: 15px;
            margin: 20px auto;
            width: 85%;
            box-shadow: 0 0 15px rgba(255, 182, 193, 0.4);
            color: #444;
        }

        .helper-box h3 {
            text-align: center;
            color: #ff8fab;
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
    """
) as app:

    # 💫 Header
    gr.Markdown("<h1>🌸 AI Assistant</h1>")
    gr.Markdown("<p>✨ Your friendly helper for Chat Generation & Text Summarization ✨</p>")

    # 💡 Helper Paragraph Section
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
            Lower values (like 0.2) make the response more logical and serious, 
            while higher values (like 0.8 or 1.0) make it more fun and random!</p>
            
            <p>✨ Try experimenting to see how the AI’s personality changes!</p>
        </div>
    """)

    # 🩷 Chat Generation Tab
    with gr.Tab("💬 Chat Generation"):
        with gr.Group():
            prompt = gr.Textbox(label="💖 Enter your prompt:")
            max_tokens = gr.Slider(50, 500, value=150, step=10, label="🎀 Max Tokens")
            temperature = gr.Slider(0.1, 1.0, value=0.7, step=0.1, label="🌡️ Temperature")
            chat_output = gr.Textbox(label="💬 Generated Response")
            gr.Button("✨ Generate ✨").click(generate_text, [prompt, max_tokens, temperature], chat_output)

    # 🍬 Summarization Tab
    with gr.Tab("🧁 Text Summarization"):
        with gr.Group():
            text_input = gr.Textbox(label="📝 Paste your text:", lines=8)
            summary_output = gr.Textbox(label="🍬 Summary")
            gr.Button("🎀 Summarize 🎀").click(summarize_text, [text_input], summary_output)

app.launch()
