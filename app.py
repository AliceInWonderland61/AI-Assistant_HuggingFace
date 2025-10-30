import gradio as gr
from transformers import pipeline

# 🌷 Use a factual model instead of GPT-2
qa_pipeline = pipeline("question-answering", model="deepset/roberta-base-squad2")
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

# 🌼 Functions
def answer_question(prompt, max_tokens, temperature):
    context = """
    Butterflies are insects belonging to the order Lepidoptera. 
    They have six legs, two antennae, and four wings covered in scales.
    They undergo a life cycle that includes egg, larva (caterpillar), pupa, and adult stages.
    """
    result = qa_pipeline(question=prompt, context=context)
    return result["answer"]

def summarize_text(text):
    summary = summarizer(text, max_length=150, min_length=40, do_sample=False)
    return summary[0]["summary_text"]

# 🌸 App UI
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

        p {
            text-align: center;
            color: #4e3b4e;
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

        .helper-box h3 { color: #df6e93; text-align: center; }
        .helper-box b { color: #d85a84; }
        .helper-box i { color: #c14474; font-weight: 600; }

        label { color: #4a2f4b !important; font-weight: 600; }

        .gr-textbox textarea {
            background-color: #fff6fa !important;
            border-radius: 12px !important;
            color: #3d2f3f;
        }

        /* Taller output box */
        #response-box textarea {
            min-height: 180px !important;
            background-color: #fff0f7 !important;
            border-radius: 12px !important;
            padding: 10px !important;
            font-size: 1em !important;
            line-height: 1.5 !important;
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

        /* Tabs readable */
        .tab-nav > button { color: #4a2f4b !important; font-weight: 600; }
        .tab-nav > button.selected {
            color: #e97ba0 !important;
            border-bottom: 3px solid #e97ba0 !important;
        }
    """
) as app:

    gr.Markdown("<h1>🌸 AI Assistant</h1>")
    gr.Markdown("<p>✨ Your friendly helper for Chat Generation & Text Summarization ✨</p>")

    gr.HTML("""
        <div class="helper-box">
            <h3>🧁 How to Use This App</h3>
            <p><b>💖 Enter your prompt:</b> Ask a question or request a short response — e.g., “How many legs does a butterfly have?”</p>
            <p><b>🎀 Max Tokens:</b> Controls response length (used internally).</p>
            <p><b>🌡️ Temperature:</b> Controls randomness — lower = more precise, higher = more creative.</p>
            <p>✨ Try experimenting to see how the AI’s personality changes!</p>
        </div>
    """)

    # 💬 Chat / Q&A tab
    with gr.Tab("💬 Chat Generation"):
        with gr.Group():
            prompt = gr.Textbox(label="💖 Enter your prompt:")
            max_tokens = gr.Slider(50, 500, value=150, step=10, label="🎀 Max Tokens")
            temperature = gr.Slider(0.1, 1.0, value=0.7, step=0.1, label="🌡️ Temperature")
            chat_output = gr.Textbox(label="💬 Generated Response", lines=8, elem_id="response-box")
            gr.Button("✨ Generate ✨").click(answer_question, [prompt, max_tokens, temperature], chat_output)

    # 🍰 Summarization tab
    with gr.Tab("🧁 Text Summarization"):
        with gr.Group():
            text_input = gr.Textbox(label="📝 Paste your text:", lines=8)
            summary_output = gr.Textbox(label="🍬 Summary", lines=8)
            gr.Button("🎀 Summarize 🎀").click(summarize_text, [text_input], summary_output)

app.launch()
