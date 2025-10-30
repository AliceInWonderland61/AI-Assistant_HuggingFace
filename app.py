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

# Interface layout
with gr.Blocks(theme=gr.themes.Soft(primary_hue="violet")) as app:
    gr.Markdown("<h1 style='text-align:center; color:#c084fc;'>🤖 AI Assistant</h1>")
    gr.Markdown("<p style='text-align:center;'>Chat Generation & Text Summarization</p>")

    with gr.Tab("💬 Chat Generation"):
        prompt = gr.Textbox(label="Enter your prompt:")
        max_tokens = gr.Slider(50, 500, value=150, step=10, label="Max Tokens")
        temperature = gr.Slider(0.1, 1.0, value=0.7, step=0.1, label="Temperature")
        chat_output = gr.Textbox(label="Generated Response")
        gr.Button("Generate").click(generate_text, [prompt, max_tokens, temperature], chat_output)

    with gr.Tab("📝 Text Summarization"):
        text_input = gr.Textbox(label="Paste your text:", lines=8)
        summary_output = gr.Textbox(label="Summary")
        gr.Button("Summarize").click(summarize_text, [text_input], summary_output)

app.launch()
