from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch
import gradio as gr

# -----------------------------
# Load model and processor once
# -----------------------------
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")

# -----------------------------
# Function to generate captions
# -----------------------------
def generate_caption(image):
    if image is None:
        return "⚠️ Please upload an image first."

    # Ensure image is RGB
    image = image.convert("RGB")

    # Use a light prompt for better understanding
    prompt = "a photo of"
    inputs = processor(images=image, text=prompt, return_tensors="pt")

    # Generate caption with beam search for accuracy
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_length=60,
            num_beams=5,
            repetition_penalty=1.2
        )

    # Decode and clean the result
    caption = processor.decode(out[0], skip_special_tokens=True)
    caption = caption.replace(prompt, "").strip(" :.,")
    return caption

# -----------------------------
# Build Gradio Interface
# -----------------------------
demo = gr.Interface(
    fn=generate_caption,
    inputs=gr.Image(type="pil", label="Upload an Image"),
    outputs=gr.Textbox(label="Generated Caption"),
    title="🖼️ Image Caption Generator",
    description="Upload an image and get an accurate AI-generated caption using BLIP-Large.",
    examples=[
        # Optional: add local image files here for quick testing
        # "dandelion.jpg",
        # "cat.png",
        # "street_view.jpg"
    ]
)

# -----------------------------
# Launch App
# -----------------------------
if __name__ == "__main__":
    demo.launch()
