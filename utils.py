import re
from typing import List

from groq import Groq


def get_images_base64(chunks) -> List[str]:
    """Extract base64 images from unstructured chunks"""
    images_b64 = []
    for chunk in chunks:
        if "CompositeElement" in str(type(chunk)):
            for el in chunk.metadata.orig_elements:
                if "Image" in str(type(el)):
                    images_b64.append(el.metadata.image_base64)
    return images_b64


def summarize_image(client: Groq, image_b64: str) -> str:
    """Summarize image using LLaMA-4-Scout vision model"""
    system_prompt = """You are a scientific assistant specialized in interpreting images from research papers.
    Describe figures, plots, and charts concisely in a paragraph, focusing on key elements like axes, labels, legends, and the main takeaway from the data.
    Respond only with the summary in paragraph form, no additional comment."""

    try:
        response = client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[
                {"role": "system", "content": system_prompt.strip()},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Please describe this image in detail."},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}
                        }
                    ]
                }
            ],
            max_completion_tokens=2048,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error summarizing image: {e}"


def clean_text(text: str) -> str:
    """Normalize whitespace in extracted text"""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()