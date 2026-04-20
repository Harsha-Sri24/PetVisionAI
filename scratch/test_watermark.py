import os
import sys
from PIL import Image, ImageDraw, ImageFont

def test_watermark():
    # Create a dummy image
    img = Image.new('RGB', (512, 512), color=(73, 109, 137))
    d = ImageDraw.Draw(img)
    d.text((10,10), "Test Image", fill=(255,255,0))
    
    # Apply watermark logic
    w, h = img.size
    bar_h = max(28, h // 18)
    
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw_ov = ImageDraw.Draw(overlay)
    draw_ov.rectangle([0, h - bar_h, w, h], fill=(0, 0, 0, 160))
    
    img_rgba = img.convert("RGBA")
    composited = Image.alpha_composite(img_rgba, overlay)
    img = composited.convert("RGB")
    
    draw = ImageDraw.Draw(img)
    text = "AI-GENERATED ILLUSTRATION \u2022 EDUCATIONAL USE ONLY \u2022 NOT CLINICAL ADVICE"
    try:
        font_size = max(10, w // 50)
        # Try a few common windows font paths if arial.ttf fails
        font = ImageFont.truetype("arial.ttf", font_size)
        print("Successfully loaded arial.ttf")
    except Exception as e:
        print(f"Failed to load arial.ttf: {e}")
        font = ImageFont.load_default()
        print("Using default font")
        
    draw.text(
        (w // 2, h - bar_h // 2),
        text,
        fill=(255, 255, 255),
        font=font,
        anchor="mm",
    )
    
    img.save("watermark_test.png")
    print("Test image saved to watermark_test.png")

if __name__ == "__main__":
    test_watermark()
