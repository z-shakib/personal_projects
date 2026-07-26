# llm/advisor.py

import os

try:
    from google import genai
except ImportError:
    genai = None


def get_static_advice(disease_name, confidence=None):
    disease_name = str(disease_name).lower().strip()
    readable_name = disease_name.replace("___", " ").replace("_", " ").title()

    confidence_text = ""
    if confidence is not None:
        confidence_text = f"\n**Confidence:** {confidence:.2f}%\n"

    if "healthy" in disease_name:
        return f"""
### Prediction: {readable_name}
{confidence_text}
**Status:**  
The leaf looks healthy.

**Advice:**
- Continue regular watering.
- Keep proper sunlight.
- Avoid overwatering.
- Monitor leaves weekly for new spots or color changes.

**Note:**  
This is an AI-based prediction. Keep observing the plant regularly.
"""

    elif "early" in disease_name:
        return f"""
### Prediction: {readable_name}
{confidence_text}
**Disease:** Potato Early Blight

**Explanation:**  
Early blight is a common fungal disease. It usually creates brown circular spots on older leaves.

**Symptoms:**
- Brown circular spots on leaves
- Yellowing around the spots
- Dry or damaged leaves
- Spots may slowly spread if untreated

**Treatment:**
- Remove infected leaves carefully.
- Avoid watering directly on leaves.
- Improve air circulation around the plant.
- Keep the plant area clean and dry.
- Use a suitable fungicide if the infection spreads.

**Prevention:**
- Do not overcrowd plants.
- Water at the soil level.
- Remove dead leaves from the soil.

**Note:**  
This is an AI-based suggestion. For serious infection, consult an agricultural expert.
"""

    elif "late" in disease_name:
        return f"""
### Prediction: {readable_name}
{confidence_text}
**Disease:** Potato Late Blight

**Explanation:**  
Late blight is a serious disease that spreads quickly, especially in wet and humid conditions.

**Symptoms:**
- Dark water-soaked spots
- Fast leaf damage
- White fungal growth under leaves
- Plant may become weak quickly

**Treatment:**
- Remove infected leaves or plants quickly.
- Avoid excess moisture.
- Keep infected plants away from healthy plants.
- Use proper fungicide if needed.
- Do not compost infected plant parts.

**Prevention:**
- Avoid watering leaves directly.
- Keep enough space between plants.
- Check plants often during wet weather.

**Note:**  
Late blight can spread fast. If many leaves are infected, consult an agricultural expert.
"""

    else:
        return f"""
### Prediction: {readable_name}
{confidence_text}
Disease detected, but detailed advice is not available.

**Advice:**
- Check the plant carefully.
- Keep the infected plant separate if possible.
- Take a clear photo and consult an agricultural expert.

**Note:**  
This is an AI-based prediction and may not be 100% accurate.
"""


def get_gemini_advice(disease_name, confidence=None):
    if genai is None:
        return None

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None

    readable_name = str(disease_name).replace("___", " ").replace("_", " ").title()
    confidence_text = f"{confidence:.2f}%" if confidence is not None else "Not provided"

    prompt = f"""
You are an agricultural assistant for a plant disease detection app.

The AI model predicted:
Disease/Class: {readable_name}
Confidence: {confidence_text}

Generate a short, practical plant health report for a potato leaf.

Use this format:

### AI Plant Health Report

**Prediction Summary:**
- Disease:
- Confidence:
- Risk Level:

**Simple Explanation:**
Explain the disease in simple beginner-friendly language.

**Visible Symptoms to Check:**
- point 1
- point 2
- point 3

**Recommended Actions:**
- point 1
- point 2
- point 3
- point 4

**Prevention Tips:**
- point 1
- point 2
- point 3

**Important Note:**
Mention that this is AI-based guidance and serious cases should be confirmed by an agricultural expert.

Rules:
- Do not claim 100% certainty.
- Do not give exact chemical dosage.
- If prediction is healthy, give care and monitoring advice instead of treatment.
"""

    try:
        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text

    except Exception as e:
        print("Gemini API error:", e)
        return None


def get_ai_advice(disease_name, confidence=None, use_gemini=True):
    if use_gemini:
        gemini_response = get_gemini_advice(disease_name, confidence)

        if gemini_response:
            return gemini_response

    return get_static_advice(disease_name, confidence)