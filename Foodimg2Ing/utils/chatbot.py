import google.generativeai as genai
import os

# Configure Gemini API
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

model = genai.GenerativeModel("models/gemini-1.5-pro-latest")

def get_chat_response(user_query):
    response = model.generate_content(user_query)
    print("response:", response)  # Optional Debug

    try:
        reply = response.candidates[0].content.parts[0].text
        return reply
    except Exception as e:
        print("Error:", e)
        return "Sorry, I couldn't understand that."