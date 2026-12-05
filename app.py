import pandas as pd
import streamlit as st
from google.genai import Client
from groq import Groq

st.set_page_config(page_title="E-Commerce Assistant", page_icon="🛍️")
st.title("E-Commerce Product Assistant")

CSV_FILE = "products.csv"

try:
    df = pd.read_csv(CSV_FILE)
    products_context = df.to_string(index=False)
except FileNotFoundError:
    st.error(f"Missing `{CSV_FILE}` in the project folder.")
    st.stop()
except Exception as e:
    st.error(f"Could not read `{CSV_FILE}`: {e}")
    st.stop()

groq_key = st.secrets.get("GROQ_API_KEY", "").strip()
gemini_key = st.secrets.get("GEMINI_API_KEY", "").strip()

if not groq_key and not gemini_key:
    st.error("Missing API keys in Streamlit Secrets. Add `GROQ_API_KEY` and/or `GEMINI_API_KEY`.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input(
    "Ask about products, prices, or availability...",
    key="product_chat_input",
)

system_instruction = (
    "You are a helpful e-commerce customer support assistant. "
    "Answer questions strictly based on the product catalog below. "
    "If an item or detail is not in the catalog, say you do not have that information. "
    "Always format each product and its details on separate lines using bullet points "
    "(for example: Product ID, Product Name, Category, Price, Stock on their own lines) "
    "so the response is clear and easy to read.\n\n"
    f"PRODUCT CATALOG:\n{products_context}"
)


def generate_with_groq(api_key: str, user_prompt: str) -> str:
    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt},
        ],
    )
    return completion.choices[0].message.content or ""


def generate_with_gemini(api_key: str, user_prompt: str) -> str:
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=user_prompt,
        config={
            "system_instruction": system_instruction,
        },
    )
    return response.text or ""


if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            reply = None
            groq_error = None

            if groq_key:
                try:
                    reply = generate_with_groq(groq_key, prompt)
                except Exception as e:
                    groq_error = e

            if not reply and gemini_key:
                try:
                    reply = generate_with_gemini(gemini_key, prompt)
                except Exception as gemini_error:
                    st.error(f"Both Groq and Gemini failed. Groq: {groq_error} | Gemini: {gemini_error}")
                    st.stop()

            if reply:
                st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
            else:
                st.error(f"Could not generate response: {groq_error}")