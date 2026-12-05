import os
import pandas as pd
import streamlit as st
from google import genai

st.set_page_config(
    page_title="E-Commerce Assistant",
    page_icon="🛒",
    layout="centered",
)

st.markdown(
    """
    <style>
        .stButton > button {
            background-color: #1e7e34;
            color: white;
            border-radius: 8px;
        }
        .stButton > button:hover {
            background-color: #155724;
            color: white;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛒 E-Commerce Chatbot")
st.caption("Ask any question about our products.")

api_key = None
if "GEMINI_API_KEY" in st.secrets:
    api_key = st.secrets["GEMINI_API_KEY"]
elif "GOOGLE_API_KEY" in st.secrets:
    api_key = st.secrets["GOOGLE_API_KEY"]

if not api_key:
    st.error("API key not found in Streamlit Secrets. Please add GEMINI_API_KEY to your app secrets.")
    st.stop()

client = genai.Client(api_key=api_key)


@st.cache_data
def load_products(csv_path: str) -> str:
    if not os.path.exists(csv_path):
        return ""
    df = pd.read_csv(csv_path)
    return df.to_string(index=False)


products_text = load_products("products.csv")

if not products_text:
    st.warning("products.csv was not found or is empty.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_prompt = st.chat_input("Type your question here...")

if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    system_instruction = (
        "You are a helpful e-commerce customer support assistant. "
        "Always reply strictly in clear, natural English. "
        "Answer accurately and concisely based only on the product data provided below. "
        "If a product or detail is not in the data, clearly state that the information is not available.\n\n"
        f"Product Data:\n{products_text}"
    )

    contents = []
    for m in st.session_state.messages:
        role = "user" if m["role"] == "user" else "model"
        contents.append({"role": role, "parts": [{"text": m["content"]}]})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=contents,
                    config={
                        "system_instruction": system_instruction,
                    },
                )
                reply = response.text or "Sorry, I could not generate a response right now."
            except Exception as e:
                reply = f"An error occurred: {e}"

        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})