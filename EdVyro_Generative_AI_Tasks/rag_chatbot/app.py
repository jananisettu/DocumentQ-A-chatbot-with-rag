import streamlit as st

from rag import HandbookRAG

st.set_page_config(
    page_title="Campus AI Assistant",
    page_icon="📚",
    layout="centered"
)

st.title("📚 Campus Handbook AI Assistant")

st.write(
    "Ask questions about campus rules, "
    "attendance, fees, library and hostel."
)

st.info(
    "This project uses a fictional campus handbook."
)


@st.cache_resource
def load_chatbot():

    return HandbookRAG()


with st.spinner("Loading AI chatbot..."):

    chatbot = load_chatbot()


if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])


question = st.chat_input(
    "Ask your question..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.write(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching handbook..."):

            result = chatbot.answer(question)

            st.write(result["answer"])

            if result["sections"]:

                st.caption(
                    "Source: "
                    + ", ".join(result["sections"])
                )

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"]
    })