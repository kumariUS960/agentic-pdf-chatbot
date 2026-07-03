import os
import streamlit as st

os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

st.title("Agentic chatbot")
st.caption("Built by kumari - An agentic AI chatbot - the agent thinks, searches the book, and answers from the book")

@st.cache_resource
def load_agent():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.load_local("faiss_index", embeddings,
                          allow_dangerous_deserialization=True)
    retriever = db.as_retriever(search_kwargs={"k": 4})

    @tool
    def search_pdf(query: str) -> str:
        """Search the PDF book for passages relevant to the query.
        Use this to find facts before answering questions about the book."""
        results = retriever.invoke(query)
        return "\n\n---\n\n".join(r.page_content for r in results)

    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

    agent = create_react_agent(
        llm,
        tools=[search_pdf],
        prompt=("You answer questions about a deep learning book. "
                "ALWAYS use the search_pdf tool before answering. "
                "If the answer is not in the book, say so.")
    )
    return agent

agent = load_agent()

if "history" not in st.session_state:
    st.session_state.history = []

for role, text in st.session_state.history:
    st.chat_message(role).write(text)

if question := st.chat_input("Ask about the book..."):
    st.chat_message("user").write(question)
    st.session_state.history.append(("user", question))

    with st.spinner("Searching in the book please wait"):
        answer = None
        for attempt in range(3):
            try:
                result = agent.invoke({"messages": [("user", question)]})
                answer = result["messages"][-1].content
                break
            except Exception:
                continue
        if answer is None:
            answer = "Sorry, something went wrong. Please ask again."
            result = {"messages": []}

    tool_calls = []
    for msg in result["messages"]:
        for tc in getattr(msg, "tool_calls", []) or []:
            tool_calls.append(tc)
    if tool_calls:
        with st.expander(f"🧠 Agentic behavior: {len(tool_calls)} tool call(s)"):
            for tc in tool_calls:
                st.write(f"Agent decided to call **{tc['name']}** "
                         f"with query: _{tc['args'].get('query')}_")

    st.chat_message("assistant").write(answer)
    st.session_state.history.append(("assistant", answer))