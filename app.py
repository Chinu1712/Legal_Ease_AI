import streamlit as st 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
import os 
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel,RunnableSequence
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
st.header("⚖️ Legal Ease AI : Your Legal Buddy")

tabs = st.tabs(["About", "Legal Ease AI"])

# --- About tab ---
with tabs[0]:
    st.header("About Legal Ease AI")
    st.write("""
    Key Features:
    
    1️⃣ ⚖️ Document Simplification: Converts complex legal text into easy-to-understand language.  
    2️⃣ 📄 PDF Support: Upload contracts, case files, or judgments for instant analysis.  
    3️⃣ 🧠 AI-Powered Insights: Uses Gemini and Groq for professional reasoning.  
    4️⃣ 💬 Layman Explanation: Explains legal jargon in simple terms.  
    5️⃣ 💡 Personalized Legal Advice: Offers suggestions and next steps for cases.  
    """)

# --- Main App tab ---
with tabs[1]:
    st.header("Legal Ease AI")
    uploaded_file = st.file_uploader("📂 Upload a PDF document", type=['pdf'])
    user_input = st.text_area("💬 Enter your query or case topic")

    if st.button("Submit"):
        if uploaded_file is not None:
            # ✅ Step 1: Save uploaded file temporarily
            with open("temp.pdf", "wb") as f:
                f.write(uploaded_file.getbuffer())

            # ✅ Step 2: Load PDF
            loader = PyPDFLoader("temp.pdf")
            pages = loader.load()
            text = " ".join([page.page_content for page in pages])
        else:
            st.warning("Please upload a PDF first.")
            st.stop()

        # ✅ Step 3: Define prompts
        prompt_main = PromptTemplate(
            template="Consider yourself a professional lawyer. Generate a detailed report on the topic: {topic}",
            input_variables=['topic']
        )
        prompt_summary = PromptTemplate(
            template="Summarize the following legal case in simple language, highlighting key points and examples:\n\n{case}",
            input_variables=['case']
        )
        prompt_advice = PromptTemplate(
            template="Provide advice on what a person should do in this case. Offer legal reasoning and next steps:\n\n{case}",
            input_variables=['case']
        )

        # ✅ Step 4: Define models
        model1 = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
        model2 = ChatGroq(model="openai/gpt-oss-120b", groq_api_key=os.getenv("GROQ_API_KEY"))
        parser = StrOutputParser()

        # ✅ Step 5: Build chains
        gen_chain = RunnableSequence(prompt_main, model2, parser)
        parallel_chain = RunnableParallel({
            'Summarization': RunnableSequence(prompt_summary, model1, parser),
            'Explanation': RunnableSequence(prompt_advice, model2, parser)
        })
        final_chain = RunnableSequence(gen_chain, parallel_chain)

        # ✅ Step 6: Invoke and display
        with st.spinner("Analyzing your document..."):
            response = final_chain.invoke({
                "topic": user_input,
                "case": text[:3000]  # Limit to avoid token overflow
            })

        st.success("✅ Analysis Completed")
        st.write("### 🧾 Summary:")
        st.write(response["Summarization"])
        st.write("### 💡 Advice:")

        st.write(response["Explanation"])
