import streamlit as st
import re
import pymupdf
from typing import Dict, Optional, cast
import os
from langchain_ollama import OllamaLLM
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
import io

# Initialize Ollama LLM Configurations
ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

@st.cache_resource
def get_llm():
    """Safely initialize and cache the LangChain Ollama connection."""
    try:
        llm = OllamaLLM(
            base_url=ollama_base_url,
            model=ollama_model,
            temperature=0.3  # Lower temperature for strict extraction consistency
        )
        return llm
    except Exception as e:
        st.error(f"Failed to connect to Ollama: {e}")
        return None

def normalize_input(text: str, preserve_newlines: bool = False) -> str:
    """Normalize whitespace and clean up raw string inputs."""
    if not text:
        return ""
    if preserve_newlines:
        return re.sub(r'[ \t]+', ' ', text.strip())
    return re.sub(r'\s+', ' ', text.strip())
                  
def generate_pdf_summary(data: Dict[str, Optional[str]]) -> io.BytesIO:
    """
    Generates a cleanly formatted PDF document containing candidate profiles.
    Returns an in-memory binary stream for secure, database-free file downloads.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, 
        pagesize=letter,
        rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40
    )
    
    styles = getSampleStyleSheet()
    
    # Custom styles declaration
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor("#1A365D"),
        spaceAfter=15
    )
    
    label_style = ParagraphStyle(
        'FieldLabel',
        parent=styles['Heading3'],
        fontSize=12,
        textColor=colors.HexColor("#2C3E50"),
        spaceBefore=10,
        spaceAfter=2
    )
    
    value_style = ParagraphStyle(
        'FieldValue',
        parent=styles['Normal'],
        fontSize=11,
        textColor=colors.HexColor("#34495E"),
        leading=14,
        spaceAfter=8
    )

    story = []
    
    # Render document headers
    story.append(Paragraph("Candidate Application Profile Summary", title_style))
    story.append(Spacer(1, 10))
    
    # Target candidate metrics to map out
    fields = [
        ("Full Name", "name"),
        ("Email Address", "email"),
        ("Phone Number", "phone"),
        ("Technical & Soft Skills", "skills"),
        ("Professional Experience", "experience"),
        ("Education History", "education")
    ]
    
    for label, key in fields:
        val = data.get(key) or "Not provided"
        story.append(Paragraph(f"<b>{label}</b>", label_style))
        story.append(Paragraph(val.replace('\n', '<br/>'), value_style))
        
    doc.build(story)
    buffer.seek(0)
    return buffer

def extract_application_info(text: str) -> str:
    """
    Parses conversational dialogue data using layered LLM and Regex pipelines.
    Directly mutates active Streamlit Session State dictionaries.
    """
    if not text or not isinstance(text, str):
        return "Got it. Let me check what else I need."
    
    text = normalize_input(text, preserve_newlines=True)
    state_info = st.session_state.application_info
    
    # Strategy 1: Attempt Structural parsing with local LLM context
    try:
        llm = get_llm()
        if llm:
            prompt = f"""Extract the following information from the text if available.
If a parameter is completely missing, return 'Not provided'.

- Name (First and last)
- Email address
- Phone Number
- Skills (Comma-separated list)
- Experience (Summary of roles or years)
- Education (Degrees, certifications or schools)

Text: {text}

Respond ONLY with the extracted information in this exact format:
Name: [value]
Email: [value]
Phone: [value]
Skills: [value]
Experience: [value]
Education: [value]"""
            
            response = llm.invoke(prompt)
            for line in response.split('\n'):
                if line.startswith('Name:') and 'Not provided' not in line:
                    state_info['name'] = line.replace('Name:', '').strip()
                elif line.startswith('Email:') and 'Not provided' not in line and '@' in line:
                    state_info['email'] = line.replace('Email:', '').strip()
                elif line.startswith('Phone:') and 'Not provided' not in line:
                    state_info['phone'] = line.replace('Phone:', '').strip()
                elif line.startswith('Skills:') and 'Not provided' not in line:
                    state_info['skills'] = line.replace('Skills:', '').strip()
                elif line.startswith('Experience:') and 'Not provided' not in line:
                    state_info['experience'] = line.replace('Experience:', '').strip()
                elif line.startswith('Education:') and 'Not provided' not in line:
                    state_info['education'] = line.replace('Education:', '').strip()
    except Exception:
        pass  # Fall back directly to fallback Regex rules engine
    
    # Strategy 2: Resilient Regex Rules Engine Fallback Layer
    try:
        name_match = re.search(r"(?:my name is|i am|name:?)\s+([a-zA-Z]+(?:[ \t]+[a-zA-Z]+)*)", text, re.IGNORECASE)
        email_match = re.search(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", text)
        phone_match = re.search(r"(?<!\d)(?:\(\d{3}\)\s?\d{3}[-.\s]\d{4}|\+?\d{1,3}[-.\s]?\d{3}[-.\s]\d{4}|\d{3}[-.\s]\d{4})\b", text)
        skills_match = re.search(r"(?:skills?(?:\s+are)?|i know|i can use|expertise)\s*[:=]?\s*(.+?)(?:[.\n]|$)", text, re.IGNORECASE)
        
        if name_match and not state_info["name"]:
            state_info["name"] = ' '.join(w.capitalize() for w in name_match.group(1).split())
        if email_match and not state_info["email"]:
            state_info["email"] = email_match.group(0).lower().strip()
        if phone_match and not state_info["phone"]:
            state_info["phone"] = phone_match.group(0).strip()
        if skills_match and not state_info["skills"]:
            state_info["skills"] = re.sub(r'[,;]\s*', ', ', skills_match.group(1).strip())
    except Exception:
        pass

    return "Got it. Let me check what else I need."

def extract_text_from_pdf(uploaded_file) -> str:
    """Extracts raw text strings from binary PDF data streams or plain text uploads."""
    try:
        file_content = uploaded_file.read()
        if not file_content:
            return ""
        if uploaded_file.type == "text/plain":
            return file_content.decode('utf-8', errors='ignore')
        
        doc = pymupdf.open(stream=file_content, filetype="pdf")
        text = ""
        for page in doc:
            page_text = page.get_text()
            if isinstance(page_text, str):
                text += page_text
        doc.close()
        return text
    except Exception as e:
        st.sidebar.error(f"Error processing file: {str(e)}")
        return ""

def extract_info_from_cv(text: str) -> Dict[str, Optional[str]]:
    """Analyzes bulk CV file texts using robust block regex searches."""
    extracted_info: Dict[str, Optional[str]] = {
        "name": None, "email": None, "phone": None, 
        "skills": None, "experience": None, "education": None,
    }
    if not text:
        return extracted_info
    
    text = normalize_input(text, preserve_newlines=True)
    
    try:
        name_match = re.search(r"(?:Full Name:|Name:)\s*([a-zA-Z]+(?:[ \t]+[a-zA-Z]+)*)", text, re.IGNORECASE)
        email_match = re.search(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", text)
        phone_match = re.search(r"(?<!\d)(?:\(\d{3}\)\s?\d{3}[-.\s]\d{4}|\+?\d{1,3}[-.\s]?\d{3}[-.\s]\d{4}|\d{3}[-.\s]\d{4})\b", text)
        
        # Section Block Match Target Parsers
        skills_match = re.search(r"Skills?\s*-*:*(.*?)(?:$|\n(?:Projects?|Certifications?|Experience|Education))", text, re.IGNORECASE | re.DOTALL)
        exp_match = re.search(r"(?:Experience|Work History|Employment)\s*-*:*(.*?)(?:$|\n(?:Education|Certifications|Skills))", text, re.IGNORECASE | re.DOTALL)
        edu_match = re.search(r"(?:Education|Academic)\s*-*:*(.*?)(?:$|\n(?:Experience|Projects|Skills|Certifications))", text, re.IGNORECASE | re.DOTALL)

        if name_match:
            extracted_info["name"] = ' '.join(w.capitalize() for w in name_match.group(1).split())
        if email_match:
            extracted_info["email"] = email_match.group(0).lower().strip()
        if phone_match:
            extracted_info["phone"] = phone_match.group(0).strip()
            
        if skills_match:
            sk = re.sub(r'[•\-*]\s*', '', skills_match.group(1))
            extracted_info["skills"] = re.sub(r'\s+', ' ', sk.replace('\n', ', ')).strip()
        if exp_match:
            extracted_info["experience"] = exp_match.group(1).strip()
        if edu_match:
            extracted_info["education"] = edu_match.group(1).strip()
            
    except Exception:
        pass

    return extracted_info

def check_application_goal() -> str:
    """Evaluates systemic compliance to check if core application metrics are complete."""
    info = st.session_state.application_info
    
    has_name = info["name"] and len(str(info["name"]).strip()) > 0
    has_email = info["email"] and "@" in str(info["email"])
    has_skills = info["skills"] and len(str(info["skills"]).strip()) > 0
    
    if has_name and has_email and has_skills:
        return "✅ Ready"
    
    missing = []
    if not has_name: missing.append("name")
    if not has_email: missing.append("email")
    if not has_skills: missing.append("skills")
    return f"⏳ Still need: {', '.join(missing)}"

# Streamlit App Configurations Setup Execution
st.set_page_config(page_title="🎯 Job Application Assistant", layout="centered")
st.title("🧠 Goal-Based Agent: Job Application Assistant")
st.markdown("Tell me your **name**, **email**, and **skills** to complete your profile context!")

# Session Context Initialization Layer 
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "application_info" not in st.session_state:
    st.session_state.application_info = {
        "name": None, "email": None, "phone": None,
        "skills": None, "experience": None, "education": None
    }
if "goal_complete" not in st.session_state:
    st.session_state.goal_complete = False

# Sidebar Connection Metadata Render Engine
try:
    if get_llm():
        st.sidebar.info(f"✅ Connected to Ollama\n📦 Model: {ollama_model}")
    else:
        st.sidebar.warning("⚠️ Ollama offline")
except Exception:
    st.sidebar.warning("⚠️ Ollama integration unverified")

# Optional Document Parsing Context Pipeline
st.sidebar.header("📤 Upload Resume (Optional)")
resume = st.sidebar.file_uploader("Upload your resume", type=["pdf", "txt"])

if resume:
    text_extracted = extract_text_from_pdf(resume)
    if text_extracted:
        parsed_cv = extract_info_from_cv(text_extracted)
        for k in st.session_state.application_info:
            if parsed_cv.get(k):
                st.session_state.application_info[k] = parsed_cv[k]
        
        st.sidebar.success("Resume data synchronized successfully!")
        st.sidebar.info("🔍 Extracted fields updated. Review context within the app metrics.")

if st.sidebar.button("🔄 Reset Chat Context"):
    st.session_state.chat_history.clear()
    st.session_state.goal_complete = False
    for k in st.session_state.application_info:
        st.session_state.application_info[k] = None
    st.rerun()

# Conversational Input Stream Render Engine
user_input = st.chat_input("Provide details or type here...")

if user_input:
    st.session_state.chat_history.append(("user", user_input))
    bot_reply = extract_application_info(user_input)
    st.session_state.chat_history.append(("bot", bot_reply))
    
    goal_status = check_application_goal()
    if "Ready" in goal_status:
        st.session_state.goal_complete = True
    else:
        st.session_state.chat_history.append(("status", goal_status))

# Display Chat History Thread Layout
for sender, message in st.session_state.chat_history:
    if sender == "user":
        with st.chat_message("🧑"): st.markdown(message)
    elif sender == "bot":
        with st.chat_message("🤖"): st.markdown(message)
    elif sender == "status":
        with st.chat_message("📊"): st.info(message)

# Employer Data Access & File Extraction Block
if st.session_state.goal_complete:
    st.success("🎉 All mandatory application profile criteria have been collected successfully!")

# Employer Control Panel Section
st.markdown("---")
st.subheader("📋 Employer Management Actions Dashboard")
st.info("Review parsed information below and download the formal structured profile artifact.")

# Structural metrics inspector table output layout view 
col1, col2 = st.columns(2)
with col1:
    st.markdown(f"**Name:** {st.session_state.application_info['name'] or '⏳ Waiting for input'}")
    st.markdown(f"**Email:** {st.session_state.application_info['email'] or '⏳ Waiting for input'}")
    st.markdown(f"**Phone:** {st.session_state.application_info['phone'] or '⏳ Waiting for input'}")
with col2:
    st.markdown(f"**Skills:** {st.session_state.application_info['skills'] or '⏳ Waiting for input'}")
    st.markdown(f"**Experience:** {st.session_state.application_info['experience'] or '⏳ Waiting for input'}")
    st.markdown(f"**Education:** {st.session_state.application_info['education'] or '⏳ Waiting for input'}")

# Generate PDF asset dynamically out of current application state matrix
pdf_data_stream = generate_pdf_summary(st.session_state.application_info)

st.download_button(
    label="📥 Download Candidate Profile (PDF)",
    data=pdf_data_stream,
    file_name=f"Candidate_Profile_{st.session_state.application_info['name'] or 'Export'}.pdf",
    mime="application/pdf",
    use_container_width=True
)
