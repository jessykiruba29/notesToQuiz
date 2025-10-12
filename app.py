import streamlit as st
import fitz  # PyMuPDF
import random, re, os, time
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import nltk
from nltk.corpus import wordnet
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Download WordNet for synonyms
nltk.download('wordnet')

st.set_page_config(page_title="Quillium", page_icon="🌿", layout="wide")

# ---------------- Cached Translator ----------------
@st.cache_resource(show_spinner=False)
def load_translator():
    try:
        model_name = "Helsinki-NLP/opus-mt-en-mul"
        local_dir = "./models/opus-mt-en-mul"
        os.makedirs(local_dir, exist_ok=True)

        if os.path.exists(os.path.join(local_dir, "config.json")):
            tok = AutoTokenizer.from_pretrained(local_dir)
            mdl = AutoModelForSeq2SeqLM.from_pretrained(local_dir)
        else:
            tok = AutoTokenizer.from_pretrained(model_name)
            mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            tok.save_pretrained(local_dir)
            mdl.save_pretrained(local_dir)
        return tok, mdl
    except Exception as e:
        st.error(f"Model loading failed: {e}")
        return None, None

# Initialize translator only once
if 'translator' not in st.session_state:
    with st.spinner("🔄 Loading translation model..."):
        translator_tokenizer, translator_model = load_translator()
        st.session_state.translator_tokenizer = translator_tokenizer
        st.session_state.translator_model = translator_model

def translate_text(text, target_lang):
    if target_lang == "English" or not text.strip():
        return text
    
    if st.session_state.translator_tokenizer is None:
        return text + " [Translation unavailable]"
    
    prefix_map = {
        "Hindi": ">>hin<< ", "Tamil": ">>tam<< ", 
        "Telugu": ">>tel<< ", "Kannada": ">>kan<< ",
        "Malayalam": ">>mal<< ", "Bengali": ">>ben<< ",
        "Marathi": ">>mar<< ", "Gujarati": ">>guj<< ",
        "Punjabi": ">>pan<< ", "Urdu": ">>urd<< "
    }
    prefix = prefix_map.get(target_lang, "")
    
    try:
        # Limit text length for translation to avoid timeout
        if len(text) > 200:
            text = text[:200] + "..."
            
        inputs = st.session_state.translator_tokenizer(prefix + text, return_tensors="pt", truncation=True, max_length=512)
        outputs = st.session_state.translator_model.generate(**inputs, max_new_tokens=128)
        return st.session_state.translator_tokenizer.decode(outputs[0], skip_special_tokens=True)
    except Exception as e:
        return f"{text} [Translation failed]"

# ---------------- Cached PDF Processing ----------------
@st.cache_data(show_spinner="📄 Processing PDF...", ttl=3600)  # Cache for 1 hour
def extract_text_from_pdf(uploaded_file):
    try:
        doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
        full_text = ""
        for page_num in range(doc.page_count):
            page = doc[page_num]
            page_text = page.get_text("text").strip()
            if page_text:
                full_text += page_text + " "
        
        page_count = doc.page_count
        doc.close()
        
        # Return minimal text if too short, but don't fail
        if len(full_text.strip()) < 50:
            return "This document contains minimal text. Please try a document with more content.", page_count
            
        return full_text.strip(), page_count
    except Exception as e:
        return f"Error processing PDF: {e}", 0

@st.cache_data(show_spinner=False, ttl=1800)  # Cache for 30 minutes
def extract_questions_from_text(text):
    # Quick return for error messages
    if text.startswith("Error") or text.startswith("This document contains"):
        return []
        
    questions = []
    # Better sentence splitting that handles abbreviations
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    
    # Process more sentences for better coverage
    sentences = sentences[:100]  # Increased from 50 to 100

    for sent in sentences:
        sent = sent.strip()
        if len(sent.split()) < 4:  
            continue
            
        # Expanded patterns for better question detection
        patterns = [
            r"^(.*?)\s+(is|are|was|were)\s+(.*)",
            r"^(.*?)\s+(means|refers to)\s+(.*)",
            r"^(.*?)\s+(can be defined as|is defined as)\s+(.*)",
            r"^(.*?)\s+(known as|called)\s+(.*)",
            r"^(.*?)\s+(refers to|denotes)\s+(.*)",
            r"^(The|A|An)\s+(.*?)\s+(is|are)\s+(.*)"
        ]
        
        for pattern in patterns:
            match = re.match(pattern, sent, re.IGNORECASE)
            if match:
                groups = match.groups()
                if len(groups) >= 3:
                    # Handle different pattern groups
                    if len(groups) == 3:
                        subject, _, desc = groups
                    else:  # For the last pattern with 4 groups
                        subject = f"{groups[0]} {groups[1]}"
                        desc = groups[3]
                    
                    if len(subject.split()) >= 1 and len(desc.split()) >= 1:
                        # Clean up the subject - remove trailing punctuation
                        subject = re.sub(r'[.,;:]$', '', subject.strip())
                        questions.append({
                            "question": f"What is {subject}?",
                            "answer": desc.strip(),
                            "source_sentence": sent
                        })
                        break  # Use first matching pattern

    # Improved fallback: use key sentences with more diversity
    if len(questions) < 5 and len(sentences) > 0:
        # Filter for substantial sentences
        important_sentences = [s for s in sentences if len(s.split()) > 8][:10]
        for i, sent in enumerate(important_sentences):
            # Create different question types for variety
            question_types = [
                "What is the main point?",
                "What does this describe?",
                "What key information is provided?",
                "What concept is explained here?",
                "What is being discussed?"
            ]
            q_type = random.choice(question_types)
            questions.append({
                "question": q_type,
                "answer": sent,
                "source_sentence": sent
            })
    
    return questions

# ---------------- Smart distractors ----------------
def generate_smart_distractors(answer, n=3):
    if not answer or len(answer.split()) == 0:
        return ["Option A", "Option B", "Option C"]
        
    words = answer.split()
    distractors = set()

    # Quick synonym replacement (limited attempts)
    for _ in range(min(15, n*3)):  # Increased attempts
        if len(distractors) >= n:
            break
        new_words = words.copy()
        idx = random.randint(0, len(words)-1)
        try:
            syns = wordnet.synsets(words[idx])
            if syns:
                # Try multiple lemmas for better variety
                lemmas = [lemma.name().replace("_", " ") for lemma in syns[0].lemmas()[:3]]
                for lemma in lemmas:
                    if lemma.lower() != words[idx].lower() and len(lemma.split()) == 1:
                        new_words[idx] = lemma
                        fake = " ".join(new_words)
                        if len(fake) > 5:  # Ensure reasonable length
                            distractors.add(fake)
                            break
        except:
            pass

    # Better fallback distractors
    filler = [
        "A different approach entirely", 
        "An alternative methodology",
        "Various other techniques", 
        "Multiple systems exist",
        "Several processes are possible",
        "Different concepts apply here",
        "Alternative frameworks exist",
        "Other methods are available"
    ]
    while len(distractors) < n:
        distractors.add(random.choice(filler))
    
    return list(distractors)[:n]

@st.cache_data(show_spinner="🔄 Generating content...", ttl=1800)
def make_mcqs(text, lang="English", max_questions=5):
    qa_pairs = extract_questions_from_text(text)[:max_questions]
    if not qa_pairs:
        return []
        
    mcqs = []
    for qa in qa_pairs:
        q = translate_text(qa["question"], lang)
        a = translate_text(qa["answer"], lang)
        distractors = [translate_text(d, lang) for d in generate_smart_distractors(qa["answer"])]
        options = distractors + [a]
        random.shuffle(options)
        mcqs.append({"question": q, "answer": a, "options": options})
    return mcqs

@st.cache_data(show_spinner="🔄 Creating flashcards...", ttl=1800)
def make_flashcards(text, lang="English", max_cards=10):
    qa_pairs = extract_questions_from_text(text)[:max_cards]
    flashcards = []
    for qa in qa_pairs:
        question = translate_text(qa["question"], lang)
        answer = translate_text(qa["answer"], lang)
        flashcards.append({"question": question, "answer": answer})
    return flashcards

# ---------------- Progress Tracking ----------------
def init_progress():
    if 'quiz_progress' not in st.session_state:
        st.session_state.quiz_progress = {
            'total_questions': 0,
            'correct_answers': 0,
            'incorrect_answers': 0,
            'quizzes_taken': 0,
            'flashcards_studied': 0
        }

def update_progress(correct=False, flashcard_studied=False):
    init_progress()
    if correct is not None:
        st.session_state.quiz_progress['total_questions'] += 1
        if correct:
            st.session_state.quiz_progress['correct_answers'] += 1
        else:
            st.session_state.quiz_progress['incorrect_answers'] += 1
    if flashcard_studied:
        st.session_state.quiz_progress['flashcards_studied'] += 1

# ---------------- Optimized Main App ----------------
def main():
    # Custom title with lighter green
    st.markdown("""
    <h1 style='color: #38ef7d; text-align: center; font-size: 3em; margin-bottom: 0;'>🌿Quillium</h1>
    <p style='color: #666; text-align: center; font-size: 1.2em; margin-top: 0;'>Quiz.Learn.Conquer</p>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    init_progress()
    if 'current_page' not in st.session_state:
        st.session_state.current_page = "Quiz"
    if 'flashcard_index' not in st.session_state:
        st.session_state.flashcard_index = 0
    if 'show_answer' not in st.session_state:
        st.session_state.show_answer = False
    if 'processed_file_id' not in st.session_state:
        st.session_state.processed_file_id = None

    # Sidebar navigation
    st.sidebar.markdown("""
    <div style='background: #1a1a1a; padding: 20px; border-radius: 10px; border-left: 4px solid #38ef7d; color: white;'>
        <h2 style='color: #38ef7d; margin-bottom: 20px;'>🌍 Navigation</h2>
    </div>
    """, unsafe_allow_html=True)
    
    page = st.sidebar.radio("Go to", ["Quiz", "Flashcards", "Progress"], label_visibility="collapsed")
    st.session_state.current_page = page

    # Indian languages only
    indian_languages = ["English", "Hindi", "Tamil", "Telugu", "Kannada", "Malayalam", 
                       "Bengali", "Marathi", "Gujarati", "Punjabi", "Urdu"]
    
    lang_choice = st.sidebar.selectbox("🌐 Choose Language", indian_languages)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <div style='background: #1a1a1a; padding: 15px; border-radius: 8px; border-left: 4px solid #38ef7d; color: #ccc;'>
        <h4 style='color: #38ef7d;'>📚 How to use:</h4>
        <p>1. Upload a PDF document<br>
        2. Choose your language<br>
        3. Start learning with quizzes or flashcards!</p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("📄 Upload a PDF document", type=["pdf"])

    # ---- Elegant Dark Theme CSS ----
    st.markdown("""
    <style>
    /* Main background */
    .stApp {
        background: #0f1116;
        color: #e0e0e0;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #38ef7d !important;
        font-weight: 600;
    }
    
    /* Buttons */
    .stButton>button {
        background: rgba(56, 239, 125, 0.1);
        color: #38ef7d;
        border: 1px solid #38ef7d;
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 500;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background: #38ef7d;
        color: #0f1116;
        border-color: #38ef7d;
        transform: translateY(-1px);
    }
    
    /* Flashcards */
    .flashcard-container {
        background: linear-gradient(135deg, rgba(56, 239, 125, 0.05) 0%, rgba(0, 0, 0, 0) 100%);
        border: 1px solid rgba(56, 239, 125, 0.3);
        border-radius: 16px;
        padding: 40px;
        margin: 20px auto;
        min-height: 250px;
        display: flex;
        align-items: center;
        justify-content: center;
        text-align: center;
        transition: all 0.3s ease;
    }
    .flashcard-container:hover {
        border-color: #38ef7d;
        transform: translateY(-2px);
    }
    
    /* Quiz options */
    .option-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 16px;
        margin: 8px 0;
        cursor: pointer;
        transition: all 0.3s ease;
        color: #e0e0e0;
        text-align: center;
    }
    .option-card:hover {
        background: rgba(56, 239, 125, 0.1);
        border-color: #38ef7d;
        transform: translateY(-2px);
    }
    .selected-option {
        background: rgba(56, 239, 125, 0.15) !important;
        border-color: #38ef7d !important;
        color: #38ef7d !important;
    }
    
    /* Progress cards */
    .progress-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px;
        margin: 10px;
        text-align: center;
        transition: all 0.3s ease;
    }
    .progress-card:hover {
        border-color: rgba(56, 239, 125, 0.5);
        transform: translateY(-2px);
    }
    .progress-card h2 {
        color: #38ef7d !important;
        font-size: 2em;
        margin: 10px 0;
    }
    .progress-card h3 {
        color: #ccc !important;
        font-size: 0.9em;
        margin: 5px 0;
    }
    </style>
    """, unsafe_allow_html=True)

    if uploaded_file:
        # Check if we need to reprocess the file
        current_file_id = f"{uploaded_file.name}_{uploaded_file.size}"
        
        if st.session_state.processed_file_id != current_file_id:
            st.session_state.processed_file_id = current_file_id
            # Clear previous cached data for this file
            st.cache_data.clear()
        
        with st.spinner("📄 Processing your document..."):
            raw_text, page_count = extract_text_from_pdf(uploaded_file)
        
        # Show PDF info
        st.sidebar.markdown(f"""
        <div style='background: #1a1a1a; padding: 15px; border-radius: 8px; border-left: 4px solid #38ef7d; color: #ccc;'>
            <h4 style='color: #38ef7d; margin-bottom: 15px;'>📊 Document Info</h4>
            <p style='margin: 5px 0;'>📄 <strong>Pages:</strong> {page_count}</p>
            <p style='margin: 5px 0;'>📝 <strong>Characters:</strong> {len(raw_text)}</p>
        </div>
        """, unsafe_allow_html=True)
        
        if len(raw_text) > 50 and not raw_text.startswith("Error"):
            max_q = min(10, max(3, page_count * 2))
            
            # Quiz Page
            if st.session_state.current_page == "Quiz":
                st.header("🎯 Quiz Mode")
                
                mcqs = make_mcqs(raw_text, lang=lang_choice, max_questions=max_q)
                
                if mcqs:
                    st.success(f"✅ Generated {len(mcqs)} questions in {lang_choice}")

                    for i, q in enumerate(mcqs):
                        st.markdown(f"### ❓ Q{i+1}: {q['question']}")

                        key_answered = f"answered_{i}"
                        if key_answered not in st.session_state:
                            st.session_state[key_answered] = None

                        # Options with immediate feedback
                        selected_option = st.radio(
                            f"Select an answer for Q{i+1}:",
                            q['options'],
                            key=f"radio_{i}",
                            index=None,
                            label_visibility="collapsed"
                        )
                        
                        if selected_option:
                            st.session_state[key_answered] = selected_option
                            if selected_option == q['answer']:
                                st.success("🎉 Correct! Well done!")
                                update_progress(correct=True)
                            else:
                                st.error(f"❌ Incorrect! The correct answer is: **{q['answer']}**")
                                update_progress(correct=False)
                        
                        st.markdown("---")
                else:
                    st.warning("⚠️ No questions could be generated from this PDF. The document might not contain suitable content.")

            # Flashcards Page
            elif st.session_state.current_page == "Flashcards":
                st.header("📚 Flashcard Mode")
                
                flashcards = make_flashcards(raw_text, lang=lang_choice, max_cards=max_q)
                
                if flashcards:
                    col1, col2, col3 = st.columns([1, 2, 1])
                    
                    with col2:
                        current_card = flashcards[st.session_state.flashcard_index]
                        
                        card_content = current_card['answer'] if st.session_state.show_answer else current_card['question']
                        
                        st.markdown(
                            f'<div class="flashcard-container">'
                            f'<div style="font-size: 1.3em; color: #e0e0e0; font-weight: 500;">{card_content}</div>'
                            f'</div>',
                            unsafe_allow_html=True
                        )
                        
                        # Flip button
                        if st.button("🔄 Flip Card", key="flip_btn", use_container_width=True):
                            st.session_state.show_answer = not st.session_state.show_answer
                            update_progress(flashcard_studied=True)
                        
                        # Navigation
                        nav_col1, nav_col2, nav_col3 = st.columns([1, 1, 1])
                        
                        with nav_col1:
                            if st.button("⬅️ Previous", use_container_width=True):
                                st.session_state.flashcard_index = (st.session_state.flashcard_index - 1) % len(flashcards)
                                st.session_state.show_answer = False
                        
                        with nav_col2:
                            st.markdown(f"<p style='text-align: center; color: #ccc;'>📖 Card {st.session_state.flashcard_index + 1} of {len(flashcards)}</p>", unsafe_allow_html=True)
                        
                        with nav_col3:
                            if st.button("Next ➡️", use_container_width=True):
                                st.session_state.flashcard_index = (st.session_state.flashcard_index + 1) % len(flashcards)
                                st.session_state.show_answer = False
                    
                    st.info("💡 Use the Flip Card button to reveal the answer!")
                
                else:
                    st.warning("⚠️ No flashcards could be generated from this PDF.")

            # Progress Page - FIXED: Now properly implemented
            elif st.session_state.current_page == "Progress":
                st.header("📊 Your Learning Progress")
                
                progress = st.session_state.quiz_progress
                
                # Progress metrics in cards
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.markdown(f"""
                    <div class="progress-card">
                        <h3>Total Questions</h3>
                        <h2>{progress['total_questions']}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    accuracy = (progress['correct_answers'] / progress['total_questions'] * 100) if progress['total_questions'] > 0 else 0
                    st.markdown(f"""
                    <div class="progress-card">
                        <h3>Accuracy</h3>
                        <h2>{accuracy:.1f}%</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    st.markdown(f"""
                    <div class="progress-card">
                        <h3>Correct Answers</h3>
                        <h2>{progress['correct_answers']}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col4:
                    st.markdown(f"""
                    <div class="progress-card">
                        <h3>Flashcards Studied</h3>
                        <h2>{progress['flashcards_studied']}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Progress visualization
                if progress['total_questions'] > 0:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Correct vs Incorrect chart
                        fig_correct = px.pie(
                            values=[progress['correct_answers'], progress['incorrect_answers']],
                            names=['Correct', 'Incorrect'],
                            title="Correct vs Incorrect Answers",
                            color=['Correct', 'Incorrect'],
                            color_discrete_map={'Correct': '#38ef7d', 'Incorrect': '#ff6b6b'}
                        )
                        fig_correct.update_traces(textinfo='percent+label')
                        st.plotly_chart(fig_correct, use_container_width=True)
                    
                    with col2:
                        # Progress over time (simplified)
                        st.markdown("""
                        <div class="progress-card" style="height: 300px; display: flex; align-items: center; justify-content: center;">
                            <div>
                                <h3>Keep Learning! 🚀</h3>
                                <p>Your progress is being tracked as you answer questions and study flashcards.</p>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                
                # Reset progress button
                if st.button("🔄 Reset Progress", type="secondary"):
                    st.session_state.quiz_progress = {
                        'total_questions': 0,
                        'correct_answers': 0,
                        'incorrect_answers': 0,
                        'quizzes_taken': 0,
                        'flashcards_studied': 0
                    }
                    st.rerun()

        else:
            st.error("❌ Could not extract enough text from this PDF. Please try a different document.")

    else:
        st.info("👆 Please upload a PDF document to get started!")
        st.markdown("""
        <div style='background: rgba(56, 239, 125, 0.05); border: 1px solid rgba(56, 239, 125, 0.3); border-radius: 16px; padding: 40px; text-align: center; margin: 20px 0;'>
            <h2 style='color: #38ef7d; margin-bottom: 20px;'>🌿 Welcome to Quillium!</h2>
            <p style='color: #ccc; font-size: 1.1em; line-height: 1.6;'>
            Upload a PDF to create interactive quizzes and flashcards in your preferred Indian language.
            </p>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()