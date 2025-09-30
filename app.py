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

st.set_page_config(page_title="Quillium", page_icon="🪶", layout="wide")

# ---------------- Translator ----------------
@st.cache_resource
def load_translator():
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

translator_tokenizer, translator_model = load_translator()

def translate_text(text, target_lang):
    if target_lang == "English":
        return text
    prefix_map = {
        "Spanish": ">>spa<< ", "French": ">>fra<< ", "German": ">>deu<< ",
        "Tamil": ">>tam<< ", "Hindi": ">>hin<< "
    }
    prefix = prefix_map.get(target_lang, "")
    inputs = translator_tokenizer(prefix + text, return_tensors="pt", truncation=True)
    outputs = translator_model.generate(**inputs, max_new_tokens=128)
    return translator_tokenizer.decode(outputs[0], skip_special_tokens=True)

# ---------------- PDF & QA ----------------
def extract_text_from_pdf(uploaded_file):
    try:
        doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
        text = " ".join([p.get_text("text") for p in doc if p.get_text("text").strip()])
        page_count = doc.page_count
        doc.close()
        return text, page_count
    except Exception as e:
        st.error(f"PDF error: {e}")
        return "", 0

def extract_questions_from_text(text):
    questions = []
    sentences = re.split(r'(?<=[.!?])\s+', text)

    for sent in sentences:
        sent = sent.strip()
        if len(sent.split()) < 4:  
            continue
        match = re.match(r"^(.*?)\s+(is|are|means|refers to|was|were)\s+(.*)", sent, re.IGNORECASE)
        if match:
            subject, _, desc = match.groups()
            if len(subject.split()) >= 1 and len(desc.split()) >= 1:
                questions.append({
                    "question": f"What is {subject.strip()}?",
                    "answer": desc.strip(),
                    "source_sentence": sent
                })

    if not questions and len(sentences) > 0:
        questions.append({
            "question": "Summarize this document.",
            "answer": sentences[0],
            "source_sentence": sentences[0]
        })
    return questions

# ---------------- Smart distractors ----------------
def generate_smart_distractors(answer, n=3):
    words = answer.split()
    distractors = set()

    # Try replacing one word with a synonym
    for _ in range(n*5):
        new_words = words.copy()
        idx = random.randint(0, len(words)-1)
        syns = wordnet.synsets(words[idx])
        if syns:
            lemma = syns[0].lemmas()[0].name().replace("_", " ")
            if lemma.lower() != words[idx].lower():
                new_words[idx] = lemma
                fake = " ".join(new_words)
                distractors.add(fake)
        if len(distractors) >= n:
            break

    # fallback generic distractors
    filler = ["concept", "idea", "method", "system", "process"]
    while len(distractors) < n:
        distractors.add(" ".join(random.sample(filler, min(3, len(words)))))
    
    return list(distractors)[:n]

def make_mcqs(text, lang="English", max_questions=5):
    qa_pairs = extract_questions_from_text(text)[:max_questions]
    mcqs = []
    for qa in qa_pairs:
        q = translate_text(qa["question"], lang)
        a = translate_text(qa["answer"], lang)
        distractors = [translate_text(d, lang) for d in generate_smart_distractors(qa["answer"])]
        options = distractors + [a]
        random.shuffle(options)
        mcqs.append({"question": q, "answer": a, "options": options})
    return mcqs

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
        st.session_state.quiz_progress['quizzes_taken'] += 1
    if flashcard_studied:
        st.session_state.quiz_progress['flashcards_studied'] += 1

# ---------------- Main App ----------------
def main():
    st.title("🪶Quillium")
    
    # Initialize session state
    init_progress()
    if 'current_page' not in st.session_state:
        st.session_state.current_page = "Quiz"
    if 'flashcard_index' not in st.session_state:
        st.session_state.flashcard_index = 0
    if 'show_answer' not in st.session_state:
        st.session_state.show_answer = False

    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Quiz", "Flashcards", "Progress"])
    st.session_state.current_page = page

    lang_choice = st.sidebar.selectbox("Choose Output Language", 
                                       ["English", "Spanish", "French", "German", "Tamil", "Hindi"])
    
    uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

    # ---- Enhanced CSS for modern design ----
    st.markdown("""
    <style>
    .option-card {
        padding: 20px;
        margin: 10px;
        border: 2px solid #e0e0e0;
        border-radius: 16px;
        cursor: pointer;
        transition: all 0.3s ease;
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 500;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .option-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 15px rgba(0, 0, 0, 0.2);
        border-color: #ff6b6b;
    }
    .selected-option {
        border-color: #ff6b6b !important;
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%) !important;
        transform: scale(1.02);
    }
    .flashcard {
        padding: 40px;
        margin: 20px auto;
        border: 2px solid #667eea;
        border-radius: 20px;
        text-align: center;
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        font-size: 1.2em;
        min-height: 200px;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
        cursor: pointer;
        transition: all 0.3s ease;
    }
    .flashcard:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.2);
    }
    .progress-card {
        padding: 20px;
        margin: 10px;
        border-radius: 15px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        text-align: center;
    }
    .cards-container {
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        gap: 15px;
    }
    </style>
    """, unsafe_allow_html=True)

    if uploaded_file:
        raw_text, page_count = extract_text_from_pdf(uploaded_file)
        if len(raw_text) > 50:
            max_q = 20 if page_count > 4 else 5
            
            # Quiz Page
            if st.session_state.current_page == "Quiz":
                st.header("🎯 Quiz Mode")
                mcqs = make_mcqs(raw_text, lang=lang_choice, max_questions=max_q)
                st.success(f"Generated {len(mcqs)} questions in {lang_choice} ✅")

                for i, q in enumerate(mcqs):
                    st.markdown(f"### Q{i+1}: {q['question']}")

                    # Initialize session state for each question
                    key_answered = f"answered_{i}"
                    if key_answered not in st.session_state:
                        st.session_state[key_answered] = None

                    # Modern option cards
                    st.markdown('<div class="cards-container">', unsafe_allow_html=True)
                    cols = st.columns(len(q['options']))
                    
                    for j, option in enumerate(q['options']):
                        col = cols[j]
                        selected_class = "selected-option" if st.session_state[key_answered] == option else ""
                        html = f'''
                        <div class="option-card {selected_class}" onclick="document.getElementById('btn_{i}_{j}').click()">
                            {option}
                        </div>
                        '''
                        col.markdown(html, unsafe_allow_html=True)
                        
                        # Hidden button to register selection
                        if col.button("Select", key=f"btn_{i}_{j}", help=f"Select option {j+1}"):
                            st.session_state[key_answered] = option
                            # Update progress
                            update_progress(correct=(option == q['answer']))
                    
                    st.markdown('</div>', unsafe_allow_html=True)

                    # Show feedback
                    if st.session_state[key_answered]:
                        if st.session_state[key_answered] == q['answer']:
                            st.success("✅ Correct! Well done!")
                        else:
                            st.error(f"❌ Incorrect! The correct answer is: **{q['answer']}**")
                    
                    st.markdown("---")

            # Flashcards Page
            elif st.session_state.current_page == "Flashcards":
                st.header("📚 Flashcard Mode")
                flashcards = make_flashcards(raw_text, lang=lang_choice, max_cards=max_q)
                
                if flashcards:
                    col1, col2, col3 = st.columns([1, 2, 1])
                    
                    with col2:
                        current_card = flashcards[st.session_state.flashcard_index]
                        
                        # Flashcard display
                        if st.session_state.show_answer:
                            card_content = current_card['answer']
                            card_color = "linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)"
                        else:
                            card_content = current_card['question']
                            card_color = "linear-gradient(135deg, #f093fb 0%, #f5576c 100%)"
                        
                        st.markdown(
                            f'<div class="flashcard" style="background: {card_color};" '
                            f'onclick="document.getElementById(\'flip_btn\').click()">'
                            f'<div style="font-size: 1.3em; font-weight: bold;">{card_content}</div>'
                            f'</div>',
                            unsafe_allow_html=True
                        )
                        
                        # Flip button
                        if st.button("Flip Card 🔄", key="flip_btn", use_container_width=True):
                            st.session_state.show_answer = not st.session_state.show_answer
                            update_progress(flashcard_studied=True)
                        
                        # Navigation buttons
                        nav_col1, nav_col2, nav_col3 = st.columns([1, 1, 1])
                        
                        with nav_col1:
                            if st.button("⬅️ Previous", use_container_width=True):
                                st.session_state.flashcard_index = (st.session_state.flashcard_index - 1) % len(flashcards)
                                st.session_state.show_answer = False
                        
                        with nav_col2:
                            st.markdown(f"**Card {st.session_state.flashcard_index + 1} of {len(flashcards)}**")
                        
                        with nav_col3:
                            if st.button("Next ➡️", use_container_width=True):
                                st.session_state.flashcard_index = (st.session_state.flashcard_index + 1) % len(flashcards)
                                st.session_state.show_answer = False
                    
                    st.info("💡 Click on the flashcard or use the 'Flip Card' button to reveal the answer!")
                
                else:
                    st.warning("No flashcards could be generated from this document.")

            # Progress Page
            elif st.session_state.current_page == "Progress":
                st.header("📊 Your Learning Progress")
                
                progress = st.session_state.quiz_progress
                
                # Progress metrics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.markdown(
                        f'<div class="progress-card">'
                        f'<h3>📝 Total Questions</h3>'
                        f'<h2>{progress["total_questions"]}</h2>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                
                with col2:
                    accuracy = (progress["correct_answers"] / progress["total_questions"] * 100) if progress["total_questions"] > 0 else 0
                    st.markdown(
                        f'<div class="progress-card">'
                        f'<h3>🎯 Accuracy</h3>'
                        f'<h2>{accuracy:.1f}%</h2>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                
                with col3:
                    st.markdown(
                        f'<div class="progress-card">'
                        f'<h3>✅ Correct Answers</h3>'
                        f'<h2>{progress["correct_answers"]}</h2>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                
                with col4:
                    st.markdown(
                        f'<div class="progress-card">'
                        f'<h3>📚 Flashcards Studied</h3>'
                        f'<h2>{progress["flashcards_studied"]}</h2>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                
                # Progress charts
                if progress["total_questions"] > 0:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Accuracy chart
                        fig_accuracy = go.Figure(go.Indicator(
                            mode = "gauge+number+delta",
                            value = accuracy,
                            domain = {'x': [0, 1], 'y': [0, 1]},
                            title = {'text': "Overall Accuracy"},
                            gauge = {
                                'axis': {'range': [None, 100]},
                                'bar': {'color': "darkblue"},
                                'steps': [
                                    {'range': [0, 50], 'color': "lightgray"},
                                    {'range': [50, 80], 'color': "gray"}],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': 90}}
                        ))
                        fig_accuracy.update_layout(height=300)
                        st.plotly_chart(fig_accuracy, use_container_width=True)
                    
                    with col2:
                        # Performance pie chart
                        labels = ['Correct', 'Incorrect']
                        values = [progress['correct_answers'], progress['incorrect_answers']]
                        colors = ['#00ff00', '#ff0000']
                        
                        fig_pie = px.pie(
                            values=values, 
                            names=labels, 
                            title="Answer Distribution",
                            color_discrete_sequence=colors
                        )
                        fig_pie.update_layout(height=300)
                        st.plotly_chart(fig_pie, use_container_width=True)
                
                # Reset progress button
                if st.button("🔄 Reset Progress", use_container_width=True):
                    st.session_state.quiz_progress = {
                        'total_questions': 0,
                        'correct_answers': 0,
                        'incorrect_answers': 0,
                        'quizzes_taken': 0,
                        'flashcards_studied': 0
                    }
                    st.rerun()

        else:
            st.error("❌ Could not read enough text from this PDF.")
    
    else:
        st.info("👆 Please upload a PDF document to get started!")

if __name__ == "__main__":
    main()