🪶 Quillium
Quillium is an AI-powered intelligent question and flashcard generator for PDFs and text content. Designed for Indian languages, it transforms your notes into interactive quizzes and flashcards for smarter learning.

Tagline: "From Notes to Knowledge – Learn Smarter, Faster!"

🌟 Features
📄 Upload PDFs or paste text to generate content

🌍 Supports multiple Indian languages: Hindi, Tamil, Telugu, Kannada, Malayalam, Bengali, Marathi, Gujarati, Punjabi, Urdu, and English

🤖 AI-powered question extraction to create multiple-choice questions (MCQs)

🎯 Smart distractors for MCQs to make quizzes challenging

📚 Flashcard mode with click-to-flip functionality

📊 Track your learning progress with interactive stats and charts

🎨 Minimalist, elegant green-themed UI for a pleasant learning experience

⚡ Quick Start
1. Clone the repository
bash
git clone <repo-url>
cd notesToQuiz
2. Set up a virtual environment
bash
python -m venv venv

# Activate it:
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
3. Install dependencies
bash
pip install -r requirements.txt
4. Run the app
bash
streamlit run app.py
5. Use the app
Upload a PDF or paste text

Choose your preferred Indian language

Generate quizzes or flashcards instantly!

🛠 Features in Detail
MCQs
Auto-generated from PDFs

Includes smart distractors

Click an answer to reveal correctness

Flashcards
Flip to reveal answers

Navigate between cards with next/previous buttons

Progress Dashboard
Tracks total questions attempted, accuracy, correct answers, and flashcards studied

Visualizes performance with interactive charts

📋 Requirements
Create a requirements.txt file with:

txt
streamlit==1.28.0
PyMuPDF==1.23.0
transformers==4.35.0
torch==2.0.1
nltk==3.8.1
pandas==2.1.0
plotly==5.17.0
🚀 Usage
Upload: Drag and drop your PDF file

Select Language: Choose from 11 Indian languages

Generate: Click to create quizzes or flashcards

Learn: Interact with the content and track your progress

📌 Notes
PDFs should be text-based, not scanned images

Large PDFs may take longer to process

First-time runs download AI translation models (~hundreds of MB)

For optimal performance, use PDFs with clear textual content