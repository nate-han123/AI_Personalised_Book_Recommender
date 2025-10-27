# 📚 Book Fest - AI Book Recommendation System

An intelligent book recommendation system that uses **local AI models** to help you discover books at bookstores and festivals based on your personal preferences.

## 🎯 What This App Does

1. **Save Your Favorite Books** - Input books you love
2. **Take a Photo** - Upload image of bookshelf/book display
3. **Get Smart Recommendations** - AI extracts titles and recommends top 3-5 books based on similarity to your preferences

## 🆓 100% Free & Local

- ✅ No API costs
- ✅ Runs on your computer
- ✅ No data sent to external services (except Google Books for metadata)
- ✅ Unlimited usage

## 🛠️ Tech Stack

**Backend:** Python + Flask
**AI Models (Local):**
- `sentence-transformers` - Text embeddings for similarity matching
- `easyocr` - Image text extraction (OCR)

**Data:** Google Books API (free)

## 🚀 How to Run

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Application
```bash
python app.py
```

### 3. Open in Browser
Navigate to `http://localhost:5000`

## 📖 How It Works (Learning Notes)

### Embeddings
- Converts book summaries into vectors (arrays of numbers)
- Similar books have similar vectors
- Uses cosine similarity to compare

### OCR (Optical Character Recognition)
- EasyOCR analyzes the image
- Detects text regions
- Extracts book titles

### Recommendation Algorithm
1. User's favorite books → embeddings
2. Detected books from image → embeddings
3. Calculate similarity scores
4. Rank and return top matches

## 📁 Project Structure
```
Book_Fest/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── config.py             # Configuration settings
├── data/                 # User preferences (JSON)
├── uploads/              # Temporary image uploads
├── services/
│   ├── book_service.py   # Book metadata & preferences
│   ├── ocr_service.py    # Image text extraction
│   └── recommendation_service.py  # Similarity & ranking
└── templates/
    └── index.html        # Frontend UI
```

## 🎓 Learning Goals

This project teaches:
- Working with local AI models
- Semantic similarity using embeddings
- OCR and computer vision basics
- REST API development
- Full-stack AI application architecture

---

**Built as a learning project to understand AI application development** 🚀

