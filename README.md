# 🎧 Product Feedback Intelligence Tool

An NLP-powered PM dashboard that automatically processes Spotify Play Store 
reviews, clusters them into themes, and generates a prioritized feature backlog.

## What It Does
- Scrapes 5,000+ real Play Store reviews
- Converts reviews to semantic embeddings using Hugging Face MiniLM
- Auto-clusters feedback into 8 themes using KMeans
- Scores themes by frequency, sentiment & recency
- Outputs a ranked feature backlog for sprint planning

## Tech Stack
Python · Sentence Transformers · KMeans · TextBlob · Streamlit · Plotly · Pandas

## Dashboard Sections
- Prioritized Feature Backlog
- Sentiment Breakdown per Theme
- Theme Deep Dive with sample reviews
- Export to CSV for sprint planning

## Dataset
5,000 Spotify Play Store reviews scraped via google-play-scraper (May 2026)

## Author
Gokul Raj Rajasekaran — NIT Warangal
