# Digital Library AI System

AI-powered digital library platform that provides semantic search, keyword search, advanced filtering, autocomplete, book recommendations, and clustering using Sentence-BERT, FastAPI, and scikit-learn.

---

## Features

- Semantic Search using Sentence-BERT embeddings
- Keyword Search
- Advanced Multi-Field Filtering
- Autocomplete with Fuzzy Matching
- Semantic Book Recommendations
- Cluster-Based Recommendations
- KMeans Clustering with Automatic Cluster Naming
- Failed Query Tracking
- REST API built with FastAPI
- Interactive Swagger Documentation

---

## Core Modules

1. Semantic Search
2. Hybrid Search and Filtering
3. Recommendation System
4. Clustering and Cluster Labeling

---

## Tech Stack

- Python
- FastAPI
- Sentence Transformers
- scikit-learn
- Pandas
- NumPy
- RapidFuzz
- OpenPyXL

---

## Required Dataset

Place your Excel dataset in the project root and rename it to:

```bash
library_data.xlsx
```

Required columns:

```text
Title
Abstract
Subject Headings
Faculty
Author
Publisher
Year
ISBN
Document Type
```

---

## API Endpoints

- `POST /search`
- `GET /autocomplete`
- `POST /recommend`
- `GET /clusters`
- `GET /failed-queries`

---

## Installation

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

---

## API Documentation

Open in your browser:

```bash
http://127.0.0.1:8000/docs
```

---

## Notes

- The dataset file is not included in the repository.
- The system generates `book_embeddings.npy` automatically on first run.
- Large generated files and local datasets should be ignored using `.gitignore`.

---

## Author

Ammar Jaafo
