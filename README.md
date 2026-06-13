# IR Assignment 1 - End-to-End Information Retrieval System

This project implements an end-to-end Information Retrieval system using Streamlit.
It supports dataset upload, text preprocessing, inverted index creation, phrase query processing, dictionary search comparison, tolerant retrieval, and final inference reporting.

## Files included

| File | Purpose |
|---|---|
| `app.py` | Main Streamlit application |
| `requirements.txt` | Python dependencies |
| `sample_news_dataset.csv` | Small sample dataset for testing/demo |
| `IR_Assignment1_Report.docx` | Report document template with implementation explanation and inference |

## Features implemented

1. **Streamlit workflow**
   - Upload CSV dataset
   - Select text column
   - Preview uploaded documents
   - Enter queries from the front end
   - Select preprocessing and retrieval options
   - Display intermediate and final outputs

2. **Text preprocessing**
   - Lowercasing
   - Hyphen handling
   - Tokenization
   - Stop-word removal
   - Stemming
   - Lemmatization
   - Inverted index creation and display

3. **Stemming vs lemmatization comparison**
   - Compares vocabulary size
   - Processes the same query using both methods
   - Shows retrieved document count and document IDs
   - Provides inference

4. **Phrase query processing**
   - Biword index representation
   - Positional index representation
   - Query results using both indexes
   - False-positive discussion
   - Accuracy inference

5. **Dictionary search**
   - Binary Search Tree implementation
   - B-Tree implementation
   - Multiple query testing
   - Search time and retrieval time comparison
   - Experimental result table

6. **Tolerant retrieval**
   - Edit-distance spelling correction
   - Wildcard query matching
   - Document retrieval after correction/expansion
   - Inference and limitations

7. **Inference and discussion**
   - Summarizes all compulsory report questions
   - Lists limitations and future improvements

## Installation

Create a virtual environment if required:

```bash
python -m venv venv
```

Activate it:

Windows:

```bash
venv\Scripts\activate
```

Linux/Mac:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run command

```bash
streamlit run app.py
```

## Dataset format

The app expects a CSV dataset. Ideally, the CSV should have a column named:

```text
text
```

If the column name is different, the app allows selecting the text column from the sidebar.

## Suggested demo steps

1. Run the app using `streamlit run app.py`.
2. Upload your CSV dataset or use the built-in sample dataset.
3. Open the **Text Preprocessing** tab and capture screenshots of:
   - Original text
   - Tokens
   - Stemmed and lemmatized tokens
   - Inverted index representation
4. Open the **Phrase Query Processing** tab and test phrases such as:
   - `economic growth`
   - `state of the art`
5. Open the **Dictionary Search** tab and test multiple terms such as:
   - `market, government, technology, football, policy`
6. Open the **Tolerant Retrieval** tab and test:
   - Misspelling: `goverment`
   - Wildcard: `govern*`
7. Open the **Inference and Discussion** tab and capture the final inference screenshot.

## Notes for final submission

Submit the following:

- `app.py`
- `requirements.txt`
- Dataset CSV used for the experiment
- Report document with screenshots from BITS Virtual Lab
- Demo evidence screenshots or screen recording
- README file

The screenshots should be taken from the BITS Virtual Lab environment because the assignment gives marks for virtual lab execution evidence.
