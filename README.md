# End-to-End Question Answering System with RAG

An extractive Question Answering system using Retrieval-Augmented Generation (RAG) with FAISS for efficient document retrieval, fine-tuned on SQuAD 2.0 dataset based on DistilBERT.

## Model Architecture

- **Base Model**: DistilBERT - `distilbert-base-uncased`
- **Retrieval**: FAISS (Facebook AI Similarity Search)
- **Task**: Extractive Question Answering (span prediction)
- **Dataset**: SQuAD 2.0 (Stanford Question Answering Dataset)
- **Supports**: Answerable and unanswerable questions

## System Overview
```
Input: Question + Document Corpus
  ↓
Retrieval Stage (FAISS)
  - Encode question → 768-dim embedding
  - Search top-k similar documents
  - Return relevant contexts
  ↓
Reader Stage (DistilBERT QA)
  - Tokenize: [CLS] question [SEP] context [SEP]
  - Forward pass through DistilBERT
  - Predict start/end logits
  ↓
Post-processing
  - Extract answer span from context
  - Calculate confidence score
  - Return answer or "No answer"
  ↓
Output: Answer text + confidence score
```
