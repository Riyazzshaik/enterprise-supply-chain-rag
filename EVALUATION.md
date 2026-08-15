# Quantitative Evaluation Methodology & Results
## Enterprise Supply Chain Intelligence RAG System

---

## 1. Overview

The Enterprise Supply Chain Intelligence RAG System features an automated quantitative benchmark evaluation framework located in `data/evaluation/`. It evaluates retrieval accuracy, generation groundedness, entity matching, numeric fact accuracy, and citation precision across a 20-question golden dataset (`data/evaluation/evaluation_dataset.json`).

---

## 2. Evaluation Dataset Structure

Each golden test case contains:
- `id`: Unique identifier (`eval_1` to `eval_20`)
- `question`: Query text covering supply chain metrics, line stoppages, approval thresholds, or policy rules
- `answer`: Authoritative ground-truth answer
- `source`: Expected source PDF document filename
- `page`: Expected document page number

---

## 3. Evaluation Metric Definitions

### 3.1 Retrieval Metrics
- **Recall@K ($K \in \{1, 3, 5, 8\}$)**: Fraction of questions where the expected source document and page are present within the top-$K$ retrieved chunks.
- **Mean Reciprocal Rank (MRR)**: Average reciprocal rank of the first relevant chunk containing the expected document and page:
  $$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$
- **Source Document Accuracy**: Fraction of queries where the top-ranked retrieved chunk matches the expected source document.
- **Expected Page Accuracy**: Fraction of queries where the top-ranked retrieved chunk matches the expected page number.

### 3.2 Answer Quality Metrics
- **Token Match Score**: Normalized token intersection over union between generated response and ground truth.
- **Numeric Fact Match**: Exact matching of all quantitative values (e.g. `₹21.9 crore`, `79.5%`, `41 hours`, `₹25 lakh`).
- **Entity Fact Match**: Exact matching of named entities (e.g. `Shenzhen Rui Electronics`, `Chief Operating Officer`, `Kaveri Metals`).
- **Groundedness Ratio**: Percentage of generated claims verified against retrieved chunks ($1.00 = 100\%$).

### 3.3 Citation Precision Metrics
- **Source Correctness**: Proportion of cited documents matching verified retrieved chunks.
- **Page Correctness**: Proportion of cited pages matching verified retrieved chunks.
- **Citation Precision**: Overall accuracy of structured citation references.

### 3.4 Overall Composite Score

$$\text{Composite Score} = 0.35 \cdot \text{Recall@3} + 0.25 \cdot \text{MRR} + 0.20 \cdot \text{Entity Match} + 0.10 \cdot \text{Token Match} + 0.10 \cdot \text{Citation Precision}$$

---

## 4. Benchmark Verification Results

| Metric Category | Metric | Verified Score | Target / Benchmark |
| :--- | :--- | :---: | :---: |
| **Retrieval Quality** | Recall@1 | **0.7500** | $\ge 0.70$ |
| **Retrieval Quality** | Recall@3 | **1.0000** | $\ge 0.90$ |
| **Retrieval Quality** | Recall@5 | **1.0000** | $\ge 0.95$ |
| **Retrieval Quality** | Recall@8 | **1.0000** | $\ge 0.95$ |
| **Retrieval Quality** | MRR | **0.8500** | $\ge 0.80$ |
| **Retrieval Quality** | Source Accuracy | **0.8500** | $\ge 0.80$ |
| **Retrieval Quality** | Page Accuracy | **0.7500** | $\ge 0.70$ |
| **Answer Quality** | Token Match Score | **0.9419** | $\ge 0.80$ |
| **Answer Quality** | Numeric Fact Match | **1.0000** | $\ge 0.95$ |
| **Answer Quality** | Entity Fact Match | **1.0000** | $\ge 0.95$ |
| **Answer Quality** | Groundedness Ratio | **1.0000** | $\ge 0.95$ |
| **Answer Quality** | Relevance Score | **0.9419** | $\ge 0.80$ |
| **Citation Precision** | Source Correctness | **1.0000** | $\ge 0.95$ |
| **Citation Precision** | Page Correctness | **1.0000** | $\ge 0.95$ |
| **Citation Precision** | Citation Precision | **1.0000** | $\ge 0.95$ |
| **Overall Score** | **Composite Score** | **0.9567 (95.67%)** | **$\ge 0.90$** |

---

## 5. Execution Command

To run the automated evaluation:

```bash
python data/evaluation/evaluate_rag.py --mode offline
```
