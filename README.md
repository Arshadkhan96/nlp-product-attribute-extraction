# NLP Product Attribute Extraction

## Overview

This project extracts structured fashion product attributes from unstructured product descriptions using Machine Learning.

## Attributes Extracted

- Silhouette
- Fabric
- Neckline
- Sleeve
- Length
- Embellishment
- Color
- Category

## Tech Stack

- Python
- Pandas
- Scikit-Learn
- FastAPI
- Joblib

## Dataset

50+ manually labeled product descriptions.

## Model

TF-IDF + Random Forest Classifier

## API Endpoint

POST /extract

### Sample Input

```json
{
  "description": "Lace mermaid wedding dress with long sleeves and scalloped hem"
}
```

### Sample Output

```json
{
  "silhouette": "Mermaid",
  "fabric": "Lace",
  "neckline": "Illusion",
  "sleeve": "Long Sleeve",
  "length": "Floor",
  "embellishment": "Scalloped",
  "color": "White",
  "category": "Wedding Dress"
}
```

## Evaluation

Silhouette: 82%

Fabric: 91%

Neckline: 73%

Sleeve: 82%

Length: 100%

Embellishment: 73%

Color: 9%

Category: 82%

Overall F1 Score: ~0.74

## Failure Cases

- Multiple colors in one description
- Rare fabrics not present in dataset
- Ambiguous necklines
- Very short descriptions