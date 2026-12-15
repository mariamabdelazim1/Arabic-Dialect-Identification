# Arabic Dialect Identification

## Project Overview

Arabic Dialect Identification is a Natural Language Processing
(NLP) project designed to classify Arabic text into 18
country-level dialect classes using machine learning,
deep learning, and transformer-based approaches.

The project includes four trained models and an interactive
Streamlit application that allows users to select a model,
enter Arabic text, and receive dialect predictions.

## Supported Arabic Dialects

Egypt, Saudi Arabia, United Arab Emirates, Bahrain, Algeria,
Iraq, Jordan, Kuwait, Lebanon, Libya, Morocco, Oman,
Palestine, Qatar, Sudan, Syria, Tunisia, and Yemen.

## Implemented Models

### Model 1 - Classical Machine Learning

- Word-level TF-IDF
- Character-level TF-IDF
- Linear Support Vector Classifier (LinearSVC)
- Hyperparameter optimization

### Model 2 - Deep Learning

- Convolutional Neural Network (CNN)
- Bidirectional Long Short-Term Memory (BiLSTM)
- Word and character representations

### Model 3 - Transformer

- Fine-tuned MARBERT
- Multiple pooling methods
- Arabic contextual representations
- Dialect classification head

### Model 4 - Ensemble

A weighted combination of calibrated model predictions:

- MARBERT: 60%
- SVM: 40%

## Final Test Results

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Word + Character SVM | 58.39% | 55.54% |
| CNN + BiLSTM | 55.72% | 52.79% |
| MARBERT | 67.21% | 65.02% |
| Ensemble | **68.45%** | **66.25%** |

The ensemble achieved the highest test accuracy and Macro-F1.

## Project Features

- Exploratory Data Analysis (EDA)
- Arabic text preprocessing
- Fixed training, validation, and test splits
- Four classification models
- Model performance comparison
- Confusion matrices
- Classification reports
- Error analysis of 20 misclassified examples
- Interactive Streamlit frontend

## Project Structure

```text
Arabic-Dialect-Identification/
|-- EDA_Preprocessing.ipynb
|-- Model1_Word_Char_SVM.ipynb
|-- model2_cnn_bilstb.ipynb
|-- model3.ipynb
|-- model4_ensemble.ipynb
|-- app.py
|-- inference.py
|-- requirements_frontend.txt
|-- final_evaluation.py
|-- error_analysis.py
|-- complete_error_review.py
|-- final_evaluation/
|-- error_analysis/
|-- experiment3_reports.zip
|-- README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/mariamabdelazim1/Arabic-Dialect-Identification.git
cd Arabic-Dialect-Identification
```

### 2. Create a virtual environment

Python 3.12 is recommended.

For Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements_frontend.txt
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.48.3 safetensors tensorflow matplotlib
```

GPU support is optional for frontend inference.
Matching the TensorFlow version used during Model 2 training
is recommended if compatibility problems occur.

## Download the Trained Models

All trained models are available in
[GitHub Release v1.0.0](https://github.com/mariamabdelazim1/Arabic-Dialect-Identification/releases/tag/v1.0.0).

Download the following files into the project directory:

- topic9_model1_word_char.zip
- topic9_model2_hybrid.zip
- topic9_model3_multipooling.zip
- experiment3_predictor.zip

Extract the archives using PowerShell:

```powershell
Expand-Archive -LiteralPath ".\topic9_model1_word_char.zip" -DestinationPath ".\models\model1" -Force
Expand-Archive -LiteralPath ".\topic9_model2_hybrid.zip" -DestinationPath ".\models\model2" -Force
Expand-Archive -LiteralPath ".\topic9_model3_multipooling.zip" -DestinationPath ".\models\model3" -Force
Expand-Archive -LiteralPath ".\experiment3_predictor.zip" -DestinationPath ".\models\model4" -Force
```

No model retraining is required.

## Dataset

The dataset and preprocessing outputs are provided in
`project_data.zip` in GitHub Release v1.0.0.

Extract the archive into the main project directory:

```powershell
Expand-Archive -LiteralPath ".\project_data.zip" -DestinationPath "." -Force
```

The dataset is required for training and reproducing evaluation
results, but it is not required for frontend predictions.

## Run the Streamlit Application

```powershell
python -m streamlit run app.py --theme.base light --theme.primaryColor "#087D73" --theme.backgroundColor "#F5F7FB" --theme.secondaryBackgroundColor "#FFFFFF" --theme.textColor "#14243A"
```

Open the application in your browser:

http://localhost:8501

### How to Use

1. Select one of the four classification models.
2. Enter an Arabic sentence.
3. Click Predict Dialect.
4. View the predicted country-level dialect.
5. View the top three predictions.

## Evaluation

The models were evaluated using Accuracy and Macro-F1
on the fixed independent test dataset.

The best-performing model achieved:

- Test samples: 45,823
- Correct predictions: 31,364
- Incorrect predictions: 14,459
- Test accuracy: 68.45%
- Test Macro-F1: 66.25%

The final evaluation results are available in the
`final_evaluation` directory.

## Error Analysis

Twenty misclassified examples from the final ensemble
were reviewed and categorized.

| Error Category | Count | Percentage |
|---|---:|---:|
| Limited Dialect Cues | 6 | 30% |
| Named Entity and Topic Bias | 4 | 20% |
| Regional Dialect Overlap | 4 | 20% |
| Mixed or Conflicting Dialect Cues | 3 | 15% |
| Poetry and Non-Conversational Text | 2 | 10% |
| Code-Switching | 1 | 5% |

These percentages describe the selected 20 examples,
not the entire population of classification errors.

Detailed results are available in the `error_analysis`
directory.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- TensorFlow
- Keras
- PyTorch
- Hugging Face Transformers
- Matplotlib
- Streamlit
- Jupyter Notebook

## Conclusion

Transformer-based representations significantly improved
classification performance compared with the classical
and neural baselines.

Combining MARBERT with SVM further improved performance,
achieving a final test accuracy of 68.45% and a Macro-F1
score of 66.25%.

## Academic Project

Natural Language Processing Course Project
Arabic Dialect Identification
