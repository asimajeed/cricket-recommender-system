# 🏏 Cricket Player Recommender System
**Optimizing Fantasy XI Selection using Machine Learning**

An end-to-end data pipeline and machine learning project that analyzes raw ball-by-ball delivery data to recommend the ultimate playing XI for T20, IT20, and ODI matches.

## ✨ Features
*   **Automated Data Extraction**: Processes thousands of YAML files containing historical match records using parallel processing for blazingly fast execution.
*   **Parquet Caching**: Implements smart caching mechanisms to reduce data loading times from minutes to seconds on subsequent runs.
*   **Intelligent Feature Engineering**: Aggregates career statistics for batters, bowlers, and all-rounders, taking into account recent form alongside lifetime averages.
*   **Condition-Aware Ranking**: Analyzes the context of upcoming matches (e.g., venue, match type) to adjust player scores dynamically.
*   **Explainable Scoring**: Uses a transparent weighted model (Performance Index Score) so you know exactly *why* a player was recommended.

## 🚀 Getting Started

### Prerequisites
Make sure you have Python 3 installed along with the required scientific libraries:
```bash
pip install pandas numpy scikit-learn pyyaml matplotlib seaborn pyarrow fastparquet
```

### Data Requirements
You will need the raw Cricsheet YAML data for male cricket matches.
1. Download the dataset from [Cricsheet (all.zip)](https://cricsheet.org/downloads/all.zip).
2. Extract the `*.yaml` files into a folder named `all_male` at the root of this project.

### Usage
Start Jupyter and run the main notebook:
```bash
jupyter notebook cricket_recommender.ipynb
```
On the first run, the system will parse all YAML files in the `all_male` directory. A cache will automatically be generated in `.parquet` format to speed up future executions.

## 📂 Project Structure
*   **`cricket_recommender.ipynb`**: The main notebook containing the data exploration, modeling pipeline, and visualization logic.
*   **`cricket_parser.py`**: A standalone, high-performance module responsible for parsing YAML match data and handling the Parquet caching layer.
*   **`model_evaluation_guide.md`**: Documentation detailing strategies to backtest and validate the generated recommendations.
*   **`all_male/`** *(not tracked)*: The directory where raw YAML delivery data should reside.

*Project developed for CS-4053 Recommender Systems | FAST-NUCES Karachi | Spring 2026*
