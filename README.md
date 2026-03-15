# Netflix Show Clustering & Recommendation

## Goal

Group Netflix titles into clusters of similar shows using unsupervised learning. This enables a recommendation-style system that suggests shows based on similarity, not just popularity or genre.

## Project Structure

```
Netflix_show_clustering/
│
├── data/
│   ├── netflix_titles.csv           # Raw Netflix data
│   ├── preprocessed_dataset.csv     # Cleaned & feature-engineered data
│   ├── title_cluster.csv            # Show-to-cluster mapping
│   ├── clusters_info.csv            # Cluster descriptions
│   ├── genres.csv                   # List of genre labels
│   ├── ratings.csv                  # List of rating labels
│
├── models/
│   ├── genre_encoder.pkl            # MultiLabelBinarizer for genres
│   ├── rating_encoder.pkl           # LabelEncoder for ratings
│   ├── scaler.pkl                   # MinMaxScaler for features
│   ├── kmeans_model.pkl             # Trained KMeans clustering model
│
├── scripts/
│   ├── train_kmeans_recommender.py  # Model training & artifact saving
│   ├── recommend_by_title.py        # CLI for recommendations
│   ├── predict_new_show.py          # Predict cluster for new show
│   ├── existing_shows_clustering.py # Recommend for existing shows
│
├── UI/
│   ├── interface.py                 # Streamlit app for recommendations
│   ├── existing_shows.py            # Streamlit app for existing shows
│
├── notebokks/
│   ├── Data_preparation.ipynb       # Data cleaning & feature engineering
│   ├── clustering.ipynb             # Clustering analysis
│
└── README.md                        # Project documentation
```

## Data Preparation Steps

1. Load raw Netflix data (`netflix_titles.csv`).
2. Clean missing values, drop irrelevant columns.
3. Extract genres, encode as multi-hot vectors.
4. Encode ratings and show type.
5. Normalize duration and rating features.
6. Save processed data, encoders and scalers for later use.

## Model Training Steps

1. Use Elbow method and silhouette score to choose best K value.
2. Use KMeans clustering on processed features to group shows.
3. Save cluster assignments and cluster info.
4. Use PCA to reduce dimensions and visualize results.
5. Persist trained model for inference.

## UI Overview

- Built with Streamlit for easy interaction.
- Two modes:
  - Select an existing show to see its cluster and get similar recommendations.
  - Enter new show info (type, rating, genres, duration) to predict its cluster and get recommendations.
- Displays cluster details and top similar shows.

---

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/sohyla-said/Netflix-Show-Clustering.git
cd Netflix_show_clustering
```

### 2. Install Required Libraries

Create a virtual environment (optional but recommended):

```bash
python -m venv venv
source venv/bin/activate   # On Linux/Mac
venv\Scripts\activate     # On Windows
```

Install dependencies:

```bash
pip install pandas numpy scikit-learn streamlit joblib
```

### 3. Data Preparation & Model Training

Run the notebook(s) for data cleaning, feature engineering and model training:

- `notebokks/Data_preparation.ipynb`
- `notebokks/clustering.ipynb`


### 4. Run the Streamlit UI

```bash
streamlit run UI/interface.py
```

