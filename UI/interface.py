import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load CSV and KMeans
TITLE_CLUSTER_DF = pd.read_csv("data/title_cluster.csv")
CLUSTERS_INFO_DF = pd.read_csv("data/clusters_info.csv")
GENRES = pd.read_csv("data/genres.csv")
RATINGS = pd.read_csv("data/ratings.csv")

GENRE_ENCODER = joblib.load('models/genre_encoder.pkl')
RATING_ENCODER = joblib.load('models/rating_encoder.pkl')
SCALER = joblib.load('models/scaler.pkl')
MODEL = joblib.load('models/kmeans_model.pkl')

def preprocess(new_show):
    type = new_show['type']
    # encode the type
    type_feature = [1]
    if type.lower() == 'movie':
        type_feature = [0]
    
    # encode the genre
    genre_feature = GENRE_ENCODER.transform([new_show['genres']])

    # encode rating
    rating_feature = RATING_ENCODER.transform([new_show['rating']])

    # scale features --> duration and rating
    rating_feature = SCALER.transform([rating_feature])
    duration_feature = SCALER.transform([[new_show['duration']]])

    X_new = np.hstack([
    np.array(type_feature).ravel(),
    np.array(rating_feature).ravel(),
    np.array(duration_feature).ravel(),
    np.array(genre_feature).ravel()
    ])

    return X_new

def predict_cluster(data):
    predicted_cluster = MODEL.predict(data.reshape(1, -1))[0]
    cluster_data = CLUSTERS_INFO_DF[CLUSTERS_INFO_DF['Cluster'] == predicted_cluster]
    return cluster_data


def get_show_cluster(show_title):
    show_title = show_title.strip()
    cluster = TITLE_CLUSTER_DF.loc[TITLE_CLUSTER_DF['title'] == show_title, 'cluster'].values[0]
    cluster_data = CLUSTERS_INFO_DF[CLUSTERS_INFO_DF['Cluster'] == cluster]
    return cluster_data

st.title("Netflix Show Recommender")

# Allow user to choose mode
mode = st.radio(
    "How would you like to get recommendations?",
    ["Select existing show", "Enter new show info"]
)

if mode == "Select existing show":
    # Allow user to choose a show title --> Dropdown for user
    user_choice = st.selectbox("Choose a show", TITLE_CLUSTER_DF['title'])

    # Get cluster of selected show
    cluster_data = get_show_cluster(user_choice)

    cluster_title = cluster_data['Title'].values[0]
    cluster_num = cluster_data['Cluster'].values[0]
    cluster_desc = cluster_data['Description'].values[0]
    cluster_type = cluster_data['Type'].values[0]

    # Recommend similar shows
    similar_shows = TITLE_CLUSTER_DF[TITLE_CLUSTER_DF['cluster'] == cluster_num]['title']
    similar_shows = similar_shows[similar_shows != user_choice].sample(n=5)

    # Display cluster info
    st.subheader(f"Cluster {cluster_num}: {cluster_title}")
    st.write(f"**Description:** {cluster_desc}")
    st.write(f"**Type:** {cluster_type}")

    st.write("**Recommended shows:**")
    for show in similar_shows:
        st.write(f"- {show}")

else:
    type_choice = st.selectbox("Choose Show Type", ['Movie', 'TV show'])
    rating_choice = st.selectbox("Choose Show Rating", RATINGS['rating'])
    genre_choice = st.multiselect("Choose Show Genres", GENRES['genre'])
    duration_choice = st.number_input("Enter Show duration")

    new_show = {
    'type': type_choice,
    'rating': rating_choice,
    'duration': duration_choice,
    'genres': genre_choice
    }

    data = preprocess(new_show)
    cluster_data = predict_cluster(data)
    cluster_num = cluster_data['Cluster'].values[0]
    cluster_title = cluster_data['Title'].values[0]
    cluster_desc = cluster_data['Description'].values[0]
    cluster_type = cluster_data['Type'].values[0]

    similar_shows = TITLE_CLUSTER_DF[TITLE_CLUSTER_DF['cluster'] == cluster_num]['title']
    similar_shows = similar_shows.sample(n=5)

    # Display cluster info
    st.subheader(f"Cluster {cluster_num}: {cluster_title}")
    st.write(f"**Description:** {cluster_desc}")
    st.write(f"**Type:** {cluster_type}")

    st.write("**Recommended shows:**")
    for show in similar_shows:
        st.write(f"- {show}")