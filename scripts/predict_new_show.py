import pandas as pd
import joblib
import numpy as np

def load_models():
    global GENRE_ENCODER, RATING_ENCODER, SCALER, MODEL
    GENRE_ENCODER = joblib.load('models/genre_encoder.pkl')
    RATING_ENCODER = joblib.load('models/rating_encoder.pkl')
    SCALER = joblib.load('models/scaler.pkl')
    MODEL = joblib.load('models/kmeans_model.pkl')

    print("Models loaded successfully")

def load_data():
    global TITLE_CLUSTER_DF, CLUSTERS_INFO_DF
    TITLE_CLUSTER_DF = pd.read_csv("data/title_cluster.csv")
    CLUSTERS_INFO_DF = pd.read_csv("data/clusters_info.csv")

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

def get_similar_shows(cluster):
    similar_shows = TITLE_CLUSTER_DF[TITLE_CLUSTER_DF['cluster'] == cluster]['title']
    return similar_shows.sample(n=5).tolist()

if __name__ == '__main__':
    load_models()
    load_data()
    new_show = {
    'type': 'Movie',
    'rating': 'PG-13',
    'duration': 90,
    'genres': ['Documentaries']
}
    data = preprocess(new_show)
    cluster_data = predict_cluster(data)
    cluster_num = cluster_data['Cluster'].values[0]
    cluster_title = cluster_data['Title'].values[0]
    cluster_desc = cluster_data['Description'].values[0]
    cluster_type = cluster_data['Type'].values[0]

    print(f"Cluster Title: {cluster_num} {cluster_title}.\n")
    print(f"Cluster Description: {cluster_desc}.\n")   
    print(f"Cluster Type: {cluster_type}.\n") 

    similar_shows = get_similar_shows(cluster_num)
    print(similar_shows)

    
    