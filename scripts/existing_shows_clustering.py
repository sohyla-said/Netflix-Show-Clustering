import pandas as pd


def load_data():
    global TITLE_CLUSTER_DF, CLUSTERS_INFO_DF
    TITLE_CLUSTER_DF = pd.read_csv("data/title_cluster.csv")
    
    CLUSTERS_INFO_DF = pd.read_csv("data/clusters_info.csv")


def get_show_cluster(show_title):
    show_title = show_title.strip()
    cluster = TITLE_CLUSTER_DF.loc[TITLE_CLUSTER_DF['title'] == show_title, 'cluster'].values[0]
    cluster_data = CLUSTERS_INFO_DF[CLUSTERS_INFO_DF['Cluster'] == cluster]
    return cluster_data['Title'].values[0], cluster_data

def get_similar_shows(show_title, cluster_num):
    similar_shows = TITLE_CLUSTER_DF[TITLE_CLUSTER_DF['cluster'] == cluster_num]['title']
    similar_shows = similar_shows[similar_shows != show_title].sample(n=5)
    return similar_shows.tolist()

if __name__ == '__main__':
    user_choice = input("Enter a show title: ")
    user_choice = user_choice.strip()

    load_data()

    cluster_title, cluster_data = get_show_cluster(user_choice)
    cluster_num = cluster_data['Cluster'].values[0]
    cluster_desc = cluster_data['Description'].values[0]
    cluster_type = cluster_data['Type'].values[0]

    print(f"Cluster Title: {cluster_num} {cluster_title}.\n")
    print(f"Cluster Description: {cluster_desc}.\n")   
    print(f"Cluster Type: {cluster_type}.\n") 

    similar_shows = get_similar_shows(user_choice, cluster_num)
    print(similar_shows)