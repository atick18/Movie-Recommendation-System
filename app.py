from huggingface_hub import hf_hub_download
import streamlit as st
import pandas as pd
import pickle
import requests

# Fetch movie poster from TMDB API
def fetch_poster(movie_id):

    url = "https://api.themoviedb.org/3/movie/{}?api_key=8265bd1679663a7ea12ac168da84d2e8".format(movie_id)

    response = requests.get(url)
    data = response.json()

    poster_path = data.get('poster_path')

    if poster_path:
        full_path = "https://image.tmdb.org/t/p/w500/" + poster_path
        return full_path

    return None


# Load movie data
movie_list = pickle.load(open('movies.pkl', 'rb'))

# Download similarity matrix from Hugging Face
similarity_path = hf_hub_download(
    repo_id="atick18/movie-recommendation-data",
    filename="similarity.pkl",
    repo_type="model"
)

similarity = pickle.load(open(similarity_path, 'rb'))

# Streamlit application title
st.title("Movie Recommendation System")


# Recommendation function
def recommend(movie):

    # Find the index of selected movie
    index = movie_list[movie_list['title'] == movie].index[0]

    # Calculate similarity scores
    distances = sorted(
        list(enumerate(similarity[index])),
        reverse=True,
        key=lambda x: x[1]
    )

    # Store recommended movie names and posters
    recommended_movie_names = []
    recommended_movie_posters = []

    # Get top 5 recommendations
    for i in distances[1:6]:

        movie_id = movie_list.iloc[i[0]].movie_id
        movie_name = movie_list.iloc[i[0]].title

        recommended_movie_names.append(movie_name)

        poster = fetch_poster(movie_id)
        recommended_movie_posters.append(poster)


    # Display recommendations
    st.subheader("Recommended Movies")

    cols = st.columns(5)

    for col, name, poster in zip(cols, recommended_movie_names, recommended_movie_posters):

        with col:

            if poster:
                st.image(poster)

            st.write(name)


# Movie selection dropdown
selected_movie_name = st.selectbox(
    'Select a movie:',
    movie_list['title'].values
)


# Recommend button
if st.button('Recommend'):
    recommend(selected_movie_name)
