import pandas as pd
import ast #Abstract Syntax Tree

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("tmdb_5000_movies.csv")

# Keep only required columns
movies = movies[["title","genres","keywords","overview","tagline"]]

# Handle missing values
movies = movies.fillna("")

# Convert JSON-like text into clean words
def convert(text):
    result = []
    try:
        data = ast.literal_eval(text)
        for item in data:
            result.append(item["name"])
    except:
        pass
    return " ".join(result)

# Apply conversion
movies["genres"] = movies["genres"].apply(convert)
movies["keywords"] = movies["keywords"].apply(convert)

# Create combined content column
movies["content"] = (
    movies["genres"] + " " +
    movies["keywords"] + " " +
    movies["overview"] + " " +
    movies["tagline"]
)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(movies["content"])

# Similarity matrix
similarity_matrix = cosine_similarity(tfidf_matrix)

# Function to show movie details
def show_movie_info(index):

    print("\n==============================")
    print("MOVIE INFORMATION")
    print("==============================")

    print("Title:", movies.iloc[index]["title"])
    print("\nGenres:", movies.iloc[index]["genres"])
    print("\nKeywords:", movies.iloc[index]["keywords"])
    print("\nOverview:", movies.iloc[index]["overview"])
    print("\nTagline:", movies.iloc[index]["tagline"])
    print("==============================\n")


# Recommendation function
def recommend(movie_name):
    movie_name = movie_name.lower()
    movie_index = None

    for index, title in enumerate(movies["title"]):
        if title.lower() == movie_name:
            movie_index = index
            break

    if movie_index is None:
        print("\nMovie not found in dataset.")
        return

    # Show selected movie info
    show_movie_info(movie_index)

    similarity_scores = list(enumerate(similarity_matrix[movie_index]))

    similarity_scores = sorted(similarity_scores,key=lambda x: x[1],reverse=True)

    i = 1
    start = 1

    while True:

        print("\n==============================")
        print("RECOMMENDED MOVIES")
        print("==============================\n")

        count = 0

        for movie in similarity_scores[start:]:
            
            movie_idx = movie[0]
            movie_title = movies.iloc[movie_idx]["title"]

            print(f"{i}. {movie_title}")

            i += 1
            count += 1

            if count == 5:
                break

        start += 5

        choice = input("\nDo you want more recommendations? (y/n): ")

        if choice.lower() != "y":
            break

# User input
movie_name = input("Enter Movie Name: ")
recommend(movie_name)