# Movie Recommendation System

A simple Content-Based Movie Recommendation System built using Python, Pandas, and Scikit-Learn.

## Features

* Recommend similar movies based on:

  * Genres
  * Keywords
  * Overview
  * Tagline
* Uses TF-IDF Vectorization
* Uses Cosine Similarity for recommendations
* Displays detailed information about the selected movie
* Shows recommendations in batches of 5 movies

## Dataset

Dataset used:

* `tmdb_5000_movies.csv`

The dataset contains movie information such as title, genres, keywords, overview, and tagline.

## Technologies Used

* Python
* Pandas
* Scikit-Learn

## Installation

Move to the project directory:

```bash
cd Movie-Recommendation-System
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
python new.py
```

## Example

```text
Enter Movie Name: Avatar
```

Output:

```text
MOVIE INFORMATION
Title: Avatar
...

RECOMMENDED MOVIES
1. Aliens
2. John Carter
3. Guardians of the Galaxy
...
```

## Project Structure

```text
Movie-Recommendation-System/
│
├── new.py
├── tmdb_5000_movies.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## How It Works

1. Loads the movie dataset.
2. Extracts genres and keywords.
3. Creates a combined content field.
4. Converts text into numerical vectors using TF-IDF.
5. Calculates similarity using Cosine Similarity.
6. Recommends the most similar movies.

## Author

Sakshi Patil
