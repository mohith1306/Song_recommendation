# Mood & Time-Based Song Recommender

A machine learning application that recommends Spotify songs based on user mood or a specific time period, with COVID-era awareness.

## Features

- **Mood-Based Recommendation** — Describe how you feel in natural language and get song suggestions powered by a DistilBERT emotion classifier and KNN matching.
- **Time-Based Recommendation** — Enter a year and month to discover songs released during that period, with COVID-period labeling.
- **Negation Detection** — Handles phrases like "not happy" by inverting the mood score.
- **Interactive Gradio UI** — A web interface with tabs for each recommendation mode.

## How It Works

### Mood-Based Pipeline
1. User input is tokenized and passed through the **DistilBERT emotion model** (`bhadresh-savani/distilbert-base-uncased-emotion`).
2. Emotion scores (sadness, joy, love, anger, fear, surprise) are combined into a single **mood score** (0–1).
3. Song audio features (`valence`, `energy`, `danceability`) are normalized with MinMaxScaler.
4. A **K-Nearest Neighbors** model finds the closest matching songs in feature space.

### Time-Based Pipeline
1. Songs are filtered by release year and month.
2. **TF-IDF** on track names selects the most representative song from that period.
3. The result is tagged as COVID or non-COVID period (March 2020 – June 2022).

## Tech Stack

| Component | Library |
|---|---|
| Emotion Classification | TensorFlow, Hugging Face Transformers |
| Recommendation Engine | scikit-learn (KNN, TF-IDF) |
| Data Processing | pandas, NumPy |
| Visualization | seaborn, matplotlib |
| Web Interface | Gradio |

## Dataset

The project uses `spotify_songs_updated.csv` containing Spotify track metadata and audio features:
- `track_name`, `track_artist`, `playlist_genre`
- `valence`, `energy`, `danceability`
- `track_album_release_date`

## Installation

```bash
pip install tensorflow transformers gradio scikit-learn pandas numpy seaborn matplotlib
```

## Usage

1. Place `spotify_songs_updated.csv` in the project root.
2. Run the notebook `ML_MODEL.ipynb` (execute all cells).
3. The Gradio interface will launch in your browser.
4. Choose a tab:
   - **Mood-Based** — Type a sentence describing your mood, optionally pick a genre, and click "Get Recommendations".
   - **Time-Based** — Enter a year and month, then click "Find Songs".

## Project Structure

```
Song_recommendation/
├── ML_MODEL.ipynb                  # Main notebook with model and UI
├── spotify_songs_updated.csv       # Raw dataset
├── spotify_songs_preprocessed.csv  # Preprocessed dataset
└── README.md
```

## License

This project is for educational purposes.
