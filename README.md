# Barbell Exercise Tracking and Analysis Using Machine Learning

A Machine Learning project for Processing, Analyzing, and Modeling wearable sensor data to classify barbell exercises, count repetitions, and evaluate exercise form.

### Data and Experimental Setup

-   **Participants**: Data was collected from 5 participants (4 male, 1 female) with varying levels of strength training experience.
-   **Exercises**: The dataset includes five fundamental barbell exercises from the Starting Strength program: Bench Press, Deadlift, Overhead Press, Row, and Squat.
-   **Weight**: Weights were determined using the Epley formula to be relative to each participant's one-rep max (1RM) for 5 and 10 repetitions.

### Features

-   **Exercise Recognition**: The model, a **Random Forest**, achieved an accuracy of **98.51%** in classifying unseen exercises. It correctly identified bench press, deadlift, overhead press, row, and squat movements based on sensor data.
-   **Repetition Counting**: A peak counting algorithm, combined with a low-pass filter, was used to count repetitions with a **miscount rate of only 5%**.
-   **Form Detection**: A separate Random Forest model was trained to classify bench press form, achieving an accuracy of **98.53%** in distinguishing between correct form and common errors like lowering the bar too high or not touching the chest.
-   **Data Processing**: Raw sensor data was pre-processed using techniques like Low-pass Filtering and Principal Component Analysis (PCA) to remove noise and identify key features.
-   **Feature Engineering**: New features were created from the data, including scalar magnitudes of acceleration and gyroscope, as well as time-domain (e.g., standard deviation and mean) and frequency-domain features (e.g., Fourier transformation).

### Technologies and Methods

-   **Programming Language**: Python.
-   **Data Collection**: MbientLab's wristband sensor research kit was used to collect accelerometer and gyroscope data.
-   **Machine Learning Algorithms**: Neural Networks, Random Forest, Support Vector Machine, K-nearest Neighbors, Decision Tree, and Naive Bayes.
-   **Data Processing and Analysis**:
    -   **Low-pass Filtering**: Applied to remove high-frequency noise.
    -   **Principal Component Analysis (PCA)**: Used to identify the features with the most variance.
    -   **K-means Clustering**: Explored to see if cluster membership could help predict exercise labels.

![Clustering Results](reports/figures/Clusters.png)

### Project Structure

```
├── data
│   ├── interim/
│   │       ├── 01_data_processed.pkl
│   │       └── 02_outliers_removed_chauvenets.pkl
│   │       └── 03_data_features.pkl
│   └── raw/
│           ├── MetaMotion/
│           └── The original, immutable data dump.
│
├── reports/
│   └── figures/
│
├── src/
│   ├── data/
│   │   ├── make_dataset.py       <- Scripts to generate data
│   │
│   ├── features/
│   │   ├── build_features.py         <- Main script to turn raw data into features for modeling
│   │   ├── count_repetitions.py      <- Counts repetitions from sensor data
│   │   ├── DataTransformation.py     <- Handles low-pass filtering and PCA
│   │   ├── FrequencyAbstraction.py   <- Applies Fourier transformations
│   │   ├── remove_outliers.py        <- Cleans up outliers from the data
│   │   └── TemporalAbstraction.py    <- Extracts temporal features (e.g., mean, std)
│   │
│   ├── models/
│   │   ├── train_model.py        <- Main script to train and evaluate models
│   │   └── LearningAlgorithms.py <- Contains the classification algorithms (Random Forest, etc.)
│   │
│   └── visualization/
│       ├── visualize.py          <- Scripts to create exploratory and results-oriented visualizations
│       └── plot_settings.py      <- Custom settings for consistent plot styling
│
├── .gitignore
├── environment.yml               <- The Conda environment file
└── README.md       
```

### Conclusion

This project successfully demonstrates the feasibility of creating context-aware applications for strength training by showing that it is possible to automatically track exercises, count repetitions, and detect improper form with high accuracy using wristband sensor data.