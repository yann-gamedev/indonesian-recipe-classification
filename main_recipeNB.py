"""
Indonesian Food Recipe Recommender System
Machine Learning Engine (LinearSVC + TF-IDF)
"""

import sys
import re
import logging
from typing import List, Tuple, Set
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Configure basic logging for better CLI output
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
sys.stdout.reconfigure(encoding='utf-8')

# Constants
CSV_FILE_PATH = "cleaned_indonesian_food_recipes - indonesian_food_recipes.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2


class IndonesianRecipeRecommender:
    """
    Machine Learning pipeline for classifying and recommending
    Indonesian recipes based on input ingredients.
    """
    def __init__(self):
        self.df: pd.DataFrame = pd.DataFrame()
        self.pipeline: GridSearchCV = None

    def load_and_preprocess_data(self, filepath: str) -> None:
        """Loads dataset, removes NA and duplicate entries."""
        logging.info("Memuat dan membersihkan dataset...")
        try:
            self.df = pd.read_csv(filepath)
        except FileNotFoundError:
            logging.error(f"File {filepath} tidak ditemukan. Pastikan path sudah benar.")
            sys.exit(1)

        self.df = self.df.dropna(subset=['Ingredients', 'Category'])
        self.df = self.df.drop_duplicates(subset=['Ingredients', 'Category'])
        logging.info(f"Dataset berhasil dimuat. Total data bersih: {len(self.df)} baris.")

    def train_model(self) -> None:
        """Trains the LinearSVC model using GridSearchCV for hyperparameter tuning."""
        if self.df.empty:
            logging.error("Dataset kosong. Jalankan load_and_preprocess_data() terlebih dahulu.")
            return

        logging.info("Mempersiapkan data training dan testing (Stratified Split)...")
        X = self.df['Ingredients']
        y = self.df['Category']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )

        pipe = Pipeline([
            ('tfidf', TfidfVectorizer(sublinear_tf=True)),
            ('clf', LinearSVC(random_state=RANDOM_STATE, dual="auto")),
        ])

        grid = {
            'tfidf__ngram_range': [(1, 1), (1, 2), (1, 3)],
            'tfidf__min_df': [1, 2],
            'clf__C': [0.3, 1, 3],
        }

        logging.info("Memulai proses hyperparameter tuning (GridSearchCV)...")
        self.pipeline = GridSearchCV(
            pipe, 
            grid, 
            cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
            scoring='f1_macro', 
            n_jobs=-1
        )
        self.pipeline.fit(X_train, y_train)

        self._evaluate_model(X_test, y_test)

    def _evaluate_model(self, X_test: pd.Series, y_test: pd.Series) -> None:
        """Private method to evaluate and print model metrics."""
        logging.info("Mengevaluasi model pada data testing...")
        y_pred = self.pipeline.predict(X_test)
        
        print("\n" + "="*50)
        print("📊 HASIL EVALUASI MACHINE LEARNING")
        print("="*50)
        print(f"Best Parameters : {self.pipeline.best_params_}")
        print(f"Cross-Val F1    : {self.pipeline.best_score_*100:.2f}%")
        print(f"Test Accuracy   : {accuracy_score(y_test, y_pred)*100:.2f}%")
        print(f"Test Macro F1   : {f1_score(y_test, y_pred, average='macro')*100:.2f}%")
        print("\nClassification Report:\n")
        print(classification_report(y_test, y_pred))

    @staticmethod
    def _extract_keywords(text: str) -> Set[str]:
        """Extracts alphabetic words from a string into a set."""
        return set(re.findall(r'\w+', str(text).lower()))

    def recommend(self, input_ingredients: str, top_n: int = 3) -> None:
        """
        Recommends specific recipes based on input ingredients.
        Uses the trained ML model to predict the category first, 
        then filters and ranks recipes by ingredient similarity.
        """
        if self.pipeline is None:
            logging.error("Model belum ditraining. Jalankan train_model() terlebih dahulu.")
            return

        # 1. Predict Category
        predicted_category = self.pipeline.predict([input_ingredients])[0]
        
        # 2. Filter dataset by predicted category
        df_category = self.df[self.df['Category'] == predicted_category].copy()
        
        # 3. Calculate similarity score
        user_keywords = self._extract_keywords(input_ingredients)
        
        df_category['Match_Score'] = df_category['Ingredients'].apply(
            lambda res_ing: len(user_keywords.intersection(self._extract_keywords(res_ing)))
        )
        
        # 4. Sort and get Top N recommendations
        best_recommendations = df_category.sort_values(by='Match_Score', ascending=False).head(top_n)

        # 5. Display Results
        print("\n" + "=".center(60, "="))
        print("---  HASIL REKOMENDASI INDONESIAN RECIPE ---".center(60))
        print("=".center(60, "="))
        print(f"Bahan Input      : {input_ingredients}")
        print(f"Kategori Ditebak : {predicted_category.upper()} (Oleh Model ML)")
        print("-" * 60)
        print("Rekomendasi Judul Resep:")
        
        for _, row in best_recommendations.iterrows():
            print(f"{row['Title']} (Kecocokan: {row['Match_Score']}/{len(user_keywords)})")
        print("=".center(60, "="))


# ========================================================
# MAIN EXECUTION
# ========================================================
if __name__ == "__main__":
    # Initialize engine
    calcumeal = IndonesianRecipeRecommender()
    
    # Load data and train
    calcumeal.load_and_preprocess_data(CSV_FILE_PATH)
    calcumeal.train_model()
    
    # Test the recommendation system
    bahan_user = "ayam, bawang merah, bawang putih, kecap manis, jahe, cabai rawit"
    calcumeal.recommend(bahan_user)