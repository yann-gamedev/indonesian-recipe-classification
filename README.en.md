# CalcuMeal — Indonesian Recipe Recommender

[Bahasa Indonesia](README.md) · **English**

An ingredient-based recipe recommender. CalcuMeal classifies ingredients using **TF-IDF + LinearSVC**, then ranks recipes in the predicted category by the number of matching ingredient words.

> The filename `main_recipeNB.py` is retained; the model uses LinearSVC, not Naive Bayes.

## Features

- Removes rows with missing ingredients/categories and duplicate ingredient–category pairs.
- Uses a stratified 80:20 training/test split.
- Tunes 18 parameter combinations through `GridSearchCV`, with stratified 5-fold cross-validation and macro F1 scoring.
- Reports best parameters, cross-validation F1, test accuracy, test macro F1, and a classification report.
- Shows up to three recipe titles by default, based on the predicted category and ingredient word matches.

## Quick start

Requirements: Python 3.10+ and `pip`. Run commands from the project directory so the CSV file can be found.

```bash
git clone https://github.com/yann-gamedev/indonesian-recipe-classification.git
cd indonesian-recipe-classification
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install dependencies and run:

```bash
python -m pip install -r requirements.txt
python main_recipeNB.py
```

The program loads data, trains the model, evaluates it, and displays recommendations for the sample ingredients at the end of the script. Training runs on every launch; the model is not saved to disk. Parameter search performs 90 cross-validation fits followed by one refit and uses all available CPU cores (`n_jobs=-1`). Runtime depends on your hardware.

## Change input ingredients

Edit `bahan_user` in the `if __name__ == "__main__":` block in `main_recipeNB.py`:

```python
bahan_user = "ayam, bawang merah, bawang putih, kecap manis, jahe, cabai rawit"
calcumeal.recommend(bahan_user, top_n=3)
```

There is no interactive input or CLI argument support yet. Use Indonesian ingredient names to match the dataset. Program output is in Indonesian.

## Dataset

Both CSV files contain **14,945 rows** before runtime cleaning, covering eight categories:

| Category | Rows |
| --- | ---: |
| ayam (chicken) | 1,803 |
| ikan (fish) | 1,863 |
| kambing (goat) | 1,874 |
| sapi (beef) | 1,920 |
| tahu (tofu) | 1,633 |
| telur (egg) | 1,902 |
| tempe (tempeh) | 1,956 |
| udang (shrimp) | 1,994 |

- `cleaned_indonesian_food_recipes - indonesian_food_recipes.csv`: used by the program; contains `Category`, `Title`, and `Ingredients`.
- `indonesian_food_recipes.csv`: fuller data, including cooking steps, source URLs, and cleaned columns; not read by the main script.

The full dataset's `URL` column points to Cookpad recipes. Collection provenance and dataset licensing are not documented in this repository. Check source permissions before using or redistributing the data; the code license does not automatically grant rights to third-party recipe content.

## How it works and limitations

1. Remove rows missing `Ingredients`/`Category` and duplicate pairs of those columns.
2. Build TF-IDF features from ingredient text and train LinearSVC to predict a category.
3. Select recipes from the predicted category.
4. Count the intersection of unique words in the input and each recipe's ingredients, then sort in descending order.

The match score is a **matching word count**, not a probability or semantic similarity score. Quantities, synonyms, and phrase relationships receive no special handling. Recipes with zero matches may still appear. Recommendation candidates come from the entire cleaned dataset; the training/test split is used only for classification evaluation. Evaluation results are printed at runtime; the repository makes no fixed accuracy claim.

## Project structure

```text
.
├── README.md
├── README.en.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── .gitattributes
├── main_recipeNB.py
├── cleaned_indonesian_food_recipes - indonesian_food_recipes.csv
└── indonesian_food_recipes.csv
```

## License

Project code is available under the [MIT License](LICENSE). Rights to datasets and third-party recipe content remain subject to their respective source terms.
