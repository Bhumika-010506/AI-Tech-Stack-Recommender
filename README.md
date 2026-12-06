# AI Tech Stack Recommender 🚀

## Project Description

The AI Tech Stack Recommender is a Python-based recommendation system that suggests suitable career paths based on a user's technical skills.

It accepts three technical skills from the user and compares them with different career roles using TF-IDF (Term Frequency–Inverse Document Frequency) and Cosine Similarity.

Based on similarity scores, it ranks career roles and displays the Top 3 career recommendations.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity

## How to Run the Project

**Step 1: Install the required libraries**

```bash
pip install pandas scikit-learn
```

**Step 2: Run the project**

```bash
python recommender.py
```

**Step 3: Enter your technical skills**

Example:

```text
Enter skill 1: Python
Enter skill 2: SQL
Enter skill 3: Machine Learning
```

The system will display the Top 3 recommended career paths.

## Project Structure

```text
AI-Tech-Stack-Recommender/
├── raw_skills.csv
├── recommender.py
└── README.md
```

**Developed as part of Artificial Intelligence Project 3 – DecodeLabs.**
