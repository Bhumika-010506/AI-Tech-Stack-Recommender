
# AI Tech Stack Recommender

# Import required libraries
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics.pairwise import cosine_similarity

print("Welcome to AI Tech Stack Recommender!")


# Step 1: Load the dataset
data = pd.read_csv("raw_skills.csv")

# Display the dataset
print("\nCareer Skills Dataset:")
print(data)

# Step 2: Convert career skills into text documents
career_skills = data["Skills"].astype(str)

# Step 3: Convert text into TF-IDF vectors
vectorizer = TfidfVectorizer()
career_vectors = vectorizer.fit_transform(career_skills)

print("\nTF-IDF conversion completed successfully!")
print("Shape of TF-IDF data:", career_vectors.shape)

# Step 4: Get user input
print("\n===== TECH STACK RECOMMENDER =====")
print("Enter at least 3 technical skills.")

user_skills = []

for i in range(3):
    skill = input(f"Enter skill {i + 1}: ").strip()
    user_skills.append(skill)

# Combine all entered skills into one profile
user_profile = " ".join(user_skills)

print("\nYour entered skills:", user_profile)

# Step 5: Convert user profile into a TF-IDF vector
user_vector = vectorizer.transform([user_profile])

print("\nUser skills converted into numerical format!")
print("User vector shape:", user_vector.shape)

# Step 6: Calculate cosine similarity
scores = cosine_similarity(user_vector, career_vectors).flatten()

print("\nSimilarity scores calculated successfully!")

# Display similarity scores for each career
for role, score in zip(data["Role"], scores):
    print(f"{role}: {score * 100:.2f}%")

# Step 7: Add similarity scores to the dataset
data["Similarity"] = scores

# Sort careers by similarity score (highest first)
data = data.sort_values(by="Similarity", ascending=False)

print("\n===== SORTED CAREER RECOMMENDATIONS =====")
print(data[["Role", "Similarity"]])

# Step 8: Display Top 3 career recommendations
top_3 = data.head(3)

print("\n===== TOP 3 CAREER RECOMMENDATIONS =====")

for index, row in top_3.iterrows():
    print("\nCareer:", row["Role"])
    print("Required Skills:", row["Skills"])
    print("Similarity Score:", f"{row['Similarity'] * 100:.2f}%")

user_vector = vectorizer.transform([user_profile])

# Step 9: Check whether entered skills exist in the dataset
if user_vector.nnz == 0:
    print("\nSorry! Your entered skills were not found in the dataset.")
    print("Please enter technical skills such as Python, SQL, or AWS.")
    exit()