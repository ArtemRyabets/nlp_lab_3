import pandas as pd
import spacy
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd


pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

#ВХІДНІ ДАНІ (UA та EN варіанти)

text_en = (
    "Natural Language Processing enables computers to understand human language. "
    "Modern NLP models use vector embeddings to represent words in a continuous vector space, "
    "capturing semantic relationships."
)

text_ua = (
    "Обробка природної мови дозволяє комп'ютерам розуміти людську мову. "
    "Сучасні моделі NLP використовують векторні представлення для відображення слів у "
    "безперервному просторі, фіксуючи семантичні зв'язки."
)


phrase_en = "vector embeddings to represent words"
phrase_ua = "векторні представлення для відображення слів"


half_idx_en = len(text_en) // 2
text_en_half1, text_en_half2 = text_en[:half_idx_en], text_en[half_idx_en:]

half_idx_ua = len(text_ua) // 2
text_ua_half1, text_ua_half2 = text_ua[:half_idx_ua], text_ua[half_idx_ua:]



#POS TAGGING (Тегування частин мови)

def perform_pos_tagging(text, model_name):
    """Завантажує модель spaCy та повертає DataFrame з токенами та їх POS-тегами."""
    nlp = spacy.load(model_name)
    doc = nlp(text)

    data = []
    for token in doc:

        if not token.is_punct and not token.is_space:
            data.append(
                {
                    "Token": token.text,
                    "Lemma": token.lemma_,
                    "POS": token.pos_,
                    "Explain": spacy.explain(token.pos_),
                }
            )

    return pd.DataFrame(data)



# ДОСЛІДЖЕННЯ ВЕКТОРИЗАЦІЇ ТА ПОДІБНОСТІ

def run_vectorization_experiment(texts_dict, vectorizer_type="count"):
    """
    Проводить векторизацію списку текстів та обчислює матрицю косинусної подібності.
    vectorizer_type: 'count' або 'tfidf'
    """
    labels = list(texts_dict.keys())
    corpus = list(texts_dict.values())

    if vectorizer_type == "count":
        vectorizer = CountVectorizer()
    elif vectorizer_type == "tfidf":
        vectorizer = TfidfVectorizer()
    else:
        raise ValueError("Unknown vectorizer type")


    vector_matrix = vectorizer.fit_transform(corpus)


    similarity_matrix = cosine_similarity(vector_matrix)


    df_sim = pd.DataFrame(similarity_matrix, index=labels, columns=labels)
    return df_sim, vectorizer.get_feature_names_out()



# ГОЛОВНИЙ БЛОК ВИКОНАННЯ

if __name__ == "__main__":
    # --- ЕТАП 1: POS-тегування ---
    print("--- Результати POS-тегування (English) ---")
    df_pos_en = perform_pos_tagging(text_en, "en_core_web_sm")
    print(df_pos_en.head(10).to_string())  
    print(f"\nЗагальний розподіл частин мови (EN):\n{df_pos_en['POS'].value_counts()}\n")

    print("\n--- Результати POS-тегування (Українська) ---")
    df_pos_ua = perform_pos_tagging(text_ua, "uk_core_news_sm")
    print(df_pos_ua.head(10).to_string())
    print(f"\nЗагальний розподіл частин мови (UA):\n{df_pos_ua['POS'].value_counts()}\n")

    print("=" * 60)

    # --- ЕТАП 2: Дослідження векторизації ---

    experiments_en = {
        "Full Text": text_en,
        "Text itself": text_en,
        "First Half": text_en_half1,
        "Second Half": text_en_half2,
        "Phrase": phrase_en,
    }

    experiments_ua = {
        "Повний текст": text_ua,
        "Текст сам із собою": text_ua,
        "Перша половина": text_ua_half1,
        "Друга половина": text_ua_half2,
        "Фраза з тексту": phrase_ua,
    }

    # Англійська мова: Порівняння Count vs TF-IDF
    sim_count_en, features_count_en = run_vectorization_experiment(
        experiments_en, "count"
    )
    sim_tfidf_en, _ = run_vectorization_experiment(experiments_en, "tfidf")

    print("\n--- Косинусна подібність (EN) - CountVectorizer ---")
    print(sim_count_en.round(3))

    print("\n--- Косинусна подібність (EN) - TF-IDF Vectorizer ---")
    print(sim_tfidf_en.round(3))

    print("=" * 60)

    # Українська мова: Порівняння Count vs TF-IDF
    sim_count_ua, _ = run_vectorization_experiment(experiments_ua, "count")
    sim_tfidf_ua, _ = run_vectorization_experiment(experiments_ua, "tfidf")

    print("\n--- Косинусна подібність (UA) - CountVectorizer ---")
    print(sim_count_ua.round(3))

    print("\n--- Косинусна подібність (UA) - TF-IDF Vectorizer ---")
    print(sim_tfidf_ua.round(3))