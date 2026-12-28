# Topic Modelling on Drug Reviews Dataset

### Data Source: UCIMLREPO ID=461

### Description: 

Clinical Adverse-Event Topic Modeling & Semantic Retrieval (Python)
An end-to-end unsupervised NLP and statistical text-mining project analyzing patient-reported side effects from the UCI Drug Reviews (Druglib.com) dataset. The pipeline benchmarks sparse frequency representations (CountVectorizer, TF-IDF) against matrix-factorization topic models (LSI, NMF, LDA) and dense neural embeddings (Word2Vec with Smooth Inverse Frequency weighting and SVD principal-component denoising). Includes quantitative topic coherence evaluation (c_v) to extract interpretable clinical symptom clusters and cosine-similarity retrieval for semantic symptom matching.

### Citation: 

Kallumadi, S. & Grer, F. (2018). Drug Reviews (Druglib.com) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55G6J.


```
!pip install -q ucimlrepo
from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
```
```
drug_data = fetch_ucirepo(id = 461)
df = drug_data.data.features.copy()
print(f"Shape of df: {df.shape}")
print(f"Columns with missing values: \n{df.isna().any()}")
```
<img width="748" height="354" alt="image" src="https://github.com/user-attachments/assets/70038688-748e-4e9e-baba-0f2b97c24aa9" />


Replace missing values with an empty string
```
df[["condition", "benefitsReview", "sideEffectsReview", "commentsReview"]] = df[["condition", "benefitsReview", "sideEffectsReview", "commentsReview"]].fillna("")
```
```
print(f"Unique values of sideEffects:\n{df["sideEffects"].unique()}")
```
Output:

Unique values of sideEffects:

['Mild Side Effects' 'Severe Side Effects' 'No Side Effects'
 'Extremely Severe Side Effects' 'Moderate Side Effects']

---

We shall analyze the Side Effects Reviews. We consider the sideEffectsReview column as the corpus (list of "documents").

Install the necessary libraries:

```
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import PCA, TruncatedSVD, NMF, LatentDirichletAllocation
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
```
```
!pip install -q gensim
from gensim.models import Word2Vec # gensim is built for unsupervised topic modeling, word embeddings, and document similarity analysis.
```

## CountVectorizer (Bag-of-Words)

Preprocess (lowercases text + accent normalization) -> Tokenize (splits text into tokens: words or character n-grams) -> Build Vocabulary (maps unique tokens to column indices) -> Count Occurrences -> SciPy Sparse Matrix

```
count_vec = CountVectorizer(
    max_features = 2000, # Cap vocabulary size to the top N terms.
    stop_words = "english", # Drop common filler words
    ngram_range = (1, 2), # Extract single words ((1, 1) default) or phrases like bigrams/trigrams ((1, 2)).
    min_df = 2, max_df = 0.9 # Drop overly rare or overly ubiquitous terms by count or document fraction.
    )
```
Fit & Transform the corpus df["sideEffectsReview"]:

```
X_count = count_vec.fit_transform(df["sideEffectsReview"])
```

Access vocabulary_ and get_feature_names_out() from the vectorizer object.

vocabulary_ gives us the columns of the scipy matrix X_count.

count_vec.vocabulary_ is a Python dictionary: 
 - Keys: The string tokens (words or n-grams).
 - Values: Their corresponding integer column indices in the sparse matrix.
e.g.: {'cough': 342, 'stomach': 1666, ...}

```
print(count_vec.vocabulary_["cough"]) # 342
```

get_feature_names_out() is a helper method on the vectorizer that flips vocabulary_ into an ordered array of column headers sorted by column index.

count_vec.get_feature_names_out() is a NumPy array (ndarray). The position (index) in the array corresponds directly to the matrix's column index.
```
print(count_vec.get_feature_names_out()[342]) # cough
```
If we want to see the sparse matrix X_count, we need to convert it into an array.
```
print(X_count.toarray())
```

Output:

[[0 0 0 ... 0 0 0]
 [0 0 0 ... 0 0 0]
 [0 0 0 ... 0 0 0]
 ...
 [0 0 0 ... 0 0 0]
 [0 0 0 ... 0 0 0]
 [0 0 0 ... 0 0 0]]

---

The X_count matrix is just a matrix of numbers; we can put this matrix into a readable document-term matrix as a pandas DataFrame as follows:

```
document_term_matrix_count_vec = pd.DataFrame(X_count.toarray(), columns = count_vec.get_feature_names_out())
```

<img width="754" height="314" alt="image" src="https://github.com/user-attachments/assets/ffde7462-b0ff-42b6-8b9e-0ea0fce7831a" />

```
print(f"Shape of the document-term matrix using CountVectorizer: {document_term_matrix_count_vec.shape}")
```
Output: Shape of the document-term matrix using CountVectorizer: (4143, 2000)

---

 - Total documents in the corpus: 4143

 - Total words in the corpus (vocabulary size): 2000


Let us see the most and least occurring words in the corpus.

Count the words

```
word_counts = X_count.sum(axis = 0) 
```
```
word_counts = word_counts.A1
```
A1 flattens the resulting 1D sparse matrix sum into a regular NumPy array

Create a pandas DataFrame with two columns: terms & their counts, and sort it by the counts.

```
term_frequency_df = pd.DataFrame({
    "Term": count_vec.get_feature_names_out(),
    "Total Count": word_counts
}).sort_values(by = "Total Count", ascending=False).reset_index(drop=True)
```
<img width="158" height="316" alt="image" src="https://github.com/user-attachments/assets/12227743-179a-48f9-a1ca-579748739b8b" />


View the top 5 most frequent and bottom 5 least frequent terms

```
print(f"Top 5 Most Appeared Terms\n{term_frequency_df.head(5)}")
```
Output:

<img width="146" height="101" alt="image" src="https://github.com/user-attachments/assets/27e9a578-3136-4aa5-b435-eca615c8f92a" />


```
print(f"Top 5 Least Appeared Terms\n{term_frequency_df.tail(5)}")
```
Output: 

<img width="149" height="104" alt="image" src="https://github.com/user-attachments/assets/fd78219e-2b78-496c-9f31-d1ff0e29f14a" />


## Term Frequency- Inverse Document Frequency

Similar hyperparameters as CountVectorizer.

```
tfidf_vec = TfidfVectorizer(
    max_features = 2000,
    stop_words = "english",
    min_df = 3,
    max_df = 0.9
)
```
Fit & Transform df["sideEffectsReview"]
```
X_tfidf = tfidf_vec.fit_transform(df["sideEffectsReview"])
```
```
document_term_matrix_tfidf_vec = pd.DataFrame(X_tfidf.toarray(), columns = tfidf_vec.get_feature_names_out())
```
<img width="715" height="308" alt="image" src="https://github.com/user-attachments/assets/144407c6-1aa2-4ac3-93a8-8c911cd4ac23" />

```
print(f"Shape of the document-term matrix using Count Vectorizer: {document_term_matrix_tfidf_vec.shape}")
```
Output: Shape of the document-term matrix using CountVectorizer: (4143, 2000)

---

Just checking:

```
print(f"{count_vec.get_feature_names_out().sort() == tfidf_vec.get_feature_names_out().sort()}")
```
Output: True

---


So far, we have two frequency matrices: X_count & X_tfidf.









## NMF (Non-negative Matrix Factorization on TF-IDF)

In NMF, we use the TF-IDF matrix. We have a few reasons for it:

- In X_count, generic words like "effects" (1,294 times), "taking" (705), and "drug" (529) appear so often that getting them slightly wrong creates huge reconstruction errors. NMF would waste its topic slots just modeling those filler words. TF-IDF shrinks their scores so NMF focuses on meaningful, rarer terms like "aggravated" (6 times) or condition-specific symptoms.

 - A detailed, 300-word patient story has much larger raw counts in X_count than a 15-word review, giving long reviews unfair control over the topics. X_tfidf scales every review to the same overall length so all patient experiences contribute equally.

 - Because TF-IDF pushes generic/ common words toward zero, NMF can combine crisp, non-overlapping "building blocks" of keywords—keeping skin-related reviews separate from dosage or side-effect themes.

Initialization: number of topics (n_components) = 20
```
nmf = NMF(n_components = 20, random_state = 0, max_iter = 300)
```

Fit & Transform X_tfidf

```
X_nmf = nmf.fit_transform(X_tfidf)
```

After fit_transform(X_tfidf), scikit-learn splits the TF-IDF matrix X_tfidf of dimension (n_documents, n_words) into two smaller pieces: W and H.

X_tfidf ~ X_nmf@nmf.components_ = WH = (document-topic matrix)(topic-term matrix)

Here, W is the fitted matrix X_nmf.
```
print(f"Shape of X_nmf (W); {X_nmf.shape}")
```
Output: Shape of X_nmf (W); (4143, 20)

---

In X_tfidf ~ WH, we can get the matrix H using nmf.components_
```
nmf.components_
```
```
print(f"Shape of nmf.components_ (H); {nmf.components_.shape} = (nmf.n_components,count_vec.max_features)")
```
Output: Shape of nmf.components_ (H); (20, 2000) = (nmf.n_components,count_vec.max_features)

---

Let us compute the reconstruction error by looking at the Frobenius norm (essentially the square root of the sum of all squared differences between X and W ⋅ H).
```
error = nmf.reconstruction_err_
X_reconstructed = X_nmf@nmf.components_
total_norm = np.linalg.norm(X_tfidf.toarray(), ord = "fro")
relative_error = error/total_norm
explained_variance = 1 - (error**2 / total_norm**2)
```
```
print(f"Frobenius Error: {error:.4f}") # Frobenius Error: 56.6213
print(f"Relative Error: {relative_error:.2%}") # Relative Error: 91.46%
print(f"Variance Explained: {explained_variance:.2%}") # Variance Explained: 16.36%
```
### Examine the results of Non-Negative Matrix Factorization

Let us examine 6 topics, and for each topic, we'll look at the top 8 words.

```
n_topics = 6
n_top_words = 8
```
Print the results:

```
print("NMF Latent Side-Effect Clusters")
nmf.components_[: n_topics]

for topic_idx, topic in enumerate(nmf.components_[: n_topics]):
    top_indices = topic.argsort()[:-n_top_words -1:-1]
    top_words = [tfidf_vec.get_feature_names_out()[i] for i in top_indices] # NMF uses TF-IDF vocabulary
    print(f"Topic {topic_idx + 1}: {top_words}")

```
Output:

NMF Latent Side-Effect Clusters

Topic 1: ['effects', 'noticeable', 'didn', 'negative', 'included', 'possible', 'haven', 'didnt']

Topic 2: ['day', 'felt', 'time', 'sleep', 'like', 'took', 'night', 'effect']

Topic 3: ['skin', 'peeling', 'redness', 'dry', 'dryness', 'irritation', 'sensitive', 'sun']

Topic 4: ['weight', 'gain', 'slight', 'pounds', 'lbs', 'depression', 'gained', 'effect']

Topic 5: ['noticed', 'haven', 'effect', 've', 'real', 'time', 'really', 'increase']

Topic 6: ['dry', 'mouth', 'constipation', 'lips', 'eyes', 'taste', 'thirst', 'decreased']

---

## LDA (Latent Dirichlet Allocation on Raw Counts)

Because LDA is a probabilistic model, it assumes the documents are generated by sampling discrete word counts from multinomial distributions; we do not need TF-IDF to suppress filler words in LDA. If a word like "the" appears everywhere, LDA naturally assigns it a roughly equal probability across all topics, meaning it does not help distinguish one topic from another (and stopwords are usually removed beforehand anyway).

(LatentDirichletAllocation will technically accept a TF-IDF matrix without throwing an error because it treats fractional TF-IDF values as pseudo-counts/ mean word counts; however, TF-IDF normalizes document vectors to unit length, meaning a 10-word tweet gets the exact same likelihood over global topics as a 5000-word research paper.)

Initialize with the number of topics (n_components) = 20.
```
lda = LatentDirichletAllocation(n_components = 20, max_iter = 20, random_state = 0)
```
Fit & Transform. In LDA, we use the empirical frequency matrix X_count.

```
X_lda = lda.fit_transform(X_count)
```

The X_lda matrix W is the document-topic matrix: the entry w_ik is P(Topic k | Document i) = the probability of picking Topic k inside Document i.

```
print(f"Shape of the document-topic matrix X_lda: {X_lda.shape}")
```
Output: Shape of the document-topic matrix X_lda: (4143, 20)

---

We can get the topic-term matrix H using lda.components_
```
print(f"Shape of the topic-term matrix lda.components_: {lda.components_.shape}")
```
Output: Shape of the topic-term matrix lda.components_: (20, 2000)

Entry h_kv is P(Word v | Topic k) = the probability that Topic k generates Word v.

This X_lda (document-topic) matrix is a probability matrix: every row sums to 1.0; each row shows how much of a document belongs to each topic.

```
print(f"Sum of the entries of the first row: {X_lda[0].sum()}")
```
Output: Sum of the entries of the first row: 1.0

---

But the lda.components_ (topic-term) matrix is not a probability matrix until we normalize it. Dividing each row by its row sum turns it into a true probability distribution over words:

```
topic_word_probs = lda.components_ / lda.components_.sum(axis=1, keepdims=True)
```
In a basic Gaussian Mixture Model, each data point belongs to one cluster, so standard Expectation-Maximization (EM) computes exact posterior probabilities in closed form.

In LDA, however, every single word token in a document can come from a different topic, and all those hidden topic assignments (z) are tangled together with the document-topic mixtures (θ) and topic-word distributions (β).

Here we use variational Bayes Expectation-Maximization to find the matrices W and H.

Examine the results of LDA for 6 topics and the top 8 words for each topic.

```
n_topics = 6
n_top_words = 8
```
Print the results:

```
print("LDA Latent Side-Effect Clusters")
for topic_idx, topic in enumerate(lda.components_[: n_topics]):
    top_indices = topic.argsort()[:-n_top_words -1:-1]
    top_words = [count_vec.get_feature_names_out()[i] for i in top_indices] # LDA uses TF vocabulary
    print(f"Topic {topic_idx + 1}: {top_words}")

```
Output:

LDA Latent Side-Effect Clusters

Topic 1: ['stomach', 'upset', 'felt', 'dreams', 'food', 'upset stomach', 'little', 'vivid']

Topic 2: ['effects', 'breast', 'aware', 'did', 'negative', 'doctor', 'use', 'swelling']

Topic 3: ['weight', 'gain', 'weight gain', 'sex', 'did', 'drive', 'sex drive', 'experience']

Topic 4: ['effects', 'experienced', 'taking', 'medication', 'noticeable', 'didn', 'months', 'severe']

Topic 5: ['drowsiness', 'day', 'night', 'morning', 'sleep', 'feeling', 'hours', 'increased']

Topic 6: ['feel', 'used', 'got', 'couple', 'worse', 'time', 'weeks', 'months']

---

## Evaluation of Performances of LDA & NMF

### Topic Coherence Check for NMF & LDA


```
from gensim.corpora.dictionary import Dictionary
from gensim.models.coherencemodel import CoherenceModel
```

Create a vocabulary lookup table from the tokenized reviews. The Dictionary function takes all the list of tokenized documents and creates a look-up dictionary, that can be accessed using the corresponding keys.

```
id2word = Dictionary(tokenized_docs)
```

```
print(f"Length of id2word: {len(id2word)}")
print(f"Length of tokenized_docs: {len(tokenized_docs)}")
```
Output:

Length of id2word: 7743

Length of tokenized_docs: 4143

---

We can access the words using their indices:

```
print({i: id2word[i] for i in range(50, 55)})
```

Output: {50: 'to', 51: 'unfortunately', 52: 'using', 53: 'with', 54: 'and'}

---

For each topic, grab only the last 10 indices (the 10 highest-weighted words).

```
nmf_words = [[tfidf_vec.get_feature_names_out()[term] for term in topic.argsort()[:-11:-1]] for topic in nmf.components_]
```
nmf_words becomes a list of lists, like [['nausea', 'stomach', 'vomiting', ...], ['rash', 'skin', 'itching', ...]].

Same operation as before, except it pulls the top 10 words per topic from the LDA model using count_vec's vocabulary (since LDA was trained on raw word counts rather than TF-IDF).

```
lda_words = [[count_vec.get_feature_names_out()[term] for term in topic.argsort()[:-11:-1]] for topic in lda.components_]
```

In NMF and LDA, every single topic technically assigns a non-zero weight or probability to all 2000 words in the vocabulary.

CoherenceModel is a tool that checks whether the top words grouped into a topic actually appear together in the real documents.

```
print("NMF c_v:", CoherenceModel(topics=nmf_words, texts=tokenized_docs, dictionary=id2word, coherence='c_v').get_coherence())
print("LDA c_v:", CoherenceModel(topics=lda_words, texts=tokenized_docs, dictionary=id2word, coherence='c_v').get_coherence())
```

Output:

NMF c_v: 0.4217202935554509
LDA c_v: 0.46312050948908545

---

LDA model achieved a higher coherence score (0.4631) than NMF (0.4217), meaning the top 10 words grouped into each LDA topic co-occur more tightly and consistently in real patient reviews.

---





# Latent Semantic Indexing (Truncated SVD on TF-IDF)

LSI takes a weighted document-term matrix (typically TF-IDF, which we use in our study) and applies Truncated Singular Value Decomposition (SVD) to factorize it. Keeping only the top k singular values filters out noise and maps synonyms onto shared latent dimensions.

It has many applications, among which we list a few in the following:

 - Retrieves conceptually relevant documents even when query terms do not match exact keywords.
 - Compresses sparse TF-IDF matrices into dense, uncorrelated features for downstream classifiers (e.g., SVM, Logistic Regression, XGBoost).
 - Groups topically similar texts (like we do using K-Means).
 - Measures conceptual overlap between documents, reviews, or items.

Unlike NMF (strictly non-negative additive parts) and LDA (probabilistic topic mixtures), LSI produces orthogonal projections with both positive and negative weights. Consequently, while NMF and LDA yield more human-readable topics, LSI comes to the rescue where they struggle. For instance, because LSI allows negative values, each semantic dimension can capture opposing concepts along a single axis (e.g., positive vs. negative patient sentiment or opposing drug reactions), whereas NMF and LDA can only represent presence, not contrast.

Here, we use the TF-IDF matrix X_tfidf to get rid of the huge variance caused by very common words like "the", "an", "a", "of", "one", etc., which appear in every document in the corpus. Inverse document frequency (IDF) rewards words that appear in fewer documents, giving a sharper signal to domain vocabulary.

Although TF-IDF is not mandatory: if the corpus is tiny, or already heavily filtered, or we specifically want SVD to reflect literal occurrence volume, in such cases, we should use the raw count matrix X_count.

Initialization: set the number of topics (n_components) = 20

```
lsi = TruncatedSVD(n_components = 20, random_state = 0)
```
Fit & Transform

```
X_lsi = lsi.fit_transform(X_tfidf)
```

X_lsi has shape (4143, 20)











Next, we shall extract topics using Smoothed Inverse Frequency, and for that we need to embed the words based on their generic meanings and similarities.

## Word2Vec: Word Embeddings based on Similarities

Install gensim

```
!pip install -q gensim
from gensim.models import Word2Vec # gensim is built for unsupervised topic modeling, word embeddings, and document similarity analysis.
```

The Word2Vec class in gensim turns words into vectors so a computer can measure how similar their meanings are. Unlike CountVectorizer or TfidfVectorizer, which only count word frequency, Word2Vec learns word context by looking at neighbors in a sentence. Words used in similar contexts end up with similar number vectors.

Word2Vec does not take the raw documents as input (sentences); rather, it takes the tokenized form of the documents. So we first tokenize the documents and then use the results in the Word2Vec class.

We can tokenize the sentences in two different ways:
 - using gensim.utils's simple_preprocess, which, along with lowercasing and lemmatizing, removes the numerics (e.g. 500mg becomes just mg), and the words of single letters (e.g. i-Phone becomes just Phone).
 - using the re library, which does not remove anything in the process of tokenization.

The re library meets our purpose.

```
import re
```

Define the tokenize function, which takes a document and outputs a list of tokens.

```
def tokenize(text):
    return re.findall(r"\b[a-z]{2,}\b", text.lower())
tokenized_docs = [tokenize(doc) for doc in df["sideEffectsReview"]]
```

Check the first tokenized document:

```
print(f"The first tokenized document is:\n{tokenized_docs[0]}")
```
Output: 

The first tokenized document is:

['cough', 'hypotension', 'proteinuria', 'impotence', 'renal', 'failure', 'angina', 'pectoris', 'tachycardia', 'eosinophilic', 'pneumonitis', 'tastes', 'disturbances', 'anusease', 'anorecia', 'weakness', 'fatigue', 'insominca', 'weakness']

---

Initialize the Word2Vec.

```
w2v = Word2Vec(
    sentences = tokenized_docs,
    vector_size = 100, # the length of the number list created for each word (default is 100). Larger sizes capture finer details but need more data.
    window = 3, # how many words to the left and right of the target word the model looks at for context (default is 5)
    min_count = 3, # ignores any word that appears fewer times than this number across your dataset (default is 5), this filters out typos and ultra-rare words.
    sg = 1, # training algorithm- set sg=0 for CBOW (default, Takes all the surrounding words inside the window at once and tries to guess the one missing word in the middle.) or sg=1 for Skip-gram (takes one single center word and tries to predict each surrounding neighbor word inside the window one pair at a time)
    epochs = 5, # how many times the model reads through your entire dataset to refine the vectors (default is 5).
    seed = 0
)
```
Check the vector form of some random word from the reviews, say, "cough":

```
cough_vector = w2v.wv["cough"]
print(f"cough as vector: {cough_vector}")
```
Output:

<img width="444" height="227" alt="image" src="https://github.com/user-attachments/assets/f9068427-e01f-4a25-87c5-5bba9e6b8eb5" />

---

Note that the vector is 100-dimensional.

Check the 2 most similar words to cough:

```
similar = w2v.wv.most_similar("cough", topn = 2)
print(f"Top 2 similar words of cough: {similar}")
```

Output: Top 2 similar words of cough: [('cracked', 0.9852049350738525), ('heaving', 0.9844741821289062)]

---

Check the similarity score of two terms, say "headache" and "fatigue":

```
similarity_score = w2v.wv.similarity("headache", "fatigue")
print(f"Similarity score of headache and fatigue is: {similarity_score}")
```
Output: Similarity score of headache and fatigue is: 0.8152562379837036

Pretty similar!

---

Okay, now let us tokenize the documents in the corpus.

### Compute the global unigram probabilities


```
all_tokens = [token for doc in tokenized_docs for token in doc]
total_tokens = len(all_tokens)
print(f"Total tokens in the corpus: {total_tokens}")
```
Output: Total tokens in the corpus: 123079

---

Count the tokens: how many times each token appears in the corpus (using the Counter function from the collections library).

```
from collections import Counter
```

```
token_counts = Counter(all_tokens)
```

Compute the probabilities
```
token_probs = {w: count/total_tokens for w, count in token_counts.items()}
```

Check the probability of the term "cough":

```
print(f"Probability of the term cough in the unigram model: {token_probs["cough"]}")
```
Output: Probability of the term cough in the unigram model: 0.0003249945157175473

---

In comparison, the term "hypotension" appears only 3 times in the corpus, so its probability will be very low:

```
print(f"Probability of the term hypotension in the unigram model: {token_probs["hypotension"]}")
```

Output: Probability of the term hypotension in the unigram model: 2.4374588678816045e-05

---

Now, having the words embedded based on their similarities, we proceed to Smoothed Inverse Frequency.

## Smoothed Inverse Frequency

It turns individual word embeddings (like Word2Vec or GloVe) into a single vector representing an entire sentence.

Rather than simply taking the plain average of all word vectors in a sentence—which allows common filler words ("the", "is", "and") to dominate the meaning—SIF down-weights frequent words and removes shared background noise across sentences.

Each word w in a sentence is multiplied by a smooth inverse frequency weight before averaging: weight of the word w = a/(a+p(w))

p(w) = empirical frequency of the word occurring in the corpus.

a = smoothing hyperparameter

Because p(w) is in the denominator, rare, informative words receive weights close to 1, while very common words receive much smaller weights

So far, we have the vectorized words and the representation of each sentence as a linear combination (weighted average) of the words, hence, the sentences are embedded into the word space.

After computing the weighted average vector for every sentence in the dataset, we stack them into a matrix.

Find the direction of largest variance (first principal component); this captures directions shared across almost all sentences, such as general syntax, stop-word residue, or corpus-wide filler; so subtracting each sentence's projection onto this first component leaves behind the unique semantic meaning of that specific sentence.

a=1e-3

We have the tokenized documents.

Initialize the document vectors as the zero vectors of length 100, which was the vector size used for embedding the tokens in Word2Vec

```
doc_vectors = np.zeros((len(tokenized_docs), w2v.vector_size))
```

We obtain a matrix of dimension (number of documents, number of tokens).

Now we calculate the entries of doc_vectors:

for each tokenized document,

Weighted average using a / (a + p(w))

```
for i, doc in enumerate(tokenized_docs):
    valid_words = [word for word in doc if word in w2v.wv] # check if the word does not get excluded from the word list (using min_count), because of its rarity. (if some word appears < min_count in the corpus, the Word2Vec does not count it.)
    if not valid_words:
        continue
    weights = np.array([a / (a + token_probs[w]) for w in valid_words])
    vectors = np.array([w2v.wv[w] for w in valid_words])
    doc_vectors[i] = np.average(vectors, axis=0, weights=weights)
```

Singular Value Decomposition of the vectorized documents matrix doc_vectors

```
svd = TruncatedSVD(n_components=1, random_state=0)
svd.fit(doc_vectors)
```

Top singular vector
```
u1 = svd.components_[0].reshape(-1, 1)
print(f"Shape of u1: {u1.shape}")
```
Output: Shape of u1: (100, 1)

Project the doc_vectors onto u1 and subtract the projection from doc_vectors:

```
projections = doc_vectors @ u1 @ u1.T
X_sif = doc_vectors - projections
```
---

## Evaluations of Performances of LSI & SIF

Let us see the cumulative explained variance by LSI

```
total_var = lsi.explained_variance_ratio_.sum()
print(f"50 LSI components explain {total_var:.2%} of the total TF-IDF variance.\n")
```

Output: 

50 LSI components explain 25.61% of the total TF-IDF variance.

---

Import cosine_similarity metric in order to measure similarities between vectorized documents.

```
from sklearn.metrics.pairwise import cosine_similarity
```

Semantic Retrieval on a Seen Data: TF-IDF vs. Word2Vec + SIF

Pick a patient review with a clear symptom description (e.g., index 10)

```
query_idx = 10
```

Semantic Patient Retrieval (Cosine Similarity)

```
print(f"Query Patient (Index {query_idx} | Drug: {df.loc[query_idx, 'urlDrugName']}):")
print(f"\n{df.loc[query_idx, "sideEffectsReview"][:200]}") # Truncate after 200 words.
```
Output: 

Query Patient (Index 10 | Drug: flagyl):

I did get a mild yeast infection during treatment.

---

Analyze top 3 topics.

```
top_k = 3
```

Similarity scores of the query index (X_tfidf[query_idx:query_idx+1]) with all other documents (X_tfidf) in the corpus; exclude the query itself (index 0 after sorting descending)

```
similarity_tfidf = cosine_similarity(X_tfidf[query_idx:query_idx+1], X_tfidf)[0]
```
Sort the similarity scores

```
top_indices = similarity_tfidf.argsort()[::-1][1:top_k+1]
```
Print the results

```
print(f"Top Matches using TF-IDF")
for rank, idx in enumerate(top_indices, 1):
        snippet = df.loc[idx, "sideEffectsReview"].replace('\n', ' ')[:140]
        print(f"{rank}. [Similarity: {similarity_tfidf[idx]:.3f} | {df.loc[idx, 'urlDrugName']}] {snippet}\n")

```
Output:

Top Matches using TF-IDF

1. [Similarity: 0.634 | biaxin] Dry mouth, yeast infection

2. [Similarity: 0.607 | panixine-disperdose] Vaginal yeast infection.

3. [Similarity: 0.605 | fortaz] vaginal yeast infection which required treatment

---

We do the same to evaluate SIF for the same query.

```
similarity_sif = cosine_similarity(X_sif[query_idx:query_idx+1], X_sif)[0]
```

Exclude the query itself (index 0 after sorting descending)

```
top_indices = similarity_sif.argsort()[::-1][1:top_k+1]
print(f"--- Top Matches using Word2Vec + SIF (Semantic Meaning) ---")
for rank, idx in enumerate(top_indices, 1):
        snippet = df.loc[idx, "sideEffectsReview"].replace('\n', ' ')[:140]
        print(f"{rank}. [Similarity: {similarity_sif[idx]:.3f} | {df.loc[idx, 'urlDrugName']}] {snippet}\n")

```

Output: 

Top Matches using Word2Vec + SIF (Semantic Meaning)

1. [Similarity: 0.903 | percocet] Severe Itching, Insomnia, Nausea, Vomiting. The Nausea and Vomiting would often last through the next day.

2. [Similarity: 0.864 | actonel] leg cramps during the night.

3. [Similarity: 0.849 | zmax] Severe diarrhea the first day and moderate the second. Felt nausea and had a hard time keeping food down. Stomach pains and a headache.

---
Let us compare these two results in a table.

```
comparison_idx10 = pdDataFrame({
    "What We Are Comparing": [
        "Query Patient Symptom",
        "Top 3 Matching Drugs Found",
        "How Accurate Were the Matches?",
        "Why It Behaved This Way",
        "Role of LSI (25.61% Variance)",
        "Overall Lesson From This Test"
    ],
    "TF-IDF (Exact Word Matching)": [
        "Flagyl: 'I did get a mild yeast infection during treatment.'",
        "Biaxin (0.634), Panixine-Disperdose (0.607), Fortaz (0.605)",
        "100% accurate — all 3 top matches are other antibiotics where patients also got a yeast infection.",
        "Treated the rare words 'yeast' and 'infection' as very important, ignoring common filler words like 'during'.",
        "Compressing TF-IDF into 50 LSI steps keeps 25.61% of the overall word-pattern information while dropping rare noise.",
        "Works best when the patient uses specific, exact medical terms (like 'yeast infection')."
    ],
    "Word2Vec + SIF (Meaning-Based)": [
        "Flagyl: 'I did get a mild yeast infection during treatment.'",
        "Percocet (0.903), Actonel (0.864), Zmax (0.849)",
        "Missed the main symptom — pulled in general side effects like nausea, vomiting, and leg cramps instead.",
        "Because 'yeast' appears only a few times in this small dataset, Word2Vec had too few examples to learn its meaning well.",
        "Unlike LSI (which keeps top patterns), SIF removes the #1 shared pattern—which works great for common symptoms, but struggles on rare terms.",
        "Needs a large amount of training examples for rare medical words; otherwise general context words take over."
    ]
})

```

Display the table

<img width="758" height="266" alt="image" src="https://github.com/user-attachments/assets/3eb818cc-8e4b-4707-bc76-67b0597e0852" />

---

### Checking performances of LSI & SIF with an unseen query "document".

Query document:

```
query_doc = "severe insomnia and racing heart"
```

First we shall evaluate this query document for LSI, then for SIF.

Evaluation for LSI:

Convert the unseen query into TF-IDF space using the fitted TF-IDF vectorizer
```
q_tfidf = tfidf_vec.transform([query_doc])
```

Project the TF-IDF vector into our 50-dimensional LSI space
```
q_lsi = lsi.transform(q_tfidf)
```

Compare against our existing X_lsi matrix
```
top_3_lsi = cosine_similarity(q_lsi, X_lsi)[0].argsort()[::-1][:3]
```
Print the results

```
print("Top 3 Matches using LSI")
for idx in top_3_lsi:
    print(f"[{df.loc[idx, 'urlDrugName']}] {df.loc[idx, 'sideEffectsReview'][:120]}...")

```

Output:

Top 3 Matches using LSI

[actonel] severe indigestion/heart burn & increasing hoarseness...

[cipro] severe heart palpitations severe panic attack involving racing morbid thoughts with fear of dying that stuff is po...

[levaquin] SEVERE shooting, burning pains in all four extremities.  Prolonged heart rhythms, hallucinations, nightmares, insomnia. ...

---

Evaluation for SIF:


Embed the new query using our existing w2v, token_probs, and u1

```
query_words = [w for w in tokenize(query_doc) if w in w2v.wv]
```
Compute SIF weights a / (a + p(w)) for every word in vocabulary

```
q_weights = np.array([a / (a + token_probs[w]) for w in query_words])
```
Take weighted averages

```
q_vec = np.average([w2v.wv[w] for w in query_words], axis=0, weights=q_weights).reshape(1, -1)
```

Subtract u1 (the first principal component from the SVD of our training set)

```
q_vec = q_vec - (q_vec @ u1 @ u1.T)
```
Compare against the existing X_sif

```
top_3_sif = cosine_similarity(q_vec, X_sif)[0].argsort()[::-1][:3]
```

Print the results.

```
print("Top 3 Matches using SIF")
for idx in top_3_sif:
    print(f"[{df.loc[idx, 'urlDrugName']}] {df.loc[idx, 'sideEffectsReview'][:120]}...")
```

Output:

Top 3 Matches using SIF

[percocet] Constipation, sweating and rapid heart rate....

[meridia] Insomnia, headaches, nausea, increased heart rate...

[flagyl] irritated heartbeat, palpatations, breathlessness, dizziness, anxiety, flue like symptoms, extreme fatigue, tingling, pa...

---

Now let us compare these two results using a pandas dataframe:

```
comparison = pd.DataFrame({
    "What We Are Comparing": [
        "Main Idea Behind the Method",
        "Top 3 Drugs Found for 'severe insomnia and racing heart'",
        "How It Handled 'racing heart'",
        "How It Handled 'severe'",
        "Where It Got Tricked",
        "Overall Takeaway"
    ],
    "Word2Vec + SIF (word-meaning is prioratized)": [
        "Looks at words used in similar contexts, while ignoring common filler words.",
        "Percocet, Meridia, Yasmin",
        "Found true medical matches ('rapid heart rate' and 'increased heart rate') even without the exact word 'racing'.",
        "Did not let the generic word 'severe' distract from the actual health symptoms.",
        "Yasmin matched mostly on anxiety and sleep trouble rather than heart rate.",
        "Better at understanding what the patient actually meant, even when they used different words."
    ],
    "LSI (word-pattern is prioratized)": [
        "Looks for exact matching words and words that commonly appear in the same reviews.",
        "Actonel, Cipro, Levaquin",
        "Relied on exact word matches—it matched 'heart' inside 'heart burn' and 'racing' inside 'racing thoughts'.",
        "Let the word 'severe' pull in unrelated extreme pain reviews (like Levaquin).",
        "Mistakenly matched 'heart burn' (stomach acid) with 'racing heart' because both share the word 'heart'.",
        "Good at finding exact word repeats, but easily fooled when the same word has a different meaning."
    ]
})
```
Show the comparison table

```
display(comparison)
```
<img width="756" height="254" alt="image" src="https://github.com/user-attachments/assets/c9a7d923-d03d-48fb-83c2-3eb60b528e62" />

