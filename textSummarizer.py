# -*- coding: utf-8 -*-
"""
Text Summarizer using SpaCy
Author: Shubham Gowda
"""

import spacy
from spacy.lang.en.stop_words import STOP_WORDS
import string
from heapq import nlargest

# -----------------------------
# Sample Text
# -----------------------------
text = """
There are broadly two types of extractive summarization tasks depending on what the summarization program focuses on. 
The first is generic summarization, which focuses on obtaining a generic summary or abstract of the collection 
(whether documents, or sets of images, or videos, news stories etc.). 
The second is query relevant summarization, sometimes called query-based summarization, 
which summarizes objects specific to a query. Summarization systems are able to create both query relevant 
text summaries and generic machine-generated summaries depending on what the user needs.
An example of a summarization problem is document summarization, which attempts to automatically produce an abstract 
from a given document. Sometimes one might be interested in generating a summary from a single source document, 
while others can use multiple source documents (for example, a cluster of articles on the same topic). 
This problem is called multi-document summarization. A related application is summarizing news articles. 
Imagine a system, which automatically pulls together news articles on a given topic (from the web), 
and concisely represents the latest news as a summary.
Image collection summarization is another application example of automatic summarization. 
It consists in selecting a representative set of images from a larger set of images. 
A summary in this context is useful to show the most representative images of results 
in an image collection exploration system. Video summarization is a related domain, 
where the system automatically creates a trailer of a long video. 
This also has applications in consumer or personal videos, where one might want to skip the boring 
or repetitive actions. Similarly, in surveillance videos, one would want to extract important and 
suspicious activity, while ignoring all the boring and redundant frames captured.
"""

# -----------------------------
# Load NLP model
# -----------------------------
nlp = spacy.load('en_core_web_sm')
doc = nlp(text)

# -----------------------------
# Define punctuation and stopwords
# -----------------------------
punctuations = string.punctuation + '\n'
stopwords = list(STOP_WORDS)

# -----------------------------
# Tokenization & Word Frequency
# -----------------------------
def get_word_frequencies(doc):
    word_frequencies = {}
    for word in doc:
        if word.text.lower() not in stopwords and word.text not in punctuations:
            word_text = word.text.lower()
            word_frequencies[word_text] = word_frequencies.get(word_text, 0) + 1
    return word_frequencies

word_frequencies = get_word_frequencies(doc)

# Normalize frequencies
max_freq = max(word_frequencies.values())
for word in word_frequencies.keys():
    word_frequencies[word] = word_frequencies[word] / max_freq

# -----------------------------
# Sentence Scoring
# -----------------------------
sentence_scores = {}
for sent in doc.sents:
    for word in sent:
        if word.text.lower() in word_frequencies:
            sentence_scores[sent] = sentence_scores.get(sent, 0) + word_frequencies[word.text.lower()]

# -----------------------------
# Select Top Sentences
# -----------------------------
select_length = int(len(list(doc.sents)) * 0.3)
summary_sentences = nlargest(select_length, sentence_scores, key=sentence_scores.get)

final_summary = ' '.join([sent.text.strip() for sent in summary_sentences])

# -----------------------------
# Print Results
# -----------------------------
print("📝 Original Length:", len(text))
print("🔍 Summary Length:", len(final_summary))
print("\n📄 Original Text:\n")
print(text)
print("\n🔹 Summarized Text:\n")
print(final_summary)
