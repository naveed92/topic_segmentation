import streamlit as st
import numpy as np
from itertools import chain
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MultiLabelBinarizer
from src.utils import window, get_depths, get_local_maxima, compute_threshold, get_threshold_segments

import spacy

WINDOW_SIZE = 3


@st.cache_resource
def load_spacy_model():
    return spacy.load('en_core_web_sm')


@st.cache_resource
def load_bert_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def print_list(lst):
    for e in lst:
        st.markdown("- " + e)


def segment_lda(sents, tokenized_sents):
    """Run LDA-based topic segmentation."""
    from gensim import corpora, models

    np.random.seed(123)

    N_TOPICS = 5
    N_PASSES = 5

    dictionary = corpora.Dictionary(tokenized_sents)
    bow = [dictionary.doc2bow(sent) for sent in tokenized_sents]
    topic_model = models.LdaModel(corpus=bow, id2word=dictionary, num_topics=N_TOPICS, passes=N_PASSES)

    THRESHOLD = 0.05
    doc_topics = list(topic_model.get_document_topics(bow, minimum_probability=THRESHOLD))

    k = 3
    top_k_topics = [[t[0] for t in sorted(sent_topics, key=lambda x: x[1], reverse=True)][:k]
                    for sent_topics in doc_topics]

    window_topics = list(window(top_k_topics, n=WINDOW_SIZE))
    window_topics = [list(set(chain.from_iterable(w))) for w in window_topics]

    binarizer = MultiLabelBinarizer(classes=range(N_TOPICS))
    encoded = binarizer.fit_transform(window_topics)

    sims = [cosine_similarity([pair[0]], [pair[1]])[0][0] for pair in zip(encoded, encoded[1:])]
    return sims


def segment_bert(sents):
    """Run BERT-based sentence embedding segmentation."""
    bert_model = load_bert_model()

    window_sents = list(window(sents, WINDOW_SIZE))
    window_texts = [' '.join([sent.text for sent in w]) for w in window_sents]

    encoded = bert_model.encode(window_texts)

    sims = [cosine_similarity([pair[0]], [pair[1]])[0][0] for pair in zip(encoded, encoded[1:])]
    return sims


def compute_segments(sims, num_sents):
    """Given similarity scores, compute segment boundary indices."""
    depths = get_depths(sims)
    filtered = get_local_maxima(depths, order=1)
    threshold = compute_threshold(filtered)
    segment_indices = get_threshold_segments(filtered, threshold)

    segment_indices = segment_indices + WINDOW_SIZE
    segment_indices = [0] + segment_indices.tolist() + [num_sents]
    return list(zip(segment_indices[:-1], segment_indices[1:]))


# --- UI ---

nlp = load_spacy_model()

st.subheader("Topic Segmentation Demo")

select_names = ["LDA Topic", "BERT"]
model = st.radio(label='Select model', options=select_names, index=0)

uploaded_file = st.file_uploader("choose a text file", type=["txt"])

if uploaded_file is not None:
    st.session_state["text"] = uploaded_file.getvalue().decode('utf-8')

st.write("OR")

input_text = st.text_area(
    label="Enter text separated by newlines",
    value="",
    key="text",
    height=150
)

button = st.button('Get Segments')

if button and input_text != "":
    texts = input_text.split('\n')
    sents = []
    for text in texts:
        doc = nlp(text)
        for sent in doc.sents:
            sents.append(sent)

    if len(sents) < WINDOW_SIZE + 1:
        st.warning(f"Input too short. Need at least {WINDOW_SIZE + 1} sentences for segmentation.")
    else:
        with st.spinner("Generating segments..."):
            if model == "LDA Topic":
                MIN_LENGTH = 3
                tokenized_sents = [[token.lemma_.lower() for token in sent if
                                    not token.is_stop and not token.is_punct and token.text.strip() and len(token) >= MIN_LENGTH]
                                   for sent in sents]
                sims = segment_lda(sents, tokenized_sents)
            else:
                sims = segment_bert(sents)

            slices = compute_segments(sims, len(sents))
            segmented = [sents[s[0]: s[1]] for s in slices]

        for segment in segmented[:-1]:
            print_list([s.text for s in segment])
            st.markdown("""---""")
        print_list([s.text for s in segmented[-1]])