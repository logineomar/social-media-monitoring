"""Part 2: audience and topic analysis (owner: MT).

Reads Lujayn's cleaned dataset (data/processed/mentions.jsonl) and adds:
    audience.py    where and when the audience talks (pandas), plus recommendations
    keywords.py    KeyBERT keyword extraction
    topics.py      BERTopic topic model, with an LDA baseline
    coherence.py   topic coherence (c_v, NPMI) and topic diversity
    ner.py         multilingual NER (people, organizations, places) and a product list
    validation.py  manual-check sheets for topics and NER, and their scoring
    charts.py      matplotlib figures for the report and slides

Heavy libraries (torch, bertopic, gensim) are imported inside the functions that
need them, so the pure-pandas parts and the tests run without them.
"""
