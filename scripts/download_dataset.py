
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="cardiffnlp/tweet_sentiment_multilingual",
    repo_type="dataset",
    allow_patterns=[
        "data/arabic/*.jsonl",
        "data/english/*.jsonl"
    ],
    local_dir="dataset"
)

print("Dataset downloaded successfully!")
