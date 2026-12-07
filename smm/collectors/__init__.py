from .appstores import collect_app_store, collect_google_play
from .news import collect_google_news, collect_newsapi, collect_rss_feeds
from .reddit import collect_reddit
from .youtube import collect_youtube

__all__ = ["collect_reddit", "collect_youtube", "collect_google_news",
           "collect_newsapi", "collect_rss_feeds",
           "collect_app_store", "collect_google_play"]
