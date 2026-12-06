"""Small built-in English and Arabic stopword lists (no NLTK download needed).

Arabic words are stored already normalized, so they match normalized tokens.
"""
from .normalize import normalize_arabic

ENGLISH = set("""
a about above after again against all am an and any are aren't as at be because been before
being below between both but by can can't cannot could couldn't did didn't do does doesn't doing
don't down during each few for from further had hadn't has hasn't have haven't having he he'd
he'll he's her here here's hers herself him himself his how how's i i'd i'll i'm i've if in into
is isn't it it's its itself just let's me more most mustn't my myself no nor not now of off on once
only or other ought our ours ourselves out over own same shan't she she'd she'll she's should
shouldn't so some such than that that's the their theirs them themselves then there there's these
they they'd they'll they're they've this those through to too under until up very was wasn't we
we'd we'll we're we've were weren't what what's when when's where where's which while who who's
whom why why's will with won't would wouldn't you you'd you'll you're you've your yours yourself
yourselves also get got im ive dont u ur rt amp via
""".split())

_ARABIC_RAW = """
في من على إلى الى عن مع هذا هذه ذلك تلك هو هي هم هن أنا انا نحن أنت انت أنتم انتم كان كانت يكون
تكون كانوا التي الذي الذين اللي اللى ما ماذا لماذا متى أين اين كيف كم هل لا لم لن ليس ليست إن ان
أن او أو ثم بل لكن حتى إذا اذا لو قد كل بعض غير بين عند عندي عنده لدى لها له لهم بها به فيها فيه
منها منه عليها عليه الي و ف ب ل يا اي أي ايش وش شو يعني مثل بس كمان جدا جداً أيضا ايضا أيضاً
هناك هنا الآن الان كذلك اللذين قبل بعد فوق تحت حول خلال دون ضد وهو وهي وفي ومن والله
"""
ARABIC = {normalize_arabic(w) for w in _ARABIC_RAW.split()}

ALL = ENGLISH | ARABIC
