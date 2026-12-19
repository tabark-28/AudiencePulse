
import re
import html
import unicodedata


def preprocess_text(text):

    # 1. Decode HTML entities
    text = html.unescape(str(text))

    # 2. Normalize Unicode characters
    text = unicodedata.normalize("NFC", text)

    # 3. Lowercase conversion
    text = text.lower()

    # 4. Replace URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " <url> ",
        text
    )

    # 5. Replace user mentions
    text = re.sub(
        r"@\w+",
        " <user> ",
        text
    )

    # 6. Normalize apostrophes
    text = text.replace("’", "'")

    # 7. Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenize_text(text):

    tokens = re.findall(
        r"<url>|<user>|\w+(?:'\w+)*|[^\w\s]",
        text
    )

    return tokens
