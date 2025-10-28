import re
import unicodedata
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Lần đầu nhớ tải
# nltk.download('stopwords')
# nltk.download('wordnet')

STOPWORDS = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def normalize_unicode(text):
    # Chuẩn hoá Unicode, bỏ ký tự rác (Â, Â , …)
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()

def clean_text(text):
    # Normalize unicode
    text = normalize_unicode(text)
    # lowercase
    text = text.lower()
    # giữ chữ, số, space
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    # remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    # remove stopwords + lemmatize
    words = [
        lemmatizer.lemmatize(w)
        for w in text.split()
        if w not in STOPWORDS
    ]
    return " ".join(words)

# example
# text = """
# Responsible for the study, design, and specification and services related to overpressure protection of chemical facilities, including flare headers and relief devices.
# Â 

# In the context of overpressure protection, candidate should also be capable of leading other engineers to develop Â heat and material balance, the development of process flow diagrams, piping and instrument diagrams, system design parameters, and design or rating of equipment and apparatus such as heat exchangers, vessels, reactors, etc. May also be responsible for overseeing development of process simulations and advanced controls/process optimization. Provides technical guidance to less experienced engineers. Plans, schedules, and conducts working requiring independent judgment and adaptation of engineering techniques.
# Â 
# The successful candidate for this position enjoys working with people and has the majority of their experience with a major EPC company and not at a production facility.
# """

# print(clean_text(text))
