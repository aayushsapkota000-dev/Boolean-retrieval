

# Step 1: Import required libraries
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from collections import defaultdict

# Download required NLTK data (only the first time you run)
nltk.download('punkt')
nltk.download('stopwords')

# Step 2: Define the IR System class
class IRSystem:
    def __init__(self):
        self.documents = {}
        self.dictionary = set()
        self.inverted_index = defaultdict(set)
        self.stop_words = set(stopwords.words('english'))

    def add_document(self, doc_id, text):
        """Add document to the collection."""
        self.documents[doc_id] = text

    def preprocess(self, text):
        """Clean and tokenize text using NLTK."""
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        tokens = word_tokenize(text)
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 1]
        return tokens

    def build_index(self):
        """Build dictionary and inverted index."""
        self.dictionary.clear()
        self.inverted_index.clear()

        for doc_id, content in self.documents.items():
            tokens = self.preprocess(content)
            for token in tokens:
                self.dictionary.add(token)
                self.inverted_index[token].add(doc_id)

        # Sort postings for readability
        for term in self.inverted_index:
            self.inverted_index[term] = sorted(self.inverted_index[term])

        return self.inverted_index

    def boolean_query(self, query):
        """Execute Boolean query (AND, OR, NOT)."""
        q = query.lower()
        tokens = q.split()

        if not tokens:
            return []

        # NOT query
        if tokens[0] == "not":
            term = tokens[1]
            all_docs = set(self.documents.keys())
            return sorted(all_docs - set(self.inverted_index.get(term, [])))

        # AND query
        if "and" in tokens:
            terms = [t for t in tokens if t not in ("and", "or", "not")]
            result = set(self.inverted_index.get(terms[0], []))
            for term in terms[1:]:
                result &= set(self.inverted_index.get(term, []))
            return sorted(result)

        # OR query
        if "or" in tokens:
            terms = [t for t in tokens if t not in ("and", "or", "not")]
            result = set()
            for term in terms:
                result |= set(self.inverted_index.get(term, []))
            return sorted(result)

        # Single term
        return sorted(self.inverted_index.get(q, []))


# Step 3: Create sample documents
text_docs = {
    1: "OpenAI released a new update for ChatGPT, improving reasoning and performance.",
    2: "NASA launched a powerful telescope to study distant galaxies and exoplanets.",
    3: "Netflix improved its recommendation system using machine learning models.",
    4: "Apple announced the latest iPad with an M4 chip and better display.",
    5: "Google enhanced Chrome with new privacy and performance features.",
    6: "SpaceX conducted another Starlink launch for global internet coverage.",
    7: "Meta is experimenting with virtual reality education platforms.",
    8: "Tesla unveiled its electric Cybertruck featuring autopilot technology.",
    9: "Amazon expanded AWS with AI-driven automation tools.",
    10: "Microsoft updated Windows 12 with better security and AI support.",
}

# Step 4: Initialize and build the IR system
ir = IRSystem()
for doc_id, text in text_docs.items():
    ir.add_document(doc_id, text)

ir.build_index()

# Step 5: Run Boolean queries and display results
queries = [
    "apple AND chip",
    "nasa OR spacex",
    "AI NOT amazon",
    "virtual OR electric",
    "not google"
]

print("Query Results:\n")
for q in queries:
    result = ir.boolean_query(q)
    print(f"{q} -> Documents: {result}")
