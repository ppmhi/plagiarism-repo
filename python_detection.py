import math
import re
import string
import time
import os
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Set

try:
    from docx import Document as DocxDocument

    DOCX_SUPPORT = True
    print("DOCX support available")
except ImportError:
    DOCX_SUPPORT = False
    print("DOCX support not available. Install: pip install python-docx")
    print("Run: pip install python-docx")
    exit(1)


class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_end = False
        self.frequency = 0


class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word: str) -> None:
        current = self.root
        for char in word:
            if char not in current.children:
                current.children[char] = TrieNode()
            current = current.children[char]
        current.is_end = True
        current.frequency += 1


class RabinKarpHash:
    def __init__(self, base: int = 31, mod: int = 10 ** 9 + 7):
        self.base = base
        self.mod = mod

    def compute_hash(self, text: str) -> int:
        hash_value = 0
        power = 1
        for char in text:
            hash_value = (hash_value + (ord(char) * power) % self.mod) % self.mod
            power = (power * self.base) % self.mod
        return hash_value


class WinnowingFingerprint:
    def __init__(self, k: int = 3, window_size: int = 5):
        self.k = k
        self.window_size = window_size
        self.hasher = RabinKarpHash()

    def generate_fingerprints(self, text: str) -> Set[Tuple[int, int]]:
        kgrams = self._generate_kgrams(text)
        if len(kgrams) < self.window_size:
            return set()

        hashes = [(self.hasher.compute_hash(kgram), pos) for pos, kgram in enumerate(kgrams)]

        fingerprints = set()
        for i in range(len(hashes) - self.window_size + 1):
            window = hashes[i:i + self.window_size]
            min_hash, min_pos = min(window, key=lambda x: x[0])
            fingerprints.add((min_hash, min_pos))

        return fingerprints

    def _generate_kgrams(self, text: str) -> List[str]:
        cleaned_text = re.sub(r'[^a-zA-Z0-9\s]', '', text.lower())
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()

        if len(cleaned_text) < self.k:
            return []

        return [cleaned_text[i:i + self.k] for i in range(len(cleaned_text) - self.k + 1)]


class NGramAnalyzer:
    def __init__(self, n: int = 3):
        self.n = n
        self.trie = Trie()

    def generate_ngrams(self, text: str) -> List[str]:
        words = self._tokenize(text)
        if len(words) < self.n:
            return []

        ngrams = []
        for i in range(len(words) - self.n + 1):
            ngram = ' '.join(words[i:i + self.n])
            ngrams.append(ngram)
            self.trie.insert(ngram)

        return ngrams

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        words = [word.strip() for word in text.split() if word.strip()]
        return words


class CosineSimilarity:
    def __init__(self):
        self.vocabulary = set()
        self.document_count = 0
        self.term_doc_count = defaultdict(int)

    def fit(self, documents: List[str]):
        self.document_count = len(documents)
        for doc in documents:
            words = set(self._tokenize(doc))
            self.vocabulary.update(words)
            for word in words:
                self.term_doc_count[word] += 1

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        return [word for word in text.split() if word.strip()]

    def _compute_tf_idf_vector(self, document: str) -> Dict[str, float]:
        words = self._tokenize(document)
        word_count = len(words)
        tf = Counter(words)

        tf_idf_vector = {}
        for word in self.vocabulary:
            tf_score = tf[word] / word_count if word_count > 0 else 0
            idf_score = math.log(self.document_count / (self.term_doc_count[word] + 1))
            tf_idf_vector[word] = tf_score * idf_score

        return tf_idf_vector

    def similarity(self, doc1: str, doc2: str) -> float:
        vec1 = self._compute_tf_idf_vector(doc1)
        vec2 = self._compute_tf_idf_vector(doc2)

        dot_product = sum(vec1[word] * vec2[word] for word in self.vocabulary)
        magnitude1 = math.sqrt(sum(vec1[word] ** 2 for word in self.vocabulary))
        magnitude2 = math.sqrt(sum(vec2[word] ** 2 for word in self.vocabulary))

        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0

        return dot_product / (magnitude1 * magnitude2)


class Document:
    def __init__(self, text: str, filename: str = ""):
        self.text = text
        self.filename = filename
        self.length = len(text)
        self.fingerprints = set()
        self.ngrams = []
        self._analyze()

    def _analyze(self):
        winnowing = WinnowingFingerprint()
        self.fingerprints = winnowing.generate_fingerprints(self.text)

        ngram_analyzer = NGramAnalyzer()
        self.ngrams = ngram_analyzer.generate_ngrams(self.text)


class SimilarityResult:
    def __init__(self):
        self.winnowing_similarity = 0.0
        self.ngram_similarity = 0.0
        self.cosine_similarity = 0.0
        self.jaccard_similarity = 0.0
        self.common_fingerprints = 0
        self.total_fingerprints = 0
        self.execution_time = 0.0


class PlagiarismDetector:
    def __init__(self):
        self.cosine_calculator = CosineSimilarity()

    def read_docx_file(self, filepath: str) -> str:
        try:
            doc = DocxDocument(filepath)
            text = []
            for paragraph in doc.paragraphs:
                text.append(paragraph.text)
            return '\n'.join(text)
        except Exception as e:
            raise Exception(f"Error reading DOCX file: {e}")

    def load_document(self, filepath: str) -> Document:
        try:
            if not filepath.lower().endswith('.docx'):
                raise Exception("Only DOCX files are supported")

            if not os.path.exists(filepath):
                raise Exception(f"File not found: {filepath}")

            print(f"Reading DOCX file: {os.path.basename(filepath)}")

            text = self.read_docx_file(filepath)

            if not text.strip():
                raise Exception("Document appears to be empty")

            doc = Document(text, os.path.basename(filepath))

            print(f"Successfully loaded: {len(text)} characters, {len(text.split())} words")
            return doc

        except Exception as e:
            print(f"Error loading file {filepath}: {e}")
            return None

    def detect_plagiarism(self, doc1: Document, doc2: Document) -> SimilarityResult:
        start_time = time.time()
        result = SimilarityResult()

        result.winnowing_similarity = self._winnowing_similarity(doc1, doc2)
        result.jaccard_similarity = self._jaccard_similarity(doc1.fingerprints, doc2.fingerprints)
        result.ngram_similarity = self._ngram_similarity(doc1, doc2)
        result.cosine_similarity = self.cosine_calculator.similarity(doc1.text, doc2.text)

        result.common_fingerprints = len(doc1.fingerprints.intersection(doc2.fingerprints))
        result.total_fingerprints = len(doc1.fingerprints.union(doc2.fingerprints))
        result.execution_time = time.time() - start_time

        return result

    def _winnowing_similarity(self, doc1: Document, doc2: Document) -> float:
        if not doc1.fingerprints or not doc2.fingerprints:
            return 0.0
        intersection = len(doc1.fingerprints.intersection(doc2.fingerprints))
        union = len(doc1.fingerprints.union(doc2.fingerprints))
        return intersection / union if union > 0 else 0.0

    def _jaccard_similarity(self, set1: Set, set2: Set) -> float:
        if not set1 or not set2:
            return 0.0
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        return intersection / union if union > 0 else 0.0

    def _ngram_similarity(self, doc1: Document, doc2: Document) -> float:
        if not doc1.ngrams or not doc2.ngrams:
            return 0.0
        set1 = set(doc1.ngrams)
        set2 = set(doc2.ngrams)
        return self._jaccard_similarity(set1, set2)

    def print_similarity_report(self, result: SimilarityResult, file1: str, file2: str, doc1: Document, doc2: Document):
        print("\n" + "=" * 60)
        print("         PLAGIARISM DETECTION REPORT")
        print("=" * 60)
        print(f"Document 1: {file1}")
        print(f"Document 2: {file2}")
        print(f"Analysis Time: {result.execution_time:.4f} seconds")

        print("\n" + "-" * 40)
        print("         DOCUMENT INFORMATION")
        print("-" * 40)
        print(f"Document 1: {len(doc1.text)} characters, {len(doc1.text.split())} words")
        print(f"Document 2: {len(doc2.text)} characters, {len(doc2.text.split())} words")

        print("\n" + "-" * 40)
        print("         SIMILARITY METRICS")
        print("-" * 40)
        print(f"Winnowing Similarity:    {result.winnowing_similarity:.2%}")
        print(f"N-gram Similarity:       {result.ngram_similarity:.2%}")

        print("\n" + "-" * 40)
        print("        FINGERPRINT ANALYSIS")
        print("-" * 40)
        print(f"Common Fingerprints:     {result.common_fingerprints}")
        print(f"Total Fingerprints:      {result.total_fingerprints}")

        avg_similarity = (result.winnowing_similarity + result.ngram_similarity) / 2

        print("\n" + "-" * 40)
        print("        OVERALL ASSESSMENT")
        print("-" * 40)
        print(f"Average Similarity:      {avg_similarity:.2%}")

        if avg_similarity >= 0.8:
            verdict = "HIGH PLAGIARISM RISK"
        elif avg_similarity >= 0.5:
            verdict = "MODERATE SIMILARITY"
        elif avg_similarity >= 0.2:
            verdict = "LOW SIMILARITY"
        else:
            verdict = "MINIMAL SIMILARITY"

        print(f"Verdict: {verdict}")
        print("=" * 60)


def create_sample_docx_files():
    content1 = """Data structures and algorithms are fundamental concepts in computer science. They provide the foundation for efficient problem-solving and software development. Hash tables offer O(1) average-case lookup time, making them ideal for applications requiring fast data retrieval. The Rabin-Karp algorithm uses rolling hash techniques to achieve efficient string matching with linear average-case complexity. Trees and graphs are essential data structures for representing hierarchical and networked data respectively."""

    content2 = """Data structures and algorithms form the core concepts in computer science. They provide the basis for efficient problem-solving and program development. Hash tables provide O(1) average lookup time, making them perfect for applications that require fast data access. The Rabin-Karp method uses rolling hash techniques to achieve efficient pattern matching with linear average complexity. Trees and graphs are important data structures for representing hierarchical and network data respectively."""

    content3 = """Machine learning and artificial intelligence represent cutting-edge fields in modern technology. Neural networks can learn complex patterns from data through training processes involving backpropagation and gradient descent. Deep learning models have revolutionized computer vision, natural language processing, and speech recognition applications in recent years."""

    try:
        from docx import Document as DocxDoc

        doc1 = DocxDoc()
        doc1.add_heading('DSA Document 1', 0)
        doc1.add_paragraph(content1)
        doc1.save('document1.docx')

        doc2 = DocxDoc()
        doc2.add_heading('DSA Document 2', 0)
        doc2.add_paragraph(content2)
        doc2.save('document2.docx')

        doc3 = DocxDoc()
        doc3.add_heading('ML Document 3', 0)
        doc3.add_paragraph(content3)
        doc3.save('document3.docx')

        print("\nSample DOCX files created successfully!")
        print("Files created:")
        print("document1.docx - Original document about DSA")
        print("document2.docx - Similar document (paraphrased)")
        print("document3.docx - Different document about ML/AI")
        print("\nYou can now compare any two DOCX files!")

    except Exception as e:
        print(f"Error creating sample files: {e}")


def main():
    detector = PlagiarismDetector()

    print("\n" + "=" * 50)
    print("   DOCX PLAGIARISM DETECTION SYSTEM")
    print("     B.Tech 3rd Semester DSA Project")
    print("=" * 50)
    print("Algorithms: Rabin-Karp, Winnowing, N-gram Analysis")
    print("Data Structures: Hash Tables, Trie, Sets, Arrays")
    print("File Support: DOCX files only")

    while True:
        print("\n" + "=" * 40)
        print("            MAIN MENU")
        print("=" * 40)
        print("1. Compare two DOCX files")
        print("2. Create sample DOCX files")
        print("3. Exit")
        print("-" * 40)

        try:
            choice = input("Enter your choice (1-3): ").strip()

            if choice == '1':
                print("\nEnter paths to DOCX files:")
                print("Examples:")
                print("C:\\Users\\YourName\\Documents\\essay1.docx")
                print("C:\\Users\\YourName\\Desktop\\report.docx")
                print("document1.docx (if in same folder)")
                print()

                file1 = input("Enter path to first DOCX file: ").strip()
                file2 = input("Enter path to second DOCX file: ").strip()

                print("\nLoading and analyzing DOCX files...")
                doc1 = detector.load_document(file1)
                doc2 = detector.load_document(file2)

                if doc1 and doc2:
                    print("\nComputing similarity metrics...")

                    detector.cosine_calculator.fit([doc1.text, doc2.text])

                    result = detector.detect_plagiarism(doc1, doc2)

                    detector.print_similarity_report(result, file1, file2, doc1, doc2)
                else:
                    print("Error: Could not load one or both DOCX files!")
                    print("Please check file paths and ensure files are DOCX format.")

            elif choice == '2':
                create_sample_docx_files()

            elif choice == '3':
                print("\n" + "=" * 50)
                print("Thank you for using DOCX Plagiarism Detection System!")
                print("Project by: B.Tech 3rd Semester Student")
                print("Course: Data Structures and Algorithms")
                print()
                print("DSA Concepts Used:")
                print("Hash Tables for O(1) fingerprint lookups")
                print("Trie for efficient n-gram storage")
                print("Rolling Hash (Rabin-Karp) for pattern matching")
                print("Winnowing algorithm for document fingerprinting")
                print("=" * 50)
                break

            else:
                print("Invalid choice! Please enter 1, 2, or 3.")

        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"An error occurred: {e}")


if __name__ == "__main__":
    main()