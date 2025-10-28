# --- 1. Import thư viện ---
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from lazypredict.Supervised import LazyClassifier

# --- 2. Ví dụ dữ liệu ---
data = {
    'text': [
        "Tôi thích học máy", 
        "Trí tuệ nhân tạo rất thú vị", 
        "Học sâu là tương lai của AI", 
        "Tôi không thích môn Toán",
        "Học máy giúp tự động hóa nhiều việc"
    ],
    'label': [1, 1, 1, 0, 1]
}
df = pd.DataFrame(data)

# --- 3. Chia dữ liệu train/test ---
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)

# --- 4. Biến đổi TF-IDF ---
tfidf = TfidfVectorizer(
    max_features=1000,        # Giới hạn số lượng đặc trưng
    stop_words=None,          # Có thể thêm danh sách stopwords ở đây
    ngram_range=(1,2),        # Dùng cả unigram và bigram
)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# --- 5. CHUYỂN TF-IDF sang dạng Dense (LazyClassifier yêu cầu) ---
X_train_dense = pd.DataFrame(X_train_tfidf.toarray(), columns=tfidf.get_feature_names_out())
X_test_dense = pd.DataFrame(X_test_tfidf.toarray(), columns=tfidf.get_feature_names_out())

# --- 6. Huấn luyện & so sánh tất cả mô hình ---
clf = LazyClassifier(verbose=1, ignore_warnings=True, custom_metric=None)
models, predictions = clf.fit(X_train_dense, X_test_dense, y_train, y_test)

# --- 7. Xem kết quả ---
print(models)
