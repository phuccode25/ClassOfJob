import pandas as pd
# from ydata_profiling import ProfileReport
from text_cleaner import clean_text
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from lazypredict.Supervised import LazyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import classification_report, accuracy_score
# Read data

# #Mục tiêu:
# Đọc đoạn mô tả → đoán job category.
read_data = pd.read_csv('../data/final_project.csv')    
read_data = read_data.dropna(subset=['description','function']) # Erase the space of data
#data clean
print("this data is cleanning ok !!!!!")
read_data['cleaned_description']  = read_data['description'].apply(clean_text)
# Create report about this data
# report = ProfileReport(read_data,title='DocDuLieuVaDuaRaBaoCao',explorative=True)
# report.to_file('classOfJob.html')

# data split
# Quy tắc vàng (nhớ cho cả đời)

# X = input (cái có sẵn từ người dùng)
# y = output (cái bạn muốn AI tự suy ra)
# Target
target = 'function'
y = read_data[target]
X_text = read_data['cleaned_description']

# Convert text -> numbers chuyển số thành ma trận số để AI hiểu
# 4. TF-IDF (chỉ giữ 3000–5000 features để nhẹ RAM)
tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1,2), min_df=3)
X_tfidf = tfidf.fit_transform(X_text)
# 5. CHIÊU FIX lỗi LazyClassifier:
# Chuyển csr_matrix → pandas.DataFrame nhưng vẫn giữ dạng sparse bên trong
X_df = pd.DataFrame.sparse.from_spmatrix(X_tfidf)
print("✅ TF-IDF -> sparse DataFrame (LazyClassifier compatible)")

# Split
x_train, x_test, y_train, y_test = train_test_split(
    X_df, y, test_size=0.2, random_state=42
)

#train-data
model = AdaBoostClassifier(n_estimators=100,learning_rate=0.5,random_state=42)
model.fit(x_train,y_train)
print("Huan luyen voi AdaBoost hoan tat")

#  Evaluate
y_pred = model.predict(x_test)
print("\n📊 Evaluation Results:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))